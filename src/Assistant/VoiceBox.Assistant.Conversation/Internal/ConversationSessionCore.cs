using System.Runtime.CompilerServices;
using System.Text;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Conversation.Internal.Context;
using VoiceBox.Assistant.Conversation.Internal.Execution;
using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.Assistant.Conversation.Internal;

/// <summary>
/// Owns the shared turn protocol for the built-in sessions: serialization, one context retrieval
/// per turn, prompt construction, commit-before-completed and rollback on every non-committed exit.
/// </summary>
internal sealed class ConversationSessionCore : IAsyncDisposable
{
    private readonly SemaphoreSlim _turnGate = new(1, 1);
    private readonly CancellationTokenSource _lifetimeCancellation = new();
    private readonly CancellationToken _lifetimeToken;
    private readonly ConversationContextManager _contextManager;
    private readonly LlmConversationOptions _options;
    private readonly IConversationContextProvider[] _contextProviders;
    private readonly ITurnExecutor _executor;
    private readonly ILogger _logger;
    private readonly string? _boundUserId;
    private readonly IConversationSnapshotStore? _snapshotStore;
    private readonly string? _snapshotUserId;
    private readonly object _runLock = new();
    private CancellationTokenSource? _activeRun;
    private long _turnOrdinal;
    private int _snapshotDirty;
    private int _disposed;

    public ConversationSessionCore(
        string conversationId,
        ConversationContextManager contextManager,
        LlmConversationOptions options,
        IReadOnlyList<IConversationContextProvider> contextProviders,
        ITurnExecutor executor,
        ILogger logger,
        string? boundUserId = null,
        IConversationSnapshotStore? snapshotStore = null,
        string? snapshotUserId = null)
    {
        if (string.IsNullOrWhiteSpace(conversationId))
            throw new ArgumentException("Conversation id cannot be empty.", nameof(conversationId));
        ConversationId = conversationId;
        _contextManager = contextManager ?? throw new ArgumentNullException(nameof(contextManager));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _contextProviders = contextProviders.ToArray();
        _executor = executor ?? throw new ArgumentNullException(nameof(executor));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _boundUserId = boundUserId;
        _snapshotStore = snapshotStore;
        _snapshotUserId = snapshotStore is null ? null : (snapshotUserId ?? boundUserId ?? ConversationUser.DefaultUserId);
        _lifetimeToken = _lifetimeCancellation.Token;
        _turnOrdinal = contextManager.InitialTurnOrdinal;
    }

    public string ConversationId { get; }

    public string? BoundUserId => _boundUserId;

    public ConversationSessionSnapshot ExportSnapshot() => _contextManager.ExportSnapshot(Volatile.Read(ref _turnOrdinal));

    /// <summary>Marks the snapshot dirty when background results mutate committed history.</summary>
    internal void MarkSnapshotDirty() => Volatile.Write(ref _snapshotDirty, 1);

    /// <summary>Starts a lifecycle run for sessions that expose Start/Stop.</summary>
    internal void BeginRun()
    {
        lock (_runLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_activeRun is not null)
                throw new InvalidOperationException("The conversation session is already running.");
            _activeRun = new CancellationTokenSource();
            _contextManager.ResumeBackgroundWork();
        }
    }

    /// <summary>
    /// Ends the lifecycle run: cancels an in-flight turn, waits for its rollback, pauses background
    /// compaction, persists any dirty snapshot, and releases the run token before the owning session stops its providers.
    /// </summary>
    internal async Task EndRunAsync()
    {
        CancellationTokenSource? run;
        lock (_runLock)
        {
            run = _activeRun;
            _activeRun = null;
        }

        if (run is null)
            return;

        try { await run.CancelAsync().ConfigureAwait(false); } catch { }
        await WaitForTurnToFinishAsync().ConfigureAwait(false);
        await _contextManager.PauseBackgroundWorkAsync().ConfigureAwait(false);
        await PersistSnapshotIfDirtyAsync().ConfigureAwait(false);
        run.Dispose();
    }

    internal Task FlushSnapshotAsync() => PersistSnapshotIfDirtyAsync();

    public IAsyncEnumerable<ConversationEvent> StreamAsync(ConversationRequest request, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentException.ThrowIfNullOrWhiteSpace(request.Text);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (_boundUserId is not null && !string.Equals(request.User.UserId, _boundUserId, StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"Conversation session '{ConversationId}' is bound to user '{_boundUserId}' and cannot accept a request for user '{request.User.UserId}'.");
        }

        CancellationToken runToken;
        lock (_runLock)
            runToken = _activeRun?.Token ?? CancellationToken.None;

        return new SingleUseAsyncEnumerable<ConversationEvent>(
            enumeratorToken => StreamCoreAsync(request, cancellationToken, enumeratorToken, runToken));
    }

    private async IAsyncEnumerable<ConversationEvent> StreamCoreAsync(
        ConversationRequest request,
        CancellationToken requestCancellationToken,
        [EnumeratorCancellation] CancellationToken enumeratorCancellationToken,
        CancellationToken runCancellationToken)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);

        using var linked = CreateLinkedCancellation(requestCancellationToken, enumeratorCancellationToken, runCancellationToken, _lifetimeToken);
        CancellationToken token = linked.Token;
        await _turnGate.WaitAsync(token).ConfigureAwait(false);

        long turnId = 0;
        bool committed = false;
        TurnCommitGate? commitGate = null;
        try
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            token.ThrowIfCancellationRequested();
            turnId = Interlocked.Increment(ref _turnOrdinal);

            (string? systemStableContext, string? turnEphemeralContext) = _contextProviders.Length == 0
                ? (null, null)
                : await CollectContextAsync(request, token).ConfigureAwait(false);

            ChatMessage[] prompt = await _contextManager
                .PrepareTurnAsync(turnId, request.RequestId, request.Text, systemStableContext, turnEphemeralContext, token)
                .ConfigureAwait(false);

            var executionContext = new TurnExecutionContext(
                turnId,
                request.RequestId,
                ConversationId,
                request.Text,
                request.User,
                prompt,
                new ModelGenerationOptions(_options.MaxResponseTokens, _options.EnableThinking));

            var visible = new StringBuilder();
            bool finished = false;
            await foreach (TurnEvent turnEvent in _executor
                .ExecuteAsync(executionContext, token)
                .WithCancellation(token)
                .ConfigureAwait(false))
            {
                switch (turnEvent)
                {
                    case TurnThinkingDelta { Text.Length: > 0 } thinking:
                        yield return new ConversationThinkingDelta(thinking.Text);
                        break;
                    case TurnThinkingDelta:
                        break;
                    case TurnTextDelta { Text.Length: > 0 } text:
                        visible.Append(text.Text);
                        yield return new ConversationTextDelta(text.Text, text.EndsTextSegment);
                        break;
                    case TurnTextDelta:
                        break;
                    case TurnFinished finishedUpdate:
                        if (finished)
                            throw new InvalidOperationException("The conversation executor completed the turn more than once.");
                        finished = true;
                        commitGate = finishedUpdate.CommitGate;

                        // Final cancellation check: once history commits, a later cancel must not roll the turn back.
                        token.ThrowIfCancellationRequested();
                        string answer = visible.ToString();
                        if (!_contextManager.CommitTurn(turnId, answer, finishedUpdate.Usage))
                            throw new InvalidOperationException("The conversation turn was not pending when it completed.");
                        committed = true;
                        Volatile.Write(ref _snapshotDirty, 1);
                        // Background work is released only after the foreground history commit and
                        // before ConversationCompleted becomes observable.
                        commitGate?.Commit();
                        yield return new ConversationCompleted(answer);
                        yield break;
                    default:
                        throw new InvalidOperationException($"Unsupported turn event '{turnEvent.GetType().Name}'.");
                }
            }

            token.ThrowIfCancellationRequested();
            throw new InvalidOperationException("The conversation executor ended without completing the turn.");
        }
        finally
        {
            if (!committed)
            {
                commitGate?.Abort();
                if (turnId > 0)
                {
                    _contextManager.RollbackTurn(turnId);
                    _logger.LogDebug(
                        "Conversation {ConversationId} turn {TurnId} did not complete (canceled: {Canceled}); pending history rolled back.",
                        ConversationId, turnId, token.IsCancellationRequested);
                }
            }

            _turnGate.Release();
        }
    }

    private async ValueTask<(string? SystemStable, string? TurnEphemeral)> CollectContextAsync(ConversationRequest request, CancellationToken cancellationToken)
    {
        if (_contextProviders.Length == 0)
            return (null, null);

        (IReadOnlyList<ChatMessage> committedHistory, string? rollingSummary) = _contextManager.GetContextSnapshot();
        var context = new ConversationContext(ConversationId, request, committedHistory, rollingSummary);

        if (_contextProviders.Length == 1)
        {
            ConversationContextFragment fragment = await _contextProviders[0]
                .GetContextAsync(context, cancellationToken)
                .ConfigureAwait(false);
            if (fragment is null || fragment.IsEmpty)
                return (null, null);
            string trimmed = fragment.Content.Trim();
            return fragment.Placement == ConversationContextPlacement.SystemStable ? (trimmed, null) : (null, trimmed);
        }

        List<string>? stableSegments = null;
        List<string>? ephemeralSegments = null;
        for (int i = 0; i < _contextProviders.Length; i++)
        {
            ConversationContextFragment fragment = await _contextProviders[i]
                .GetContextAsync(context, cancellationToken)
                .ConfigureAwait(false);
            if (fragment is null || fragment.IsEmpty)
                continue;

            string trimmed = fragment.Content.Trim();
            if (fragment.Placement == ConversationContextPlacement.SystemStable)
                (stableSegments ??= []).Add(trimmed);
            else
                (ephemeralSegments ??= []).Add(trimmed);
        }

        string? stable = stableSegments is null ? null : string.Join("\n\n", stableSegments);
        string? ephemeral = ephemeralSegments is null ? null : string.Join("\n\n", ephemeralSegments);
        return (stable, ephemeral);
    }

    private static CancellationTokenSource CreateLinkedCancellation(
        CancellationToken requestToken,
        CancellationToken enumeratorToken,
        CancellationToken runToken,
        CancellationToken lifetimeToken)
    {
        CancellationToken t1 = CancellationToken.None;
        CancellationToken t2 = CancellationToken.None;
        CancellationToken t3 = CancellationToken.None;
        int extra = 0;

        if (runToken.CanBeCanceled && runToken != lifetimeToken)
        {
            t1 = runToken;
            extra = 1;
        }

        if (requestToken.CanBeCanceled && requestToken != lifetimeToken && requestToken != runToken)
        {
            if (extra == 0) t1 = requestToken;
            else t2 = requestToken;
            extra++;
        }

        if (enumeratorToken.CanBeCanceled && enumeratorToken != lifetimeToken && enumeratorToken != runToken && enumeratorToken != requestToken)
        {
            if (extra == 0) t1 = enumeratorToken;
            else if (extra == 1) t2 = enumeratorToken;
            else t3 = enumeratorToken;
            extra++;
        }

        return extra switch
        {
            0 => CancellationTokenSource.CreateLinkedTokenSource(lifetimeToken),
            1 => CancellationTokenSource.CreateLinkedTokenSource(lifetimeToken, t1),
            2 => CancellationTokenSource.CreateLinkedTokenSource([lifetimeToken, t1, t2]),
            _ => CancellationTokenSource.CreateLinkedTokenSource([lifetimeToken, t1, t2, t3]),
        };
    }

    private async Task WaitForTurnToFinishAsync()
    {
        // Wait for the in-flight turn to observe cancellation and release the gate; its finally
        // rolls back uncommitted state. No new turn can pass the disposed check.
        bool entered = false;
        try
        {
            await _turnGate.WaitAsync().ConfigureAwait(false);
            entered = true;
        }
        finally
        {
            if (entered)
                _turnGate.Release();
        }
    }

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        CancellationTokenSource? run;
        lock (_runLock)
        {
            run = _activeRun;
            _activeRun = null;
        }

        try { await _lifetimeCancellation.CancelAsync().ConfigureAwait(false); } catch { }
        if (run is not null)
        {
            try { await run.CancelAsync().ConfigureAwait(false); } catch { }
        }

        await WaitForTurnToFinishAsync().ConfigureAwait(false);
        run?.Dispose();

        try
        {
            await _contextManager.PauseBackgroundWorkAsync().ConfigureAwait(false);
        }
        catch (Exception exception)
        {
            _logger.LogWarning(exception, "Pausing conversation {ConversationId} background compaction failed.", ConversationId);
        }

        await PersistSnapshotIfDirtyAsync().ConfigureAwait(false);

        try
        {
            await _executor.DisposeAsync().ConfigureAwait(false);
        }
        catch (Exception exception)
        {
            _logger.LogWarning(exception, "Releasing conversation {ConversationId} resources failed.", ConversationId);
        }

        try
        {
            await _contextManager.DisposeAsync().ConfigureAwait(false);
        }
        catch (Exception exception)
        {
            _logger.LogWarning(exception, "Releasing conversation {ConversationId} context resources failed.", ConversationId);
        }

        // The semaphore is deliberately not disposed: a queued request may still be unwinding
        // from its cancellation and could otherwise observe ObjectDisposedException from Release.
        _lifetimeCancellation.Dispose();
    }

    private async Task PersistSnapshotIfDirtyAsync()
    {
        if (_snapshotStore is null || _snapshotUserId is null)
            return;
        if (Interlocked.Exchange(ref _snapshotDirty, 0) == 0)
            return;

        try
        {
            ConversationSessionSnapshot snapshot = ExportSnapshot();
            await _snapshotStore.SaveAsync(_snapshotUserId, snapshot, CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception exception)
        {
            Volatile.Write(ref _snapshotDirty, 1);
            _logger.LogWarning(exception, "Persisting conversation snapshot for user '{UserId}' ({ConversationId}) failed.", _snapshotUserId, ConversationId);
        }
    }
}
