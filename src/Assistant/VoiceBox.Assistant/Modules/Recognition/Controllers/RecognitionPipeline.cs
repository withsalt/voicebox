using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Modules.Recognition.State;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;

namespace VoiceBox.Assistant.Modules.Recognition.Controllers;

/// <summary>
/// Owns streaming ASR session lifecycle, capture pre-session buffering, pooled per-session
/// channel activation, streaming preview orchestration, and unified terminal Finish/Cancel convergence.
/// </summary>
internal sealed class RecognitionPipeline
{
    private static readonly TimeSpan DefaultCleanupTimeout = TimeSpan.FromSeconds(5);
    private static readonly AsyncLocal<RecognitionSession?> CurrentStreamReaderSession = new();

    private const int ActiveAudioCapacity = RecognitionSession.ChannelCapacity;
    private const int TerminalOperationRetentionCapacity = 256;

    private readonly IStreamASRService _provider;
    private readonly IRecognitionSignalPublisher _control;
    private readonly ILogger _logger;
    private readonly TurnSlots? _audioSnapshots;
    private readonly AssistantTaskSupervisor? _tasks;
    private readonly AssistantEventPublisher? _events;
    private readonly object _lock = new();
    private readonly Dictionary<long, RecognitionTurn> _turns = [];
    private readonly Dictionary<string, RecognitionSession> _sessionsByProviderId = new(StringComparer.Ordinal);
    private readonly Dictionary<TerminalOperationKey, Task<RecognitionOutcome>> _terminalOperations = [];
    private readonly Queue<TerminalOperationKey> _completedTerminalOperations = [];
    private readonly HashSet<long> _retiredTurns = [];
    private readonly Queue<long> _retiredTurnOrder = [];

    public RecognitionPipeline(
        IStreamASRService provider,
        IRecognitionSignalPublisher control,
        ILogger logger,
        TurnSlots? audioSnapshots = null,
        AssistantTaskSupervisor? tasks = null,
        AssistantEventPublisher? events = null)
    {
        _provider = provider ?? throw new ArgumentNullException(nameof(provider));
        _control = control ?? throw new ArgumentNullException(nameof(control));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _audioSnapshots = audioSnapshots;
        _tasks = tasks;
        _events = events;
    }

    internal TimeSpan CleanupTimeout { get; init; } = DefaultCleanupTimeout;

    public async Task PrepareAsync(long turnId, long operationId, CancellationToken cancellationToken)
    {
        if (operationId <= 0)
            throw new ArgumentOutOfRangeException(nameof(operationId));

        RecognitionSession session;
        lock (_lock)
        {
            RecognitionTurn turn = GetOrCreateTurnLocked(turnId);
            if (turn.Session is not null)
                return;

            session = new RecognitionSession(turnId, operationId, captureAudio: _audioSnapshots is not null, runToken: cancellationToken, prepareToken: cancellationToken);
            turn.Session = session;
            while (turn.FeederPending.TryDequeue(out float[]? audio))
                _ = session.TryFeedOwnedAudio(audio);
        }

        string? providerSessionId = null;
        try
        {
            SessionInfo info = await _provider.StartSessionAsync(cancellationToken).ConfigureAwait(false);
            providerSessionId = info.SessionId;
            if (!AttachProviderSession(session, providerSessionId) || cancellationToken.IsCancellationRequested)
            {
                await TeardownProviderSessionAsync(session, providerSessionId).ConfigureAwait(false);
                return;
            }

            bool accepted = await _control.PublishRecognitionStartedAsync(turnId, session.OperationId, providerSessionId, cancellationToken).ConfigureAwait(false);
            if (accepted)
                ActivateSessionAudio(session);
            else
                await TeardownProviderSessionAsync(session, providerSessionId).ConfigureAwait(false);
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            if (providerSessionId is not null)
                await TeardownProviderSessionAsync(session, providerSessionId).ConfigureAwait(false);
            session.MarkTerminal();
        }
        catch (Exception ex)
        {
            if (providerSessionId is not null)
                await TeardownProviderSessionAsync(session, providerSessionId).ConfigureAwait(false);

            _logger.LogError(ex, "启动 ASR 会话失败。");
            var failure = new AssistantFailure("VBX-CTRL-011", "operation", "recognition", "session-start-failed");
            session.MarkTerminal();
            await _control.PublishRecognitionFailedAsync(
                new RecognitionOutcome(turnId, session.OperationId, RecognitionOutcomeKind.Failed, null, string.Empty, TimeSpan.Zero, failure),
                cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            if (session.IsTerminal)
                RetireSession(session, providerSessionId);
        }
    }

    public bool TryFeedAudio(long turnId, ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty)
            return true;

        RecognitionSession? session;
        lock (_lock)
        {
            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn))
            {
                if (_retiredTurns.Contains(turnId))
                    return true;
                turn = GetOrCreateTurnLocked(turnId);
            }

            session = turn.Session;
            if (session is null)
            {
                if (turn.FeederPending.Count >= ActiveAudioCapacity)
                    return false;

                turn.FeederPending.Enqueue(audio.ToArray());
                return true;
            }
        }

        return session.TryFeedAudio(audio);
    }

    public bool HasAttachedSession(long turnId)
    {
        lock (_lock)
            return _turns.TryGetValue(turnId, out RecognitionTurn? turn) && turn.Capture?.SessionId is not null;
    }

    public void ResetAudio(long turnId)
    {
        lock (_lock)
        {
            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn))
                return;

            turn.FeederPending.Clear();
            turn.Session?.ClearPendingAudio();
            if (turn.IsEmpty)
                _turns.Remove(turnId);
        }
    }

    public bool TryGetProviderSession(long turnId, out long operationId, out string? sessionId)
    {
        lock (_lock)
        {
            operationId = 0;
            sessionId = null;
            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) || turn.Session is not { ProviderSessionId: { } providerSessionId } session)
                return false;

            operationId = session.OperationId;
            sessionId = providerSessionId;
            return true;
        }
    }

    public SpeakingDecision ObserveCaptureAudio(long activeTurnId, AssistantState conversationState, ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty || activeTurnId <= 0)
            return default;

        lock (_lock)
        {
            if (!_turns.TryGetValue(activeTurnId, out RecognitionTurn? turn) || turn.Capture is null)
            {
                if (conversationState != AssistantState.Listening)
                    return default;
                turn ??= GetOrCreateTurnLocked(activeTurnId);
            }

            return turn.GetOrCreateCapture().ObserveAudio(activeTurnId, conversationState, audio, ActiveAudioCapacity);
        }
    }

    public SpeechEndedDecision ObserveCaptureSpeechEnded(long activeTurnId, AssistantState conversationState, TimeSpan duration)
    {
        if (activeTurnId <= 0)
            return default;

        lock (_lock)
        {
            if (!_turns.TryGetValue(activeTurnId, out RecognitionTurn? turn) || turn.Capture is null)
            {
                if (conversationState != AssistantState.Listening)
                    return default;
                turn ??= GetOrCreateTurnLocked(activeTurnId);
            }

            return turn.GetOrCreateCapture().ObserveSpeechEnded(activeTurnId, conversationState, duration);
        }
    }

    public bool TryAttachCaptureSession(
        long turnId,
        string sessionId,
        IReadOnlyList<float[]> bootstrapAudio,
        out bool speechAlreadyEnded,
        out TimeSpan speechDuration,
        out bool capacityOverflow)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);
        ArgumentNullException.ThrowIfNull(bootstrapAudio);
        speechAlreadyEnded = false;
        speechDuration = TimeSpan.Zero;
        capacityOverflow = false;

        List<float[]> combinedBootstrap = bootstrapAudio.Count > 0 ? [.. bootstrapAudio] : [];
        RecognitionSession session;
        lock (_lock)
        {
            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) ||
                turn.Session is not { } candidate ||
                !StringComparer.Ordinal.Equals(candidate.ProviderSessionId, sessionId))
            {
                return false;
            }

            session = candidate;
            RecognitionCaptureState capture = turn.GetOrCreateCapture();
            capture.DrainPendingInto(combinedBootstrap);

            if (combinedBootstrap.Count > 0 && !session.TrySetBootstrapAudio(combinedBootstrap, out capacityOverflow))
                return false;

            capture.PublishAttachedSession(sessionId, out speechAlreadyEnded, out speechDuration);
            return true;
        }
    }

    public bool CanEnterCaptureRecognizing(long turnId, string asrSessionId, AssistantState conversationState)
    {
        lock (_lock)
            return _turns.TryGetValue(turnId, out RecognitionTurn? turn) && turn.Capture is { } capture && capture.CanEnterRecognizing(asrSessionId, conversationState);
    }

    public bool CommitEnterCaptureRecognizing(long turnId, string asrSessionId)
    {
        lock (_lock)
            return _turns.TryGetValue(turnId, out RecognitionTurn? turn) && turn.Capture is { } capture && capture.CommitEnterRecognizing(asrSessionId);
    }

    public bool CommitCaptureStartFailure(long turnId)
    {
        lock (_lock)
        {
            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) || turn.Capture is null)
                return false;

            turn.Capture.CommitStartFailure();
            return true;
        }
    }

    public void PrepareCaptureTurn(long turnId)
    {
        if (turnId <= 0)
            return;

        lock (_lock)
            GetOrCreateTurnLocked(turnId).GetOrCreateCapture().Prepare();
    }

    public void ReleaseCaptureTurn(long turnId)
    {
        if (turnId <= 0)
            return;

        lock (_lock)
        {
            MarkTurnRetiredLocked(turnId);
            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn))
                return;

            turn.FeederPending.Clear();
            turn.Capture = null;
            if (turn.IsEmpty)
                _turns.Remove(turnId);
        }
    }

    public string? TakeAbandonedCaptureSession(long activeTurnId)
    {
        lock (_lock)
        {
            if (activeTurnId > 0 && _turns.TryGetValue(activeTurnId, out RecognitionTurn? turn) && turn.Capture is { } capture)
                return capture.TakeSessionAndClear();
            return null;
        }
    }

    public void OpenPreview(long turnId, string? sessionId = null)
    {
        if (turnId <= 0)
            return;

        RecognitionSession? sessionToOpen = null;
        lock (_lock)
        {
            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) || turn.Session is not { } candidate)
                return;
            if (sessionId is not null && !StringComparer.Ordinal.Equals(candidate.ProviderSessionId, sessionId))
                return;
            sessionToOpen = candidate;
        }

        sessionToOpen.OpenPreview(_events);
    }

    public Task<RecognitionOutcome> FinishAsync(long turnId, string sessionId, TimeSpan speechDuration, CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);
        var key = new TerminalOperationKey(turnId, sessionId);
        RecognitionSession session;
        TaskCompletionSource<RecognitionOutcome> owner;

        lock (_lock)
        {
            if (_terminalOperations.TryGetValue(key, out Task<RecognitionOutcome>? existing))
                return existing;

            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) ||
                turn.Session is not { } candidate ||
                !StringComparer.Ordinal.Equals(candidate.ProviderSessionId, sessionId))
            {
                throw new InvalidOperationException($"Recognition session '{sessionId}' is not owned by turn '{turnId}'.");
            }

            session = candidate;
            owner = new TaskCompletionSource<RecognitionOutcome>(TaskCreationOptions.RunContinuationsAsynchronously);
            _terminalOperations.Add(key, owner.Task);
        }

        return RunTerminalAsync(
            finish: true,
            owner,
            session,
            key,
            sessionId,
            speechDuration,
            RecognitionOutcomeKind.Completed,
            default,
            alreadyPublished: false,
            calledFromStreamReader: false,
            cancellationToken);
    }

    public async Task CancelSessionAsync(string sessionId)
    {
        RecognitionSession session;
        lock (_lock)
        {
            if (!_sessionsByProviderId.TryGetValue(sessionId, out session!))
                return;
        }

        await TeardownProviderSessionAsync(session, sessionId).ConfigureAwait(false);
    }

    private void ActivateSessionAudio(RecognitionSession session)
    {
        if (!session.TryActivate(_provider, ScheduleAudioFeedFailure))
            return;

        StartStreamReaderIfUnclaimed(session);
    }

    private void StartStreamReaderIfUnclaimed(RecognitionSession session)
    {
        if (!session.TryClaimStreamReader(out string providerSessionId, out CancellationToken streamToken))
            return;

        Task readerTask = Task.Run(() => RunStreamReaderAsync(session, providerSessionId, streamToken));
        _tasks?.Track(readerTask, "recognition.stream-reader", session.TurnId);
    }

    private async Task RunStreamReaderAsync(RecognitionSession session, string sessionId, CancellationToken streamToken)
    {
        CurrentStreamReaderSession.Value = session;
        try
        {
            if (streamToken.IsCancellationRequested || session.IsClosing)
                return;

            await foreach (AsrResult item in _provider.GetStreamResultAsync(sessionId, streamToken).ConfigureAwait(false))
            {
                if (streamToken.IsCancellationRequested || session.IsClosing)
                    break;
                if (item is not null)
                    session.TryPublishPreview(item, _events);
            }
        }
        catch (OperationCanceledException) when (streamToken.IsCancellationRequested) { }
        catch (ObjectDisposedException) when (streamToken.IsCancellationRequested) { }
        catch (Exception ex)
        {
            if (!streamToken.IsCancellationRequested)
                await HandleBackgroundSessionFaultAsync(session, sessionId, ex, "stream-failed", calledFromStreamReader: true).ConfigureAwait(false);
        }
        finally
        {
            CurrentStreamReaderSession.Value = null;
            session.MarkStreamReaderExited();
        }
    }

    private void ScheduleAudioFeedFailure(RecognitionSession session)
    {
        if (session.ProviderSessionId is not { } sessionId)
            return;

        Task task = Task.Run(() => HandleBackgroundSessionFaultAsync(session, sessionId, session.AudioFeedFailure!, "audio-feed-failed", calledFromStreamReader: false));
        _tasks?.Track(task, "recognition.audio-feed-failure", session.TurnId);
    }

    private async Task HandleBackgroundSessionFaultAsync(RecognitionSession session, string sessionId, Exception ex, string messageKey, bool calledFromStreamReader)
    {
        if (calledFromStreamReader)
            session.MarkStreamFailed(ex);

        if (!TryClaimTerminalOperation(session, sessionId, out TerminalOperationKey key, out TaskCompletionSource<RecognitionOutcome>? owner))
            return;

        _logger.LogError(ex, "ASR background session failed ({Reason}): turnId={TurnId}, sessionId={SessionId}.", messageKey, session.TurnId, sessionId);
        var failure = new AssistantFailure("VBX-CTRL-013", "operation", "recognition", messageKey);
        RecognitionOutcome outcome = await RunTerminalAsync(
            finish: false,
            owner!,
            session,
            key,
            sessionId,
            TimeSpan.Zero,
            RecognitionOutcomeKind.Failed,
            failure,
            alreadyPublished: true,
            calledFromStreamReader,
            CancellationToken.None).ConfigureAwait(false);

        try
        {
            await _control.PublishRecognitionFailedAsync(outcome, CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception publishEx)
        {
            _logger.LogWarning(publishEx, "发布 ASR 故障信号失败: turnId={TurnId}, sessionId={SessionId}.", session.TurnId, sessionId);
        }
    }

    private async Task<RecognitionOutcome> RunTerminalAsync(
        bool finish,
        TaskCompletionSource<RecognitionOutcome> completion,
        RecognitionSession session,
        TerminalOperationKey key,
        string sessionId,
        TimeSpan speechDuration,
        RecognitionOutcomeKind cancelOutcomeKind,
        AssistantFailure cancelFailure,
        bool alreadyPublished,
        bool calledFromStreamReader,
        CancellationToken cancellationToken)
    {
        RecognitionOutcome outcome = default;
        Exception? fault = null;
        try
        {
            outcome = finish
                ? await FinishCoreAsync(session, sessionId, speechDuration, cancellationToken).ConfigureAwait(false)
                : await CancelCoreAsync(session, sessionId, cancelOutcomeKind, cancelFailure, alreadyPublished, calledFromStreamReader).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            fault = ex;
        }
        finally
        {
            RetireSession(session, sessionId);
            RetainCompletedTerminalOperation(key);
        }

        if (fault is null)
        {
            completion.TrySetResult(outcome);
            return outcome;
        }

        completion.TrySetException(fault);
        ExceptionDispatchInfo.Throw(fault);
        return default;
    }

    private async Task<RecognitionOutcome> FinishCoreAsync(RecognitionSession session, string sessionId, TimeSpan speechDuration, CancellationToken cancellationToken)
    {
        try
        {
            await session.BeginFinishAndDrainAsync(_provider, ScheduleAudioFeedFailure, CleanupTimeout, cancellationToken).ConfigureAwait(false);

            if (session.AudioFeedFailure is not null || session.StreamFailure is not null)
            {
                string key = session.AudioFeedFailure is not null ? "audio-feed-failed" : "stream-failed";
                await session.BeginCancelAndDrainAsync(CleanupTimeout).ConfigureAwait(false);
                await CancelProviderSafelyAsync(sessionId).ConfigureAwait(false);
                await StopAndJoinStreamReaderAsync(session, calledFromStreamReader: false).ConfigureAwait(false);
                return new RecognitionOutcome(session.TurnId, session.OperationId, RecognitionOutcomeKind.Failed, null, string.Empty, speechDuration, new AssistantFailure("VBX-CTRL-013", "operation", "recognition", key));
            }

            AsrResult? result = await _provider.FinishSessionAsync(sessionId, cancellationToken).ConfigureAwait(false);
            await StopAndJoinStreamReaderAsync(session, calledFromStreamReader: false).ConfigureAwait(false);

            string? rawText = result?.Text;
            string text = AsrTextNormalizer.Sanitize(rawText);
            if (!string.IsNullOrEmpty(text))
                _audioSnapshots?.Store(session.TurnId, session.TakeAudioSnapshot());

            return new RecognitionOutcome(
                session.TurnId,
                session.OperationId,
                string.IsNullOrEmpty(text) ? RecognitionOutcomeKind.Empty : RecognitionOutcomeKind.Completed,
                rawText,
                text,
                speechDuration,
                default);
        }
        catch (OperationCanceledException)
        {
            await session.BeginCancelAndDrainAsync(CleanupTimeout).ConfigureAwait(false);
            await CancelProviderSafelyAsync(sessionId).ConfigureAwait(false);
            await StopAndJoinStreamReaderAsync(session, calledFromStreamReader: false).ConfigureAwait(false);
            return new RecognitionOutcome(
                session.TurnId,
                session.OperationId,
                RecognitionOutcomeKind.Cancelled,
                null,
                string.Empty,
                speechDuration,
                new AssistantFailure("VBX-CTRL-012", "cancellation", "recognition", "session-cancelled"));
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "ASR recognition failed: turnId={TurnId}, sessionId={SessionId}.", session.TurnId, sessionId);
            await StopAndJoinStreamReaderAsync(session, calledFromStreamReader: false).ConfigureAwait(false);
            return new RecognitionOutcome(
                session.TurnId,
                session.OperationId,
                RecognitionOutcomeKind.Failed,
                null,
                string.Empty,
                speechDuration,
                new AssistantFailure("VBX-CTRL-013", "operation", "recognition", "session-failed"));
        }
        finally
        {
            session.MarkTerminal();
        }
    }

    private async Task<RecognitionOutcome> CancelCoreAsync(
        RecognitionSession session,
        string sessionId,
        RecognitionOutcomeKind outcomeKind,
        AssistantFailure failure,
        bool alreadyPublished,
        bool calledFromStreamReader)
    {
        try
        {
            await session.BeginCancelAndDrainAsync(CleanupTimeout).ConfigureAwait(false);
            await CancelProviderSafelyAsync(sessionId).ConfigureAwait(false);
            await StopAndJoinStreamReaderAsync(session, calledFromStreamReader).ConfigureAwait(false);
            return new RecognitionOutcome(session.TurnId, session.OperationId, outcomeKind, null, string.Empty, TimeSpan.Zero, failure, alreadyPublished);
        }
        finally
        {
            session.MarkTerminal();
        }
    }

    private async Task TeardownProviderSessionAsync(RecognitionSession session, string sessionId)
    {
        try
        {
            var failure = new AssistantFailure("VBX-CTRL-012", "cancellation", "recognition", "session-cancelled");
            bool calledFromStreamReader = ReferenceEquals(CurrentStreamReaderSession.Value, session);
            if (!TryClaimTerminalOperation(session, sessionId, out TerminalOperationKey key, out TaskCompletionSource<RecognitionOutcome>? owner, out Task<RecognitionOutcome>? existing))
            {
                if (!calledFromStreamReader && existing is not null)
                    _ = await existing.ConfigureAwait(false);
                return;
            }

            _ = await RunTerminalAsync(false, owner!, session, key, sessionId, TimeSpan.Zero, RecognitionOutcomeKind.Cancelled, failure, alreadyPublished: true, calledFromStreamReader, CancellationToken.None).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "取消未使用的 ASR 会话失败: {SessionId}", sessionId);
        }
    }

    private async Task StopAndJoinStreamReaderAsync(RecognitionSession session, bool calledFromStreamReader)
    {
        Debug.Assert(calledFromStreamReader || !ReferenceEquals(CurrentStreamReaderSession.Value, session));
        if (calledFromStreamReader)
            return;

        session.CancelStreamReader();
        try { await session.WaitForStreamReaderExitAsync(CleanupTimeout).ConfigureAwait(false); }
        catch (TimeoutException) { _logger.LogWarning("等待 ASR 流阅读器退出超时: turnId={TurnId}", session.TurnId); }
    }

    private async Task CancelProviderSafelyAsync(string sessionId)
    {
        try
        {
            using var cleanupCts = new CancellationTokenSource(CleanupTimeout);
            await _provider.CancelSessionAsync(sessionId, cleanupCts.Token).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "取消 ASR 后端会话失败: {SessionId}", sessionId);
        }
    }

    private bool TryClaimTerminalOperation(
        RecognitionSession session,
        string sessionId,
        out TerminalOperationKey key,
        out TaskCompletionSource<RecognitionOutcome>? owner)
        => TryClaimTerminalOperation(session, sessionId, out key, out owner, out _);

    private bool TryClaimTerminalOperation(
        RecognitionSession session,
        string sessionId,
        out TerminalOperationKey key,
        out TaskCompletionSource<RecognitionOutcome>? owner,
        out Task<RecognitionOutcome>? existing)
    {
        key = new TerminalOperationKey(session.TurnId, sessionId);
        lock (_lock)
        {
            if (_terminalOperations.TryGetValue(key, out existing))
            {
                owner = null;
                return false;
            }

            owner = new TaskCompletionSource<RecognitionOutcome>(TaskCreationOptions.RunContinuationsAsynchronously);
            _terminalOperations.Add(key, owner.Task);
            existing = owner.Task;
            return true;
        }
    }

    private bool AttachProviderSession(RecognitionSession session, string providerSessionId)
    {
        lock (_lock)
        {
            if (!session.TryAttach(providerSessionId))
                return false;

            _sessionsByProviderId.Add(providerSessionId, session);
            return true;
        }
    }

    private void RetireSession(RecognitionSession session, string? sessionId)
    {
        session.ClosePreview();
        lock (_lock)
        {
            MarkTurnRetiredLocked(session.TurnId);
            if (_turns.TryGetValue(session.TurnId, out RecognitionTurn? turn))
            {
                if (ReferenceEquals(turn.Session, session))
                    _turns.Remove(session.TurnId);
                else
                {
                    turn.FeederPending.Clear();
                    turn.Capture = null;
                    if (turn.IsEmpty)
                        _turns.Remove(session.TurnId);
                }
            }

            if (sessionId is not null && _sessionsByProviderId.TryGetValue(sessionId, out RecognitionSession? byProvider) && ReferenceEquals(byProvider, session))
                _sessionsByProviderId.Remove(sessionId);
        }
    }

    private void RetainCompletedTerminalOperation(TerminalOperationKey key)
    {
        lock (_lock)
        {
            _completedTerminalOperations.Enqueue(key);
            while (_completedTerminalOperations.Count > TerminalOperationRetentionCapacity)
            {
                TerminalOperationKey expired = _completedTerminalOperations.Dequeue();
                _terminalOperations.Remove(expired);
            }
        }
    }

    private void MarkTurnRetiredLocked(long turnId)
    {
        if (turnId <= 0 || !_retiredTurns.Add(turnId))
            return;

        _retiredTurnOrder.Enqueue(turnId);
        while (_retiredTurnOrder.Count > TerminalOperationRetentionCapacity)
            _retiredTurns.Remove(_retiredTurnOrder.Dequeue());
    }

    private RecognitionTurn GetOrCreateTurnLocked(long turnId)
    {
        if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn))
        {
            turn = new RecognitionTurn();
            _turns.Add(turnId, turn);
        }

        return turn;
    }

    private readonly record struct TerminalOperationKey(long TurnId, string SessionId);
}
