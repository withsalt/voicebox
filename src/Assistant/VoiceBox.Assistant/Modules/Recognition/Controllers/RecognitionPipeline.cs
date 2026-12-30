using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;
using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.Assistant.Modules.Recognition.Controllers;

/// <summary>
/// Owns streaming ASR session lifecycle, synchronous per-turn session creation,
/// single-channel <see cref="AudioSegment"/> feeding backed by <see cref="AudioTrack"/>,
/// streaming preview orchestration, and unified terminal Finish/Cancel convergence.
/// </summary>
internal sealed class RecognitionPipeline
{
    private static readonly TimeSpan DefaultCleanupTimeout = TimeSpan.FromSeconds(5);
    private static readonly AsyncLocal<RecognitionSession?> CurrentStreamReaderSession = new();

    private const int TerminalOperationRetentionCapacity = 256;

    private readonly IStreamASRService _provider;
    private readonly IRecognitionSignalPublisher _control;
    private readonly AudioTrack _processedTrack;
    private readonly ILogger _logger;
    private readonly TurnSlots? _audioSnapshots;
    private readonly AssistantTaskSupervisor? _tasks;
    private readonly AssistantEventPublisher? _events;
    private readonly object _lock = new();
    private readonly Dictionary<long, RecognitionSession> _sessionsByTurnId = [];
    private readonly Dictionary<string, RecognitionSession> _sessionsByProviderId = new(StringComparer.Ordinal);
    private readonly Dictionary<TerminalOperationKey, Task<RecognitionOutcome>> _terminalOperations = [];
    private readonly Queue<TerminalOperationKey> _completedTerminalOperations = [];

    public RecognitionPipeline(
        IStreamASRService provider,
        IRecognitionSignalPublisher control,
        AudioTrack processedTrack,
        ILogger logger,
        TurnSlots? audioSnapshots = null,
        AssistantTaskSupervisor? tasks = null,
        AssistantEventPublisher? events = null)
    {
        _provider = provider ?? throw new ArgumentNullException(nameof(provider));
        _control = control ?? throw new ArgumentNullException(nameof(control));
        _processedTrack = processedTrack ?? throw new ArgumentNullException(nameof(processedTrack));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _audioSnapshots = audioSnapshots;
        _tasks = tasks;
        _events = events;
    }

    internal TimeSpan CleanupTimeout { get; init; } = DefaultCleanupTimeout;

    /// <summary>
    /// Synchronously creates and registers a <see cref="RecognitionSession"/> for <paramref name="turnId"/>
    /// and attaches any sample-bounded initial pre-roll / candidate <see cref="AudioSegment"/> to be drained
    /// strictly before live channel segments.
    /// </summary>
    public RecognitionSession? OpenSession(
        long turnId,
        long operationId,
        CancellationToken runToken,
        AudioSegment initialSegment,
        long expectedTrackGeneration,
        out bool capacityOverflow)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId));
        if (operationId <= 0)
            throw new ArgumentOutOfRangeException(nameof(operationId));

        capacityOverflow = false;
        var session = new RecognitionSession(turnId, operationId, _processedTrack, captureAudio: _audioSnapshots is not null, runToken: runToken, owner: this);

        if (!session.TryAttachInitialSegment(in initialSegment, expectedTrackGeneration))
        {
            session.MarkTerminal();
            capacityOverflow = true;
            return null;
        }

        lock (_lock)
        {
            if (!_sessionsByTurnId.TryAdd(turnId, session))
            {
                session.MarkTerminal();
                throw new InvalidOperationException($"Recognition session for turn '{turnId}' is already open.");
            }
        }

        return session;
    }

    public async Task StartProviderSessionAsync(RecognitionSession session, CancellationToken cancellationToken)
    {
        ArgumentNullException.ThrowIfNull(session);
        if (session.IsCancelled || cancellationToken.IsCancellationRequested)
        {
            session.MarkTerminal();
            RetireSession(session, null);
            return;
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

            bool accepted = await _control.PublishRecognitionStartedAsync(
                session.TurnId,
                session.OperationId,
                providerSessionId,
                cancellationToken).ConfigureAwait(false);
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
                new RecognitionOutcome(session.TurnId, session.OperationId, RecognitionOutcomeKind.Failed, null, string.Empty, TimeSpan.Zero, failure),
                cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            if (session.IsTerminal)
                RetireSession(session, providerSessionId);
        }
    }

    public RecognitionSession? GetActiveSession(long turnId)
    {
        if (turnId <= 0)
            return null;

        lock (_lock)
            return _sessionsByTurnId.TryGetValue(turnId, out RecognitionSession? session) ? session : null;
    }

    public bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration = 0)
    {
        if (!segment.IsNonEmpty)
            return true;

        RecognitionSession? session = GetActiveSession(turnId);
        return session is null || session.TryAdvanceAudio(in segment, expectedTrackGeneration);
    }

    public bool HasAttachedSession(long turnId) => GetActiveSession(turnId)?.IsAcceptedByControl == true;

    public void ResetAudio(long turnId) => GetActiveSession(turnId)?.ClearPendingAudio();

    public bool TryAcceptStartedSession(long turnId, string sessionId, out bool speechAlreadyEnded, out TimeSpan speechDuration)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);
        speechAlreadyEnded = false;
        speechDuration = TimeSpan.Zero;

        return GetActiveSession(turnId) is { } session && session.TryAcceptStarted(sessionId, out speechAlreadyEnded, out speechDuration);
    }

    public bool TryMarkSpeechEnded(long turnId, TimeSpan duration, out string? readySessionId)
    {
        readySessionId = null;
        return GetActiveSession(turnId) is { } session && session.TryMarkSpeechEnded(duration, out readySessionId);
    }

    public string? AbandonTurn(long turnId)
    {
        if (turnId <= 0)
            return null;

        RecognitionSession? session;
        lock (_lock)
        {
            if (!_sessionsByTurnId.Remove(turnId, out session))
                return null;
        }

        return session.Abandon();
    }

    public void ReleaseTurn(long turnId)
    {
        if (turnId <= 0)
            return;

        lock (_lock)
            _sessionsByTurnId.Remove(turnId);
    }

    public void OpenPreview(long turnId, string? sessionId = null)
    {
        RecognitionSession? session = GetActiveSession(turnId);
        if (session is null)
            return;
        if (sessionId is not null && !StringComparer.Ordinal.Equals(session.ProviderSessionId, sessionId))
            return;

        session.OpenPreview(_events);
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

            if (!_sessionsByProviderId.TryGetValue(sessionId, out RecognitionSession? candidate) || candidate.TurnId != turnId)
                throw new InvalidOperationException($"Recognition session '{sessionId}' is not owned by turn '{turnId}'.");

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

    internal void TrackFeedTask(RecognitionSession session, Task feedTask)
        => _tasks?.Track(feedTask, "recognition.audio-feed", session.TurnId);

    internal void ScheduleAudioFeedFailure(RecognitionSession session)
    {
        if (session.ProviderSessionId is not { } sessionId)
            return;

        Task task = Task.Run(() => HandleBackgroundSessionFaultAsync(
            session,
            sessionId,
            session.AudioFeedFailure!,
            "audio-feed-failed",
            calledFromStreamReader: false));
        _tasks?.Track(task, "recognition.audio-feed-failure", session.TurnId);
    }

    private void ActivateSessionAudio(RecognitionSession session)
    {
        if (!session.TryStartFeeding(_provider))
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

    private async Task HandleBackgroundSessionFaultAsync(
        RecognitionSession session,
        string sessionId,
        Exception ex,
        string messageKey,
        bool calledFromStreamReader)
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

    private async Task<RecognitionOutcome> FinishCoreAsync(
        RecognitionSession session,
        string sessionId,
        TimeSpan speechDuration,
        CancellationToken cancellationToken)
    {
        try
        {
            await session.BeginFinishAndDrainAsync(_provider, CleanupTimeout, cancellationToken).ConfigureAwait(false);

            if (session.AudioFeedFailure is not null || session.StreamFailure is not null)
            {
                string key = session.AudioFeedFailure is not null ? "audio-feed-failed" : "stream-failed";
                await session.BeginCancelAndDrainAsync(CleanupTimeout).ConfigureAwait(false);
                await CancelProviderSafelyAsync(sessionId).ConfigureAwait(false);
                await StopAndJoinStreamReaderAsync(session, calledFromStreamReader: false).ConfigureAwait(false);
                return new RecognitionOutcome(
                    session.TurnId,
                    session.OperationId,
                    RecognitionOutcomeKind.Failed,
                    null,
                    string.Empty,
                    speechDuration,
                    new AssistantFailure("VBX-CTRL-013", "operation", "recognition", key));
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
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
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
            if (!TryClaimTerminalOperation(
                session,
                sessionId,
                out TerminalOperationKey key,
                out TaskCompletionSource<RecognitionOutcome>? owner,
                out Task<RecognitionOutcome>? existing))
            {
                if (!calledFromStreamReader && existing is not null)
                    _ = await existing.ConfigureAwait(false);
                return;
            }

            _ = await RunTerminalAsync(
                finish: false,
                owner!,
                session,
                key,
                sessionId,
                TimeSpan.Zero,
                RecognitionOutcomeKind.Cancelled,
                failure,
                alreadyPublished: true,
                calledFromStreamReader,
                CancellationToken.None).ConfigureAwait(false);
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
            if (_sessionsByTurnId.TryGetValue(session.TurnId, out RecognitionSession? active) && ReferenceEquals(active, session))
                _sessionsByTurnId.Remove(session.TurnId);

            if (sessionId is not null &&
                _sessionsByProviderId.TryGetValue(sessionId, out RecognitionSession? byProvider) &&
                ReferenceEquals(byProvider, session))
            {
                _sessionsByProviderId.Remove(sessionId);
            }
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

    private readonly record struct TerminalOperationKey(long TurnId, string SessionId);
}
