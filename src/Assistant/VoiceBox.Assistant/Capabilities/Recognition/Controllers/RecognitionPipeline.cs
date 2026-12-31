using Microsoft.Extensions.Logging;
using System.Diagnostics;
using System.Runtime.ExceptionServices;
using VoiceBox.Assistant.Capabilities.Recognition.Contracts;
using VoiceBox.Assistant.Capabilities.Recognition.Models;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.CoreDomain.Text;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AsrService.Models;

namespace VoiceBox.Assistant.Capabilities.Recognition.Controllers;

/// <summary>
/// 管理流式 ASR 会话生命周期、同步开会话、基于 <see cref="AudioTrack"/> 的单通道喂音、流式预览与终态原子收敛（Finish/Cancel）。
/// 所有外部通知统一经 <see cref="IRecognitionObserver"/> 单向发出，所有超时严格注入 <see cref="TimeProvider"/>。
/// </summary>
internal sealed class RecognitionPipeline
{
    private static readonly TimeSpan DefaultCleanupTimeout = TimeSpan.FromSeconds(5);
    private static readonly AsyncLocal<RecognitionSession?> CurrentStreamReaderSession = new();

    private const int TerminalOperationRetentionCapacity = 256;

    private readonly IStreamingAsrService _provider;
    private readonly IRecognitionObserver _observer;
    private readonly AudioTrack _processedTrack;
    private readonly TimeProvider _timeProvider;
    private readonly ILogger _logger;
    private readonly IRuntimeTaskTracker? _tasks;
    private readonly bool _captureAudio;
    private readonly Lock _lock = new();
    private readonly Dictionary<long, RecognitionSession> _sessionsByTurnId = [];
    private readonly Dictionary<string, RecognitionSession> _sessionsByProviderId = new(StringComparer.Ordinal);
    private readonly Dictionary<TerminalOperationKey, Task<RecognitionOutcome>> _terminalOperations = [];
    private readonly Queue<TerminalOperationKey> _completedTerminalOperations = [];

    public RecognitionPipeline(
        AssistantContext context,
        IStreamingAsrService provider,
        IRecognitionObserver observer,
        AudioTrack processedTrack,
        bool captureAudio = false,
        ILogger? logger = null)
    {
        ArgumentNullException.ThrowIfNull(context);
        _provider = provider ?? throw new ArgumentNullException(nameof(provider));
        _observer = observer ?? throw new ArgumentNullException(nameof(observer));
        _processedTrack = processedTrack ?? throw new ArgumentNullException(nameof(processedTrack));
        _timeProvider = context.Time;
        _logger = logger ?? context.Loggers.CreateLogger<RecognitionPipeline>();
        _tasks = context.Tasks;
        _captureAudio = captureAudio;
    }

    internal TimeSpan CleanupTimeout { get; init; } = DefaultCleanupTimeout;

    public RecognitionSession? OpenSession(
        long turnId,
        long operationId,
        CancellationToken runToken,
        AudioSegment initialSegment,
        long expectedTrackGeneration,
        out bool capacityOverflow,
        IDisposable? turnTokenLease = null)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId));
        if (operationId <= 0)
            throw new ArgumentOutOfRangeException(nameof(operationId));

        capacityOverflow = false;
        var session = new RecognitionSession(turnId, operationId, _processedTrack, _timeProvider, _captureAudio, runToken, owner: this, turnTokenLease);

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

            bool accepted = await _observer
                .PublishRecognitionStartedAsync(session.TurnId, session.OperationId, providerSessionId, cancellationToken)
                .ConfigureAwait(false);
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
            await _observer
                .PublishRecognitionFailedAsync(
                    new RecognitionOutcome(session.TurnId, session.OperationId, RecognitionOutcomeKind.Failed, null, string.Empty, TimeSpan.Zero, failure),
                    cancellationToken)
                .ConfigureAwait(false);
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

        session.OpenPreview(_observer);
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

    internal void TrackFeedTask(RecognitionSession session, Task feedTask) => TrackOrObserveTask(feedTask, "recognition.audio-feed", session.TurnId);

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
        TrackOrObserveTask(task, "recognition.audio-feed-failure", session.TurnId);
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
        TrackOrObserveTask(readerTask, "recognition.stream-reader", session.TurnId);
    }

    private void TrackOrObserveTask(Task task, string operationName, long turnId)
    {
        if (_tasks is not null)
        {
            _tasks.Track(task, operationName, turnId);
            return;
        }

        _ = task.ContinueWith(
            static (completed, state) =>
            {
                if (completed.Exception is { } ex)
                    ((ILogger)state!).LogDebug(ex.Flatten(), "Recognition background task faulted without task tracker.");
            },
            _logger,
            CancellationToken.None,
            TaskContinuationOptions.OnlyOnFaulted | TaskContinuationOptions.ExecuteSynchronously,
            TaskScheduler.Default);
    }

    private async Task RunStreamReaderAsync(RecognitionSession session, string sessionId, CancellationToken streamToken)
    {
        CurrentStreamReaderSession.Value = session;
        try
        {
            if (streamToken.IsCancellationRequested || session.IsClosing)
                return;

            await foreach (AsrResult item in _provider.StreamResultsAsync(sessionId, streamToken).ConfigureAwait(false))
            {
                if (streamToken.IsCancellationRequested || session.IsClosing)
                    break;
                if (item is not null)
                    session.TryPublishPreview(item, _observer);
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
            await _observer.PublishRecognitionFailedAsync(outcome, CancellationToken.None).ConfigureAwait(false);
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
            string text = TranscriptTextRules.Sanitize(rawText);
            if (!string.IsNullOrEmpty(text) && _captureAudio)
                _observer.OnAudioSnapshotCaptured(session.TurnId, session.TakeAudioSnapshot());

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
            await session.BeginCancelAndDrainAsync(CleanupTimeout, skipFeedDrainWait: ex is TimeoutException).ConfigureAwait(false);
            await CancelProviderSafelyAsync(sessionId).ConfigureAwait(false);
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
            using var cleanupCts = new CancellationTokenSource(CleanupTimeout, _timeProvider);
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

            if (sessionId is not null
                && _sessionsByProviderId.TryGetValue(sessionId, out RecognitionSession? byProvider)
                && ReferenceEquals(byProvider, session))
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
