using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Modules.Recognition.Formatting;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Modules.Recognition.State;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;

namespace VoiceBox.Assistant.Modules.Recognition.Controllers;

internal sealed class RecognitionModule : IRecognitionAudioFeeder, IRecognitionCaptureOwner, IRecognitionSessionControl
{
    private static readonly TimeSpan DefaultCleanupTimeout = TimeSpan.FromSeconds(5);
    private static readonly AsyncLocal<RecognitionSession?> CurrentStreamReaderSession = new();
    private const int ActiveAudioCapacity = 256;
    private const int TerminalOperationRetentionCapacity = 256;

    private readonly IRecognitionProviderAdapter _provider;
    private readonly IRecognitionSignalPublisher _control;
    private readonly ILogger _logger;
    private readonly IRecognitionAudioSnapshot? _audioSnapshots;
    private readonly IRuntimeTaskTracker? _taskTracker;
    private readonly IRecognitionPreviewSink? _previewSink;
    private readonly object _lock = new();
    private readonly Dictionary<long, RecognitionTurn> _turns = [];
    private readonly Dictionary<string, RecognitionSession> _sessionsByProviderId = new(StringComparer.Ordinal);
    private readonly Dictionary<TerminalOperationKey, Task<RecognitionOutcome>> _terminalOperations = [];
    private readonly Queue<TerminalOperationKey> _completedTerminalOperations = [];
    private readonly SemaphoreSlim _audioWakeup = new(0);
    private CancellationToken _pumpRunToken;
    private int _audioWakeupPending;
    private int _audioPumpStarted;

    public RecognitionModule(
        IRecognitionProviderAdapter provider,
        IRecognitionSignalPublisher control,
        ILogger logger,
        IRecognitionAudioSnapshot? audioSnapshots = null,
        IRuntimeTaskTracker? taskTracker = null,
        IRecognitionPreviewSink? previewSink = null)
    {
        _provider = provider ?? throw new ArgumentNullException(nameof(provider));
        _control = control ?? throw new ArgumentNullException(nameof(control));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _audioSnapshots = audioSnapshots;
        _taskTracker = taskTracker;
        _previewSink = previewSink;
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

            session = new RecognitionSession(turnId, operationId, captureAudio: _audioSnapshots is not null, runToken: _pumpRunToken, prepareToken: cancellationToken);
            turn.Session = session;
            while (turn.FeederPending.TryDequeue(out float[]? audio))
                session.TryEnqueue(audio);
        }

        string? providerSessionId = null;
        bool attached = false;
        try
        {
            Debug.Assert(!Monitor.IsEntered(_lock));
            providerSessionId = await _provider.StartSessionAsync(cancellationToken).ConfigureAwait(false);
            attached = AttachProviderSession(session, providerSessionId);
            if (!attached)
            {
                await TeardownProviderSessionAsync(session, providerSessionId).ConfigureAwait(false);
                return;
            }

            if (cancellationToken.IsCancellationRequested)
            {
                await TeardownProviderSessionAsync(session, providerSessionId).ConfigureAwait(false);
                return;
            }

            Debug.Assert(!Monitor.IsEntered(_lock));
            bool accepted = await _control.PublishRecognitionStartedAsync(turnId, session.OperationId, providerSessionId, cancellationToken).ConfigureAwait(false);
            if (accepted)
            {
                // RecognitionStarted is the control-plane ownership boundary. Bootstrap audio is
                // supplied there and must precede capture frames queued while the provider opened.
                ActivateSessionAudio(session);
            }
            else
            {
                await TeardownProviderSessionAsync(session, providerSessionId).ConfigureAwait(false);
            }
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
            Debug.Assert(!Monitor.IsEntered(_lock));
            await _control.PublishRecognitionFailedAsync(
                new RecognitionOutcome(turnId, session.OperationId, RecognitionOutcomeKind.Failed, null, string.Empty, TimeSpan.Zero, failure),
                cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            // Start cancellation/failure may happen before a provider id exists, so it cannot
            // always flow through the terminal-operation path. Retire any terminal session here
            // as a final ownership backstop; the operation path performs the same idempotent
            // removal after Finish/Cancel.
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
            RecognitionTurn turn = GetOrCreateTurnLocked(turnId);
            session = turn.Session;
            if (session is null)
            {
                if (turn.FeederPending.Count >= ActiveAudioCapacity)
                    return false;

                turn.FeederPending.Enqueue(audio.ToArray());
                return true;
            }
        }

        if (session.TryBeginDirectFeed(out string sessionId))
        {
            try
            {
                _provider.FeedAudio(sessionId, audio);
                session.CaptureForwardedAudio(audio);
            }
            catch (Exception ex)
            {
                session.MarkAudioFeedFailed(ex);
                throw;
            }
            finally
            {
                session.EndDirectFeed();
                if (session.HasPendingAudio)
                    SignalAudioPump();
            }

            return true;
        }

        if (!session.TryEnqueue(audio, ActiveAudioCapacity))
        {
            // A capture callback may race the control-loop cleanup of a failed/stale session.
            // Such PCM no longer belongs to a live turn and must be ignored, not escalated as a
            // capacity fault; genuine bounded-queue exhaustion remains a hard failure.
            return session.IsClosing;
        }

        SignalAudioPump();
        return true;
    }

    bool IRecognitionAudioFeeder.HasAttachedSession(long turnId)
    {
        lock (_lock)
            return _turns.TryGetValue(turnId, out RecognitionTurn? turn) && turn.Capture?.SessionId is not null;
    }

    public ValueTask DrainAudioAsync()
    {
        RecognitionSession[] sessions;
        lock (_lock)
            sessions = SnapshotActiveSessionsLocked();

        foreach (RecognitionSession session in sessions)
            DrainSessionAudio(session);
        return ValueTask.CompletedTask;
    }

    public Task StartAudioPump(CancellationToken cancellationToken)
    {
        if (Interlocked.Exchange(ref _audioPumpStarted, 1) != 0)
            throw new InvalidOperationException("Recognition audio pump can only be started once.");

        lock (_lock)
            _pumpRunToken = cancellationToken;

        return RunAudioPumpAsync(cancellationToken);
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

    /// <summary>Returns the provider session identity owned by this module for a turn.</summary>
    public bool TryGetProviderSession(long turnId, out long operationId, out string? sessionId)
    {
        lock (_lock)
        {
            operationId = 0;
            sessionId = null;
            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) ||
                turn.Session is not { ProviderSessionId: { } providerSessionId } session)
            {
                return false;
            }

            operationId = session.OperationId;
            sessionId = providerSessionId;
            return true;
        }
    }

    /// <summary>
    /// Classifies capture audio for the active or validation turn. Provider session identity and
    /// all PCM admitted before that session is ready are kept in this module; the caller supplies
    /// only committed snapshot facts and the candidate pre-roll port.
    /// </summary>
    public SpeakingDecision ObserveCaptureAudio(long activeTurnId, AssistantState conversationState, ReadOnlySpan<float> audio, BargeInValidationCaptureSnapshot validation)
    {
        if (audio.IsEmpty)
            return default;

        lock (_lock)
        {
            long validationTurnId = validation.TurnId;
            long turnId = validationTurnId != 0 ? validationTurnId : activeTurnId;
            if (turnId <= 0)
                return default;

            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) || turn.Capture is null)
            {
                // Late VAD audio after Finish retired this turn has no capture owner. Do not
                // resurrect an empty ledger entry for every completed conversation turn.
                if (validationTurnId == 0 && conversationState != AssistantState.Listening)
                    return default;

                turn ??= GetOrCreateTurnLocked(turnId);
            }

            return turn.GetOrCreateCapture().ObserveAudio(turnId, activeTurnId, conversationState, audio, validation, ActiveAudioCapacity);
        }
    }

    public SpeechEndedDecision ObserveCaptureSpeechEnded(long activeTurnId, long validationTurnId, AssistantState conversationState, TimeSpan duration)
    {
        lock (_lock)
        {
            long turnId = validationTurnId != 0 ? validationTurnId : activeTurnId;
            if (turnId <= 0)
                return default;

            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) || turn.Capture is null)
            {
                // A late endpoint has no owner once Finish retired the capture ledger. Only
                // listening or validation can establish a new pre-session capture record.
                if (conversationState != AssistantState.Listening && validationTurnId == 0)
                    return default;

                turn ??= GetOrCreateTurnLocked(turnId);
            }

            return turn.GetOrCreateCapture().ObserveSpeechEnded(turnId, validationTurnId, conversationState, duration);
        }
    }

    /// <summary>Attaches a provider session after its RecognitionStarted signal is admitted.</summary>
    public bool TryAttachCaptureSession(
        long turnId,
        string sessionId,
        bool isValidationTurn,
        IReadOnlyList<float[]> bootstrapAudio,
        out bool speechAlreadyEnded,
        out TimeSpan speechDuration)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(sessionId);
        ArgumentNullException.ThrowIfNull(bootstrapAudio);
        speechAlreadyEnded = false;
        speechDuration = TimeSpan.Zero;
        if (bootstrapAudio.Count > ActiveAudioCapacity)
            return false;

        RecognitionSession session;
        List<float[]> ownedBootstrap = new(bootstrapAudio.Count + ActiveAudioCapacity);
        ownedBootstrap.AddRange(bootstrapAudio);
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
            capture.SetValidation(isValidationTurn);
            capture.DrainPendingInto(ownedBootstrap);
        }

        while (true)
        {
            if (!session.TryEnqueueOwnedBootstrap(ownedBootstrap, ActiveAudioCapacity))
                return false;

            ownedBootstrap = [];
            bool attached = false;
            lock (_lock)
            {
                if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) ||
                    !ReferenceEquals(turn.Session, session) ||
                    !StringComparer.Ordinal.Equals(session.ProviderSessionId, sessionId))
                {
                    return false;
                }

                RecognitionCaptureState capture = turn.GetOrCreateCapture();
                capture.DrainPendingInto(ownedBootstrap);
                if (ownedBootstrap.Count == 0)
                {
                    // Session identity is published only after every frame that raced the owned
                    // handoff was installed in the priority bootstrap queue. Frames arriving
                    // after this point use the ordinary queue and therefore cannot overtake it.
                    capture.PublishAttachedSession(sessionId, out speechAlreadyEnded, out speechDuration);
                    attached = true;
                }
            }

            if (attached)
                break;
        }

        // The session may have accumulated PCM while the provider was starting. Open admission
        // only after the owned pre-roll batch is installed, start the supervised stream reader,
        // then drain before direct feed begins.
        ActivateSessionAudio(session);
        return true;
    }

    public bool CanEnterCaptureRecognizing(long turnId, string asrSessionId, AssistantState conversationState, out bool isValidationTurn)
    {
        lock (_lock)
        {
            isValidationTurn = false;
            return _turns.TryGetValue(turnId, out RecognitionTurn? turn) &&
                turn.Capture is { } capture &&
                capture.CanEnterRecognizing(asrSessionId, conversationState, out isValidationTurn);
        }
    }

    public bool CommitEnterCaptureRecognizing(long turnId, string asrSessionId, bool isValidationTurn)
    {
        lock (_lock)
        {
            return _turns.TryGetValue(turnId, out RecognitionTurn? turn) &&
                turn.Capture is { } capture &&
                capture.CommitEnterRecognizing(asrSessionId, isValidationTurn);
        }
    }

    public string? GetCaptureSessionId(long activeTurnId, long validationTurnId)
    {
        lock (_lock)
        {
            if (activeTurnId != 0 &&
                _turns.TryGetValue(activeTurnId, out RecognitionTurn? active) &&
                active.Capture?.SessionId is { } activeSessionId)
            {
                return activeSessionId;
            }

            return validationTurnId != 0 && _turns.TryGetValue(validationTurnId, out RecognitionTurn? validation) ? validation.Capture?.SessionId : null;
        }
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

    public void ClearCaptureSessionId(long turnId)
    {
        lock (_lock)
        {
            if (_turns.TryGetValue(turnId, out RecognitionTurn? turn))
                turn.Capture?.ClearSessionId();
        }
    }

    public string? TakeAbandonedCaptureSession(long activeTurnId, long validationTurnId)
    {
        lock (_lock)
        {
            // The capture state intentionally clears SessionId when recognition begins. Stop and
            // wakeup cleanup must still be able to find a provider session in the small interval
            // before (or without) a terminal operation, so fall back to the module's authoritative
            // turn/session registry. A terminal operation remains exactly-once through
            // _terminalOperations even if cleanup races FinishAsync.
            string? active = TakeAbandonedTurnSessionLocked(activeTurnId);
            if (active is not null || validationTurnId == activeTurnId)
                return active;

            return TakeAbandonedTurnSessionLocked(validationTurnId);
        }
    }

    private string? TakeAbandonedTurnSessionLocked(long turnId)
    {
        if (turnId <= 0 || !_turns.TryGetValue(turnId, out RecognitionTurn? turn))
            return null;

        string? sessionId = turn.Capture?.TakeSessionAndClear();
        if (sessionId is not null)
            return sessionId;

        return turn.Session is { IsTerminal: false } session ? session.ProviderSessionId : null;
    }

    public void ReleaseCaptureTurn(long turnId)
    {
        lock (_lock)
        {
            if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn))
                return;

            turn.Capture = null;
            if (turn.IsEmpty)
                _turns.Remove(turnId);
        }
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

    private RecognitionSession[] SnapshotActiveSessionsLocked()
    {
        if (_turns.Count == 0)
            return [];

        var sessions = new List<RecognitionSession>(_turns.Count);
        foreach (RecognitionTurn turn in _turns.Values)
        {
            if (turn.Session is { } session)
                sessions.Add(session);
        }

        return sessions.Count == 0 ? [] : sessions.ToArray();
    }

    public Task<RecognitionOutcome> FinishAsync(long turnId, string sessionId, TimeSpan speechDuration, CancellationToken cancellationToken)
    {
        var operationKey = new TerminalOperationKey(turnId, sessionId);
        RecognitionSession session;
        TaskCompletionSource<RecognitionOutcome> owner;
        lock (_lock)
        {
            if (_terminalOperations.TryGetValue(operationKey, out Task<RecognitionOutcome>? existing))
                return existing;

            // Ownership lookup and terminal-operation registration are one atomic claim. Without
            // this, a concurrent finisher can retire the session after the deduplication lookup
            // but before RequireSessionLocked, causing a valid duplicate Finish to fail spuriously.
            session = RequireSessionLocked(turnId, sessionId);
            owner = RegisterTerminalOperationLocked(operationKey);
        }

        return StartTerminalOperation(owner, session, operationKey, sessionId, speechDuration, cancellationToken);
    }

    private Task<RecognitionOutcome> GetOrStartCancelOperation(
        RecognitionSession session,
        string sessionId,
        RecognitionOutcomeKind outcomeKind,
        AssistantFailure failure,
        bool alreadyPublished)
    {
        var operationKey = new TerminalOperationKey(session.TurnId, sessionId);
        TaskCompletionSource<RecognitionOutcome> owner;
        lock (_lock)
        {
            if (_terminalOperations.TryGetValue(operationKey, out Task<RecognitionOutcome>? existing))
                return existing;

            owner = RegisterTerminalOperationLocked(operationKey);
        }

        _ = CompleteCancelOperationAsync(owner, session, operationKey, sessionId, outcomeKind, failure, alreadyPublished, calledFromStreamReader: false);
        return owner.Task;
    }

    private bool TryClaimTerminalOperation(
        RecognitionSession session,
        string sessionId,
        out TerminalOperationKey operationKey,
        out TaskCompletionSource<RecognitionOutcome>? owner)
    {
        operationKey = new TerminalOperationKey(session.TurnId, sessionId);
        lock (_lock)
        {
            if (_terminalOperations.ContainsKey(operationKey))
            {
                owner = null;
                return false;
            }

            owner = RegisterTerminalOperationLocked(operationKey);
            return true;
        }
    }

    private TaskCompletionSource<RecognitionOutcome> RegisterTerminalOperationLocked(TerminalOperationKey operationKey)
    {
        var owner = new TaskCompletionSource<RecognitionOutcome>(TaskCreationOptions.RunContinuationsAsynchronously);
        _terminalOperations.Add(operationKey, owner.Task);
        return owner;
    }

    private Task<RecognitionOutcome> StartTerminalOperation(
        TaskCompletionSource<RecognitionOutcome> owner,
        RecognitionSession session,
        TerminalOperationKey operationKey,
        string sessionId,
        TimeSpan speechDuration,
        CancellationToken cancellationToken)
    {
        // Starting an async method executes synchronously until its first incomplete await. Start
        // it only after releasing the ownership lock so provider Feed/Finish can never run under
        // that lock, even when the provider completes synchronously.
        _ = CompleteTerminalOperationAsync(owner, session, operationKey, sessionId, speechDuration, cancellationToken);
        return owner.Task;
    }

    private async Task CompleteTerminalOperationAsync(
        TaskCompletionSource<RecognitionOutcome> completion,
        RecognitionSession session,
        TerminalOperationKey operationKey,
        string sessionId,
        TimeSpan speechDuration,
        CancellationToken cancellationToken)
    {
        RecognitionOutcome outcome = default;
        Exception? failure = null;
        try
        {
            outcome = await FinishCoreAsync(session, sessionId, speechDuration, cancellationToken).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            failure = ex;
        }
        finally
        {
            RetireSession(session, sessionId);
            RetainCompletedTerminalOperation(operationKey);
        }

        // Publish completion only after every live ownership registry has released the session.
        // Awaiters therefore cannot observe a completed operation while its per-turn resources
        // are still retained.
        if (failure is null)
            completion.TrySetResult(outcome);
        else
            completion.TrySetException(failure);
    }

    private async Task<RecognitionOutcome> CompleteCancelOperationAsync(
        TaskCompletionSource<RecognitionOutcome> completion,
        RecognitionSession session,
        TerminalOperationKey operationKey,
        string sessionId,
        RecognitionOutcomeKind outcomeKind,
        AssistantFailure failure,
        bool alreadyPublished,
        bool calledFromStreamReader)
    {
        RecognitionOutcome outcome = default;
        Exception? fault = null;
        try
        {
            outcome = await CancelCoreAsync(session, sessionId, outcomeKind, failure, alreadyPublished, calledFromStreamReader).ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            fault = ex;
        }
        finally
        {
            RetireSession(session, sessionId);
            RetainCompletedTerminalOperation(operationKey);
        }

        if (fault is null)
            completion.TrySetResult(outcome);
        else
            completion.TrySetException(fault);

        return outcome;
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

            if (sessionId is not null)
            {
                if (!StringComparer.Ordinal.Equals(candidate.ProviderSessionId, sessionId))
                    return;
            }
            else if (turn.Capture?.SessionId is null || !StringComparer.Ordinal.Equals(candidate.ProviderSessionId, turn.Capture.SessionId))
            {
                return;
            }

            sessionToOpen = candidate;
        }

        sessionToOpen.OpenPreview(_previewSink);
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
        if (!session.TryOpenAudioAdmission())
            return;

        StartStreamReaderIfUnclaimed(session);
        DrainSessionAudio(session);
    }

    private void StartStreamReaderIfUnclaimed(RecognitionSession session)
    {
        if (!session.TryClaimStreamReader(out string providerSessionId, out CancellationToken streamToken))
            return;

        Task readerTask = Task.Run(() => RunStreamReaderAsync(session, providerSessionId, streamToken));
        _taskTracker?.Track(readerTask, "recognition.stream-reader", session.TurnId);
    }

    private async Task RunStreamReaderAsync(RecognitionSession session, string sessionId, CancellationToken streamToken)
    {
        CurrentStreamReaderSession.Value = session;
        try
        {
            if (streamToken.IsCancellationRequested || session.IsClosing)
                return;

            Debug.Assert(!Monitor.IsEntered(_lock));
            await foreach (RecognitionTranscriptSnapshot snapshot in _provider.ReadStreamResultsAsync(sessionId, streamToken).ConfigureAwait(false))
            {
                if (streamToken.IsCancellationRequested || session.IsClosing)
                    break;

                session.TryPublishPreview(in snapshot, _previewSink);
            }
        }
        catch (OperationCanceledException) when (streamToken.IsCancellationRequested)
        {
        }
        catch (ObjectDisposedException) when (streamToken.IsCancellationRequested)
        {
        }
        catch (Exception ex)
        {
            if (!streamToken.IsCancellationRequested)
                await OnStreamFaultedAsync(session, sessionId, ex).ConfigureAwait(false);
        }
        finally
        {
            CurrentStreamReaderSession.Value = null;
            session.MarkStreamReaderExited();
        }
    }

    private async Task OnStreamFaultedAsync(RecognitionSession session, string sessionId, Exception exception)
    {
        session.MarkStreamFailed(exception);
        if (!TryClaimTerminalOperation(session, sessionId, out TerminalOperationKey operationKey, out TaskCompletionSource<RecognitionOutcome>? owner))
        {
            // FinishAsync, CancelSessionAsync, or the audio pump already claimed this session's
            // terminal operation. Never await the existing terminal task from inside the stream
            // reader (prevents self-wait deadlock when Finish waits to join this reader).
            _logger.LogDebug(
                exception,
                "ASR stream fault arrived after terminal operation was already claimed: turnId={TurnId}, sessionId={SessionId}.",
                session.TurnId,
                sessionId);
            return;
        }

        _logger.LogError(exception, "ASR stream failed: turnId={TurnId}, sessionId={SessionId}.", session.TurnId, sessionId);
        var failure = new AssistantFailure("VBX-CTRL-013", "operation", "recognition", "stream-failed");
        RecognitionOutcome outcome = await CompleteCancelOperationAsync(
            owner!,
            session,
            operationKey,
            sessionId,
            RecognitionOutcomeKind.Failed,
            failure,
            alreadyPublished: true,
            calledFromStreamReader: true).ConfigureAwait(false);

        try
        {
            Debug.Assert(!Monitor.IsEntered(_lock));
            await _control.PublishRecognitionFailedAsync(outcome, _pumpRunToken).ConfigureAwait(false);
        }
        catch (OperationCanceledException)
        {
        }
        catch (Exception publishEx)
        {
            _logger.LogWarning(publishEx, "发布 ASR 流故障信号失败: turnId={TurnId}, sessionId={SessionId}.", session.TurnId, sessionId);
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

    private RecognitionSession RequireSessionLocked(long turnId, string sessionId)
    {
        if (!_turns.TryGetValue(turnId, out RecognitionTurn? turn) ||
            turn.Session is not { } session ||
            !StringComparer.Ordinal.Equals(session.ProviderSessionId, sessionId))
        {
            throw new InvalidOperationException($"Recognition session '{sessionId}' is not owned by turn '{turnId}'.");
        }

        return session;
    }

    private async Task<RecognitionOutcome> FinishCoreAsync(
        RecognitionSession session,
        string sessionId,
        TimeSpan speechDuration,
        CancellationToken cancellationToken)
    {
        try
        {
            session.BeginTerminalDrain();
            try
            {
                await DrainSessionAudioFullyAsync(session, cancellationToken).ConfigureAwait(false);
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                // DrainSessionAudio records the failed feed and closes PCM admission. Cancel the
                // provider session instead of triggering full inference on incomplete audio.
                session.MarkAudioFeedFailed(ex);
            }

            if (session.AudioFeedFailure is { } feedFailure)
            {
                _logger.LogError(feedFailure, "ASR audio feed failed before finish: turnId={TurnId}, sessionId={SessionId}.", session.TurnId, sessionId);
                session.BeginCancel();
                await CancelProviderSafelyAsync(sessionId).ConfigureAwait(false);
                await StopAndJoinStreamReaderAsync(session, calledFromStreamReader: false).ConfigureAwait(false);
                return new RecognitionOutcome(
                    session.TurnId,
                    session.OperationId,
                    RecognitionOutcomeKind.Failed,
                    null,
                    string.Empty,
                    speechDuration,
                    new AssistantFailure("VBX-CTRL-013", "operation", "recognition", "audio-feed-failed"));
            }

            if (session.StreamFailure is { } streamFailure)
            {
                _logger.LogError(streamFailure, "ASR stream failed before finish: turnId={TurnId}, sessionId={SessionId}.", session.TurnId, sessionId);
                session.BeginCancel();
                await CancelProviderSafelyAsync(sessionId).ConfigureAwait(false);
                await StopAndJoinStreamReaderAsync(session, calledFromStreamReader: false).ConfigureAwait(false);
                return new RecognitionOutcome(
                    session.TurnId,
                    session.OperationId,
                    RecognitionOutcomeKind.Failed,
                    null,
                    string.Empty,
                    speechDuration,
                    new AssistantFailure("VBX-CTRL-013", "operation", "recognition", "stream-failed"));
            }

            Debug.Assert(!Monitor.IsEntered(_lock));
            RecognitionTranscriptSnapshot? snapshot = await _provider.FinishSessionAsync(sessionId, cancellationToken).ConfigureAwait(false);
            await StopAndJoinStreamReaderAsync(session, calledFromStreamReader: false).ConfigureAwait(false);
            string? rawText = snapshot?.Text;
            string text = AsrTextNormalizer.Sanitize(rawText);
            if (!string.IsNullOrEmpty(text))
            {
                Debug.Assert(!Monitor.IsEntered(_lock));
                _audioSnapshots?.Store(session.TurnId, session.TakeAudioSnapshot());
            }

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
            // Whether cancelled before or during provider FinishSessionAsync (including providers
            // such as Confucius4 that retain a cancelled Finish waiter), drop pending PCM, wait
            // for any in-flight synchronous Feed to exit, and invoke mandatory CancelSessionAsync.
            session.BeginCancel();
            await WaitForInFlightFeedExitSafelyAsync(session).ConfigureAwait(false);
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
            session.BeginCancel();
            await WaitForInFlightFeedExitSafelyAsync(session).ConfigureAwait(false);
            await CancelProviderSafelyAsync(sessionId).ConfigureAwait(false);
            await StopAndJoinStreamReaderAsync(session, calledFromStreamReader).ConfigureAwait(false);
            return new RecognitionOutcome(session.TurnId, session.OperationId, outcomeKind, null, string.Empty, TimeSpan.Zero, failure, alreadyPublished);
        }
        finally
        {
            session.MarkTerminal();
        }
    }

    private async Task StopAndJoinStreamReaderAsync(RecognitionSession session, bool calledFromStreamReader)
    {
        Debug.Assert(calledFromStreamReader || !ReferenceEquals(CurrentStreamReaderSession.Value, session));
        if (calledFromStreamReader)
            return;

        session.CancelStreamReader();
        try
        {
            await session.WaitForStreamReaderExitAsync(CleanupTimeout).ConfigureAwait(false);
        }
        catch (TimeoutException)
        {
            _logger.LogWarning("等待 ASR 流阅读器退出超时: turnId={TurnId}", session.TurnId);
        }
    }

    private async Task TeardownProviderSessionAsync(RecognitionSession session, string sessionId)
    {
        try
        {
            var failure = new AssistantFailure("VBX-CTRL-012", "cancellation", "recognition", "session-cancelled");
            Task<RecognitionOutcome> terminal = GetOrStartCancelOperation(session, sessionId, RecognitionOutcomeKind.Cancelled, failure, alreadyPublished: true);
            await terminal.ConfigureAwait(false);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "取消未使用的 ASR 会话失败: {SessionId}", sessionId);
        }
    }

    private async Task CancelProviderSafelyAsync(string sessionId)
    {
        try
        {
            Debug.Assert(!Monitor.IsEntered(_lock));
            using var cleanupCts = new CancellationTokenSource(CleanupTimeout);
            await _provider.CancelSessionAsync(sessionId, cleanupCts.Token).ConfigureAwait(false);
        }
        catch (Exception exception)
        {
            _logger.LogWarning(exception, "取消 ASR 后端会话失败: {SessionId}", sessionId);
        }
    }

    private async Task WaitForInFlightFeedExitSafelyAsync(RecognitionSession session)
    {
        try
        {
            using var waitCts = new CancellationTokenSource(CleanupTimeout);
            while (session.IsFeedActive)
                await session.WaitForFeedIdleAsync(waitCts.Token).ConfigureAwait(false);
        }
        catch (Exception exception)
        {
            _logger.LogWarning(exception, "等待在途 ASR 喂数退出超时: turnId={TurnId}", session.TurnId);
        }
    }

    private void RetireSession(RecognitionSession session, string? sessionId)
    {
        session.ClosePreview();
        lock (_lock)
        {
            if (_turns.TryGetValue(session.TurnId, out RecognitionTurn? turn))
            {
                if (ReferenceEquals(turn.Session, session))
                {
                    _turns.Remove(session.TurnId);
                }
                else
                {
                    turn.FeederPending.Clear();
                    turn.Capture = null;
                    if (turn.IsEmpty)
                        _turns.Remove(session.TurnId);
                }
            }

            if (sessionId is not null &&
                _sessionsByProviderId.TryGetValue(sessionId, out RecognitionSession? byProvider) &&
                ReferenceEquals(byProvider, session))
            {
                _sessionsByProviderId.Remove(sessionId);
            }
        }
    }

    private void RetainCompletedTerminalOperation(TerminalOperationKey operationKey)
    {
        lock (_lock)
        {
            _completedTerminalOperations.Enqueue(operationKey);
            while (_completedTerminalOperations.Count > TerminalOperationRetentionCapacity)
            {
                TerminalOperationKey expired = _completedTerminalOperations.Dequeue();
                _terminalOperations.Remove(expired);
            }
        }
    }

    private void DrainSessionAudio(RecognitionSession session)
    {
        if (!session.TryBeginDrain(out string sessionId))
            return;

        try
        {
            Debug.Assert(!Monitor.IsEntered(_lock));
            while (session.TryDequeue(out float[] audio))
            {
                _provider.FeedAudio(sessionId, audio);
                session.CaptureForwardedAudio(audio);
            }
        }
        catch (Exception ex)
        {
            // A result from a session missing PCM must not be accepted as a complete utterance.
            // Keep the cause until the shared terminal operation releases the provider session.
            session.MarkAudioFeedFailed(ex);
            throw;
        }
        finally
        {
            session.EndDrain();
            if (session.HasPendingAudio)
                SignalAudioPump();
        }
    }

    private async Task DrainSessionAudioFullyAsync(RecognitionSession session, CancellationToken cancellationToken)
    {
        while (true)
        {
            cancellationToken.ThrowIfCancellationRequested();
            DrainSessionAudio(session);
            if (!session.HasPendingAudio && !session.IsFeedActive)
                return;
            await session.WaitForFeedIdleAsync(cancellationToken).ConfigureAwait(false);
        }
    }

    private void SignalAudioPump()
    {
        if (Volatile.Read(ref _audioPumpStarted) == 0 || Interlocked.Exchange(ref _audioWakeupPending, 1) != 0)
        {
            return;
        }

        _audioWakeup.Release();
    }

    private async Task RunAudioPumpAsync(CancellationToken cancellationToken)
    {
        try
        {
            while (true)
            {
                await _audioWakeup.WaitAsync(cancellationToken).ConfigureAwait(false);
                Volatile.Write(ref _audioWakeupPending, 0);
                RecognitionSession[] sessions;
                lock (_lock)
                    sessions = SnapshotActiveSessionsLocked();
                foreach (RecognitionSession session in sessions)
                {
                    try
                    {
                        DrainSessionAudio(session);
                    }
                    catch (Exception ex)
                    {
                        _logger.LogError(ex, "ASR audio pump feed failed for turn {TurnId}.", session.TurnId);
                        // Feed failures belong to this session. Claim the terminal operation once so
                        // the pump and Finish/StreamFault never double-report RecognitionFailed, then
                        // keep the pump alive for later turns.
                        if (session.ProviderSessionId is { } sessionId &&
                            TryClaimTerminalOperation(session, sessionId, out TerminalOperationKey operationKey, out TaskCompletionSource<RecognitionOutcome>? owner))
                        {
                            var failure = new AssistantFailure("VBX-CTRL-013", "operation", "recognition", "audio-feed-failed");
                            RecognitionOutcome outcome = await CompleteCancelOperationAsync(
                                owner!,
                                session,
                                operationKey,
                                sessionId,
                                RecognitionOutcomeKind.Failed,
                                failure,
                                alreadyPublished: true,
                                calledFromStreamReader: false).ConfigureAwait(false);
                            Debug.Assert(!Monitor.IsEntered(_lock));
                            await _control.PublishRecognitionFailedAsync(outcome, cancellationToken).ConfigureAwait(false);
                        }
                    }
                }
            }
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
        }
    }

    private readonly record struct TerminalOperationKey(long TurnId, string SessionId);

}
