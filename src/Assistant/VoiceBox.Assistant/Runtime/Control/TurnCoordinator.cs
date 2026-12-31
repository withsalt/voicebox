using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.Response.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Assistant.Runtime.Events;
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 控制面单消费者协调器（实现 <see cref="IControlMessageHandler"/> 与 <see cref="ILifecycleParticipant"/>）。
/// 在独占控制线程上驱动纯 <see cref="TurnStateMachine"/> 跃迁、乐观 CAS 写入 <see cref="StateStore"/>、
/// 写入事件回合栅栏 <c>TurnFence</c>（修复 BUG-04）并路由至 5 个正交回合流（Wakeup / Capture / Recognition / BargeIn / Response）。
/// </summary>
internal sealed class TurnCoordinator : IControlMessageHandler, ILifecycleParticipant
{
    private readonly ListeningTurnState _listeningState = new();
    private readonly WakeupTurnFlow _wakeupFlow;
    private readonly CaptureTurnFlow _captureFlow;
    private readonly RecognitionTurnFlow _recognitionFlow;
    private readonly BargeInTurnFlow _bargeInFlow;
    private readonly ResponseTurnFlow _responseFlow;
    private int _faultEventPublished;

    public TurnCoordinator(
        RuntimeContext runtime,
        ActiveTurnHolder activeTurn,
        AssistantEventDispatcher events,
        UserSlotRegistry userSlots,
        BackgroundDeliveryController backgroundDelivery,
        RecognitionPipeline recognition,
        ResponseCoordinator responses,
        PlaybackCoordinator playback,
        PlaybackStartupGuard startupGuard,
        PlaybackTextEchoGuard echoGuard,
        SpeechCandidateGate candidates,
        VadIngressBridge vadIngress,
        CaptureConversationRouter captureRouter,
        VadSpeakerGate speakerGate,
        BargeInDecisionJournal journal,
        VoiceAssistantOptions options,
        bool identityRequired,
        BargeInSessionCoordinator? nearEnd = null,
        WakeupSessionGate? wakeup = null,
        VoiceAssistantBenchmarkProbe? benchmarkProbe = null,
        ILogger? logger = null)
    {
        Runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        ActiveTurn = activeTurn ?? throw new ArgumentNullException(nameof(activeTurn));
        Events = events ?? throw new ArgumentNullException(nameof(events));
        UserSlots = userSlots ?? throw new ArgumentNullException(nameof(userSlots));
        BackgroundDelivery = backgroundDelivery ?? throw new ArgumentNullException(nameof(backgroundDelivery));
        Recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));
        Responses = responses ?? throw new ArgumentNullException(nameof(responses));
        Playback = playback ?? throw new ArgumentNullException(nameof(playback));
        StartupGuard = startupGuard ?? throw new ArgumentNullException(nameof(startupGuard));
        EchoGuard = echoGuard ?? throw new ArgumentNullException(nameof(echoGuard));
        Candidates = candidates ?? throw new ArgumentNullException(nameof(candidates));
        VadIngress = vadIngress ?? throw new ArgumentNullException(nameof(vadIngress));
        CaptureRouter = captureRouter ?? throw new ArgumentNullException(nameof(captureRouter));
        SpeakerGate = speakerGate ?? throw new ArgumentNullException(nameof(speakerGate));
        Journal = journal ?? throw new ArgumentNullException(nameof(journal));
        Options = options ?? throw new ArgumentNullException(nameof(options));
        IdentityRequired = identityRequired;
        Logger = logger ?? runtime.Loggers.CreateLogger<TurnCoordinator>();
        NearEnd = nearEnd;
        Wakeup = wakeup;
        BenchmarkProbe = benchmarkProbe;

        _responseFlow = new ResponseTurnFlow(this);
        _bargeInFlow = new BargeInTurnFlow(this);
        _recognitionFlow = new RecognitionTurnFlow(this, _listeningState, _responseFlow);
        _captureFlow = new CaptureTurnFlow(this, _listeningState, _bargeInFlow, _recognitionFlow);
        _wakeupFlow = new WakeupTurnFlow(this, _listeningState, _responseFlow);
    }

    public string Name => nameof(TurnCoordinator);

    internal RuntimeContext Runtime { get; }

    internal ActiveTurnHolder ActiveTurn { get; }

    internal AssistantEventDispatcher Events { get; }

    internal UserSlotRegistry UserSlots { get; }

    internal BackgroundDeliveryController BackgroundDelivery { get; }

    internal RecognitionPipeline Recognition { get; }

    internal ResponseCoordinator Responses { get; }

    internal PlaybackCoordinator Playback { get; }

    internal PlaybackStartupGuard StartupGuard { get; }

    internal PlaybackTextEchoGuard EchoGuard { get; }

    internal SpeechCandidateGate Candidates { get; }

    internal VadIngressBridge VadIngress { get; }

    internal CaptureConversationRouter CaptureRouter { get; }

    internal VadSpeakerGate SpeakerGate { get; }

    internal BargeInDecisionJournal Journal { get; }

    internal VoiceAssistantOptions Options { get; }

    internal bool IdentityRequired { get; }

    internal ILogger Logger { get; }

    internal BargeInSessionCoordinator? NearEnd { get; }

    internal WakeupSessionGate? Wakeup { get; }

    internal VoiceAssistantBenchmarkProbe? BenchmarkProbe { get; }

    internal TurnState CurrentState => Runtime.State.Current.ToTurnState();

    internal bool CanOpenInput => !Runtime.IsStopping && Runtime.State.Current.Phase == LifecyclePhase.Running;

    internal bool IsIdleWithoutCandidate => Runtime.State.Current.ConversationState == AssistantState.Idle && !Candidates.IsCandidateActive;

    internal bool IsSpeakingWithoutPendingCandidate => Runtime.State.Current.ConversationState == AssistantState.Speaking && !Candidates.IsCandidateActive;

    public ControlVerdict HandleMessage(ControlMessage message)
        => message.Kind switch
        {
            ControlMessageKind.WakeModeChanged => _wakeupFlow.HandleWakeModeChanged(message.FromWakeMode, message.ToWakeMode),
            ControlMessageKind.WakeupObserved => _wakeupFlow.HandleWakeupObserved((WakeupAudioDecision)message.Payload!, message.OperationId),
            ControlMessageKind.WakeupFollowUpExpired => _wakeupFlow.HandleWakeupFollowUpExpired((WakeupFollowUp)message.Payload!),
            ControlMessageKind.BargeInConfirmed => _bargeInFlow.HandleNearEndConfirmation(message.OperationId),
            ControlMessageKind.PlaybackTransportStarted => _bargeInFlow.HandlePlaybackTransportStarted(message.TurnId),
            ControlMessageKind.SpeechStarted => _captureFlow.HandleSpeechStarted(
                message.Flag,
                message.Value,
                message.Flag2,
                message.OperationId,
                message.Text,
                message.Payload is WakeupFollowUp followUp ? followUp : null),
            ControlMessageKind.SpeechAudioAvailable => _captureFlow.HandleSpeechAudioAvailable(),
            ControlMessageKind.SpeechEnded =>
                _captureFlow.HandleSpeechEnded(TimeSpan.FromTicks(message.DurationTicks), message.Flag, message.Value, message.OperationId),
            ControlMessageKind.CaptureDiscontinuity => _captureFlow.HandleCaptureDiscontinuity(),
            ControlMessageKind.CaptureInterrupted => _captureFlow.HandleCaptureInterrupted(message.Value),
            ControlMessageKind.NearEndSpeechEnded => _captureFlow.HandleNearEndSpeechEnded(message.TurnId, TimeSpan.FromTicks(message.DurationTicks)),
            ControlMessageKind.SpeakerGateResolved => _captureFlow.HandleSpeakerGateResolved((VadSpeakerGateVerdict)message.Payload!),
            ControlMessageKind.RecognitionStarted => _recognitionFlow.HandleRecognitionStarted(message.TurnId, message.Text ?? string.Empty),
            ControlMessageKind.RecognitionCompleted =>
                _recognitionFlow.HandleRecognitionCompleted(message.TurnId, message.Text ?? string.Empty, TimeSpan.FromTicks(message.DurationTicks)),
            ControlMessageKind.RecognitionFailed => _recognitionFlow.HandleRecognitionFailed(message.TurnId),
            ControlMessageKind.BackgroundResponseStarted => _responseFlow.HandleBackgroundResponseStarted(
                message.TurnId,
                message.OperationId,
                message.Text,
                message.Flag),
            ControlMessageKind.ResponseSpeakableStarted => _responseFlow.HandleResponseSpeakableStarted(message.TurnId, message.OperationId),
            ControlMessageKind.ResponseGenerated => _responseFlow.HandleResponseGenerated(message.TurnId, message.OperationId, message.Text ?? string.Empty),
            ControlMessageKind.PlaybackCompleted => _responseFlow.HandlePlaybackCompleted(
                message.TurnId,
                message.OperationId,
                message.Text ?? string.Empty,
                TimeSpan.FromTicks(message.DurationTicks)),
            ControlMessageKind.ResponseTerminated => _responseFlow.HandleResponseTerminated(message.TurnId, message.OperationId),
            ControlMessageKind.TurnCompleted => _responseFlow.HandleTurnCompleted(message.TurnId, message.Flag),
            _ => ControlVerdict.Rejected,
        };

    public void HandleTerminalFault(AssistantFailure failure)
    {
        PublishFaultedOnce(failure);
        Runtime.Control.FailPendingSignals();
        _ = Runtime.Faults.TryRecord(failure);
    }

    public Task StartAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        return Task.CompletedTask;
    }

    public async Task StopAsync()
    {
        VadIngress.ClearDirectSession();
        SpeakerGate.Reset();
        NearEnd?.ResetDetectorDecisionState();
        NearEnd?.Reset();
        ResetSessionTracking();

        long currentActiveId = ActiveTurn.ActiveTurnId;
        if (currentActiveId > 0)
            PublishTurnFenceSafe(currentActiveId);
        if (ActiveTurn.DetachCurrent() is { } activeTurn)
        {
            if (activeTurn.TurnId != currentActiveId)
                PublishTurnFenceSafe(activeTurn.TurnId);
            activeTurn.Retire(cancel: true);
        }

        string? abandonedSession = TakeAbandonedAsrSession();
        if (abandonedSession is not null)
        {
            try { await CleanupAbandonedAsrSessionAsync(abandonedSession).ConfigureAwait(false); }
            catch (Exception ex) { Logger.LogWarning(ex, "Cleaning up abandoned ASR session {SessionId} failed during stop.", abandonedSession); }
        }
    }

    public ValueTask DisposeAsync()
    {
        try { ActiveTurn.Dispose(); } catch { }
        try { VadIngress.ClearDirectSession(); } catch { }
        return ValueTask.CompletedTask;
    }

    internal void ClearCandidateAuthorizationState() => _listeningState.ClearCandidateAuthorization();

    internal void ResetSessionTracking()
    {
        _listeningState.ResetSessionTracking();
        CaptureRouter.ResetState();
    }

    internal string? TakeAbandonedAsrSession() => Recognition.AbandonTurn(CurrentState.TurnId);

    internal Task CleanupAbandonedAsrSessionAsync(string sessionId) => Recognition.CancelSessionAsync(sessionId);

    internal void BeginTurnAndFence(
        long newTurnId,
        string? userId = null,
        Conversation.Abstractions.ConversationTurnTriggerKind triggerKind = Conversation.Abstractions.ConversationTurnTriggerKind.Normal,
        bool isPlaybackBargeIn = false,
        WakeupFollowUp? wakeupFollowUp = null,
        long responseOperationId = 0)
    {
        var nextTurn = new TurnContext(newTurnId, Runtime.StoppingToken, userId, triggerKind, isPlaybackBargeIn, wakeupFollowUp, responseOperationId);
        // BUG-04: 先入队 TurnFence 再替换 ActiveTurn，防止生产者通过旧操作检查后在解绑与围栏之间抢先入队陈旧增量。
        long priorTurnId = ActiveTurn.ActiveTurnId;
        if (priorTurnId > 0)
            PublishTurnFenceSafe(priorTurnId);

        TurnContext? previous = ActiveTurn.Replace(nextTurn);
        if (previous is not null)
        {
            if (previous.TurnId != priorTurnId)
                PublishTurnFenceSafe(previous.TurnId);
            previous.Retire(cancel: true);
        }
    }

    internal void RetireTurnAndFence(long turnId, bool cancelTurnCts)
    {
        // BUG-04: 先写入 FIFO 围栏再解绑 ActiveTurn，确保任何晚于围栏入队的旧回合增量与预览被单读者分发器丢弃。
        if (ActiveTurn.ActiveTurnId == turnId)
            PublishTurnFenceSafe(turnId);

        if (ActiveTurn.TryDetach(turnId, out TurnContext? detached))
            detached!.Retire(cancel: cancelTurnCts);
    }

    internal void PublishTurnFenceSafe(long retiredTurnId)
    {
        if (retiredTurnId <= 0)
            return;

        try { Events.PublishTurnFence(retiredTurnId); }
        catch (ObjectDisposedException) { }
        catch (InvalidOperationException) { }
    }

    internal bool CommitStateAndPublish(TurnState next, bool notifyWakeupActivity = false)
        => CommitStateAndPublish(next, notifyWakeupActivity, out _);

    internal bool CommitStateAndPublish(TurnState next, bool notifyWakeupActivity, out bool committed)
    {
        AssistantSnapshot previous = Runtime.State.Current;
        committed = CommitStateOnly(next, notifyWakeupActivity);
        if (!committed)
            return false;

        if (previous.ConversationState != next.ConversationState)
        {
            Events.PublishStateChanged(previous.ConversationState, next.ConversationState);
            return true;
        }

        return false;
    }

    internal bool CommitStateOnly(TurnState next, bool notifyWakeupActivity = false)
    {
        AssistantSnapshot previous = Runtime.State.Current;
        if (!Runtime.State.TryCommitTurnState(previous.TurnVersion, next, out _, out _))
            return false;

        if (notifyWakeupActivity && Options.Wakeup.EnableContinuousConversation)
            Wakeup?.MarkUserActivity();

        return true;
    }

    internal bool CommitStateWithUserChangeAndPublish(TurnState next, ActiveUserChangeReason reason, bool notifyWakeupActivity = false)
        => CommitStateWithUserChangeAndPublish(next, reason, notifyWakeupActivity, out _);

    internal bool CommitStateWithUserChangeAndPublish(TurnState next, ActiveUserChangeReason reason, bool notifyWakeupActivity, out bool committed)
    {
        AssistantSnapshot previous = Runtime.State.Current;
        committed = CommitStateOnly(next, notifyWakeupActivity);
        if (!committed)
            return false;

        PublishActiveUserChangedIfNeeded(previous.SessionFocusUserId, next.SessionFocusUserId, reason);
        if (previous.ConversationState != next.ConversationState)
        {
            Events.PublishStateChanged(previous.ConversationState, next.ConversationState);
            return true;
        }

        return false;
    }

    internal void CompleteTurn(
        long turnId,
        bool endConversationRequested,
        bool wasActiveTurn,
        bool suppressWakeWordReturn = false,
        bool openInput = true,
        bool suppressBackgroundDrain = false,
        bool cancelTurnCts = true,
        bool retireTurn = true)
    {
        WakeupTimeoutDecision wakeDecision = CompleteTurnState(
            turnId,
            endConversationRequested,
            wasActiveTurn,
            suppressWakeWordReturn,
            openInput,
            suppressBackgroundDrain,
            cancelTurnCts,
            retireTurn);
        PublishTurnCompletionWakeMode(wakeDecision);
    }

    internal void CompleteTurnAndPublishIdle(
        long turnId,
        AssistantState previousState,
        bool endConversationRequested,
        bool wasActiveTurn,
        bool suppressBackgroundDrain = false,
        bool openInput = true,
        bool cancelTurnCts = true)
    {
        WakeupTimeoutDecision wakeDecision = CompleteTurnState(
            turnId,
            endConversationRequested,
            wasActiveTurn,
            openInput: openInput,
            suppressBackgroundDrain: suppressBackgroundDrain,
            cancelTurnCts: cancelTurnCts);
        if (previousState != AssistantState.Idle)
            Events.PublishStateChanged(previousState, AssistantState.Idle);
        PublishTurnCompletionWakeMode(wakeDecision);
    }

    internal WakeupTimeoutDecision CompleteTurnState(
        long turnId,
        bool endConversationRequested,
        bool wasActiveTurn,
        bool suppressWakeWordReturn = false,
        bool openInput = true,
        bool suppressBackgroundDrain = false,
        bool cancelTurnCts = true,
        bool retireTurn = true)
    {
        TurnState current = CurrentState;
        bool isCurrentTurn = current.TurnId == turnId;
        if (wasActiveTurn)
            StartupGuard.Clear();

        if (retireTurn)
            RetireTurnAndFence(turnId, cancelTurnCts);

        WakeupTimeoutDecision wakeDecision = default;
        if (!suppressWakeWordReturn && Wakeup is not null && current.ConversationState == AssistantState.Idle)
        {
            if (endConversationRequested && isCurrentTurn && Options.Wakeup.EnableContinuousConversation)
                wakeDecision = Wakeup.ReturnToWakeWord();
            else if (wasActiveTurn && !Options.Wakeup.EnableContinuousConversation)
                wakeDecision = Wakeup.ReturnToWakeWord();
        }

        if (wasActiveTurn && Logger.IsEnabled(LogLevel.Debug))
            Logger.LogDebug(new EventId(1100, "TurnCompleted"), "Turn {TurnId} completed.", turnId);

        if (wasActiveTurn && openInput && CanOpenInput && IsIdleWithoutCandidate)
            Runtime.InputGate.Open();

        if (!suppressBackgroundDrain
            && openInput
            && !wakeDecision.ModeChanged
            && current.ConversationState == AssistantState.Idle
            && current.SessionFocusUserId is { } focusedUserId)
        {
            BackgroundDelivery.NotifyUserFocused(focusedUserId);
        }

        return wakeDecision;
    }

    internal void PublishTurnCompletionWakeMode(WakeupTimeoutDecision wakeDecision)
    {
        if (wakeDecision.ModeChanged)
            ApplyWakeModeChanged(wakeDecision.OldMode, wakeDecision.NewMode);
    }

    internal void ApplyWakeModeChanged(AssistantWakeMode fromMode, AssistantWakeMode toMode)
    {
        TurnState previous = CurrentState;
        bool clearFocus = IdentityRequired && toMode == AssistantWakeMode.WaitingForWakeWord;
        if (TurnStateMachine.TryWakeModeChanged(previous, fromMode, toMode, out TurnState next, clearSessionFocus: clearFocus) && CommitStateOnly(next))
        {
            Events.PublishWakeModeChanged(fromMode, toMode);
            if (clearFocus && previous.SessionFocusUserId is not null)
                PublishActiveUserChangedIfNeeded(previous.SessionFocusUserId, null, ActiveUserChangeReason.IdleReset);
        }
    }

    internal void PublishActiveUserChangedIfNeeded(string? previousFocusUserId, string? newFocusUserId, ActiveUserChangeReason reason)
    {
        if (string.Equals(previousFocusUserId, newFocusUserId, StringComparison.Ordinal))
            return;

        Events.PublishActiveUserChanged(new ActiveUserChangedEventArgs
        {
            PreviousUser = previousFocusUserId is null ? null : UserSlots.ResolveSpeakerInfo(previousFocusUserId),
            CurrentUser = newFocusUserId is null ? null : UserSlots.ResolveSpeakerInfo(newFocusUserId),
            Reason = reason,
        });
    }

    internal void PublishUserSpoke(string userId, string text, TimeSpan speechDuration)
    {
        Events.PublishUserSpoke(new UserSpokeEventArgs
        {
            Text = text,
            SpeechDuration = speechDuration,
            User = UserSlots.ResolveSpeakerInfo(userId),
        });
    }

    internal void PublishSpeakerRejected(SpeakerRejectionStage stage, SpeakerVerificationStatus status, SpeakerVerificationReason reason)
    {
        Events.PublishSpeakerRejected(new SpeakerRejectedEventArgs
        {
            Stage = stage,
            Reason = SpeakerRejectionMapper.Map(status, reason),
        });
    }

    internal bool AllowsUserSwitch(TurnState state, string? candidateUserId)
        => TurnAdmissionPolicy.AllowsUserSwitch(
            IdentityRequired,
            Options.Users.AllowContinuousConversationSwitch,
            state.WakeMode,
            state.SessionFocusUserId,
            candidateUserId,
            UserSlots.ContainsUser(candidateUserId));

    internal AudioSegment ClampInitialSegment(AudioSegment initialSegment, long expectedTrackGeneration, out long clampedTrackGeneration)
    {
        clampedTrackGeneration = expectedTrackGeneration;
        if (!initialSegment.IsNonEmpty)
            return AudioSegment.Empty;

        AudioTrackBounds bounds = Runtime.AudioBuffer.Processed.GetBounds();
        bool trackCompatible = bounds.HasData
            && bounds.StreamEpoch == initialSegment.StreamEpoch
            && (expectedTrackGeneration == 0 || bounds.TimelineGeneration == expectedTrackGeneration)
            && initialSegment.EndSampleExclusive <= bounds.EndSampleExclusive;
        if (!trackCompatible)
        {
            clampedTrackGeneration = 0;
            return AudioSegment.Empty;
        }

        if (initialSegment.StartSample < bounds.RetainedStartSample)
        {
            initialSegment = initialSegment.ClampStart(bounds.RetainedStartSample);
            if (!initialSegment.IsNonEmpty)
                clampedTrackGeneration = 0;
        }

        return initialSegment;
    }

    internal RecognitionSession? StartRecognitionTurn(long turnId, AudioSegment initialSegment = default, long expectedTrackGeneration = 0)
    {
        initialSegment = ClampInitialSegment(initialSegment, expectedTrackGeneration, out expectedTrackGeneration);

        TurnTokenLease sessionLease = ActiveTurn.AcquireTurnToken(turnId);
        if (sessionLease.Token.IsCancellationRequested)
        {
            sessionLease.Dispose();
            return null;
        }

        long operationId = Runtime.Control.NextOperationId();
        RecognitionSession? session = Recognition.OpenSession(
            turnId,
            operationId,
            sessionLease.Token,
            initialSegment,
            expectedTrackGeneration,
            out bool capacityOverflow,
            sessionLease);
        if (session is null)
        {
            sessionLease.Dispose();
            if (capacityOverflow)
            {
                var overflowFailure = new AssistantFailure("VBX-CTRL-020", "capacity", "recognition-audio-data-plane", "asr-pending-queue-overflow");
                _ = Runtime.Control.TryTerminate(overflowFailure);
            }
            return null;
        }

        TurnTokenLease startLease = ActiveTurn.AcquireTurnToken(turnId);
        Runtime.Tasks.Track(
            Task.Run(async () =>
            {
                using (startLease)
                    await Recognition.StartProviderSessionAsync(session, startLease.Token).ConfigureAwait(false);
            }),
            "recognition.start",
            turnId);
        return session;
    }

    private void PublishFaultedOnce(AssistantFailure failure)
    {
        if (Events.IsFaulted)
            return;
        if (Interlocked.Exchange(ref _faultEventPublished, 1) != 0)
            return;

        Exception exception = failure.Cause
            ?? (failure.Code == "VBX-CTRL-006" ? NearEnd?.FatalDetectorFault : null)
            ?? new InvalidOperationException($"{failure.Code}:{failure.Component}:{failure.MessageKey}");
        try
        {
            Events.PublishFaulted(new AssistantFaultedEventArgs
            {
                Component = failure.Component,
                Exception = exception,
            });
        }
        catch (ObjectDisposedException)
        {
        }
        catch (InvalidOperationException)
        {
        }
    }
}
