using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 播放期 7 步原子打断（P0-5）、Thinking 态 VAD 打断与播放传输启动复位控制流。
/// - 移除 <see cref="HandlePlaybackTransportStarted"/> 中的重复 StartupGuard 启动（修复 BUG-19）；
/// - 统一接入 <see cref="TurnAdmissionPolicy.AllowsUserSwitch"/>（修复 BUG-03）；
/// - 写入事件回合栅栏 <c>TurnFence</c>（修复 BUG-04）；
/// - 输出强类型 <see cref="BargeInAcceptReason"/>（API #8）。
/// </summary>
internal sealed class BargeInTurnFlow(TurnCoordinator coordinator)
{
    public ControlVerdict HandlePlaybackTransportStarted(long turnId)
    {
        if (!coordinator.Runtime.State.IsCurrentTurn(turnId))
            return ControlVerdict.Rejected;

        coordinator.VadIngress.ClearDirectSession();
        coordinator.ClearCandidateAuthorizationState();
        coordinator.NearEnd?.ResetDetectorDecisionState();
        coordinator.CaptureRouter.ResetVad();
        coordinator.NearEnd?.ClearAudioReservoirs(turnId);
        // BUG-19: PlaybackStartupGuard 仅由 PlaybackRuntimeObserver.OnBeforeFirstHardwareWrite 在首次硬件写入前启动一次，绝不在此二次重装。
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    public ControlVerdict HandleNearEndConfirmation(long operationId)
    {
        coordinator.BenchmarkProbe?.ObserveControlTrace("near-end.confirmation.reduce.begin", operationId: operationId);
        if (coordinator.NearEnd is null || !coordinator.NearEnd.TryAcquire(operationId, out NearEndConfirmationLease lease))
        {
            ObserveBenchmarkProgress();
            return ControlVerdict.Rejected;
        }

        TurnState current = coordinator.CurrentState;
        bool identityRequired = coordinator.IdentityRequired || lease.IdentityRequired;
        bool identityPermits = !identityRequired || (lease.IdentityRequired && lease.IdentityAuthorized);
        bool acousticallyConfirmed = lease.Decision.Action == BargeInAction.Interrupt;
        bool authorized = identityPermits && (acousticallyConfirmed || (lease.IdentityRequired && lease.IdentityAuthorized));
        long newTurnId = current.NextTurnOrdinal;
        string? newUserId = identityRequired ? lease.SpeakerResult.MatchedUserId : coordinator.UserSlots.DefaultUserId;
        bool userValid = !identityRequired || (!string.IsNullOrWhiteSpace(newUserId) && coordinator.UserSlots.ContainsUser(newUserId));

        // BUG-03: 播放期打断同样受 AllowContinuousConversationSwitch 约束；被拒绝时发出 SpeakerRejected(BargeIn) 且保持当前播报。
        if (authorized && userValid && identityRequired && !coordinator.AllowsUserSwitch(current, newUserId))
        {
            coordinator.NearEnd.Abort(in lease);
            coordinator.PublishSpeakerRejected(SpeakerRejectionStage.BargeIn, SpeakerVerificationStatus.Mismatch, SpeakerVerificationReason.MajorityMismatch);
            ObserveBenchmarkProgress();
            return ControlVerdict.Rejected;
        }

        TurnUserAuthSource authSource = !identityRequired
            ? TurnUserAuthSource.DefaultSlot
            : lease.SpeakerResult.Reason == SpeakerVerificationReason.SpeakerConditionedDtdFastConfirm
                ? TurnUserAuthSource.BargeInFastDtd
                : TurnUserAuthSource.BargeInVoiceprint;

        if (!authorized
            || !userValid
            || coordinator.Candidates.IsCandidateActive
            || !TurnStateMachine.TryAcceptPlaybackBargeIn(current, lease.OwnerTurnId, newTurnId, out TurnState nextListening, newUserId, authSource))
        {
            coordinator.NearEnd.Abort(in lease);
            ObserveBenchmarkProgress();
            return ControlVerdict.Rejected;
        }

        long ownerTurnId = lease.OwnerTurnId;
        string? previousFocusUserId = current.SessionFocusUserId;
        AssistantUserIdentity newSpeaker = coordinator.UserSlots.ResolveSpeakerInfo(newUserId);
        BargeInDecisionDiagnostics diagnostics = DiagnosticsFromNearEndWindow(lease.Decision);

        coordinator.BenchmarkProbe?.ObserveControlTrace("near-end.confirmation.reduced", newTurnId, operationId);
        coordinator.BenchmarkProbe?.ObserveAcceptedBargeIn(lease.Decision);
        coordinator.Journal.RecordConfirmed(newTurnId, in diagnostics);

        // Step 2 (EO-15): Publish Heard while state is still Speaking.
        PublishBargeInStateChanged(BargeInStage.Heard, reason: null, user: null);

        // Step 3 (EO-24 & BUG-04): StopOwnedPlayback BEFORE retiring ownerTurnId TurnContext, and stamp TurnFence before cancel.
        coordinator.BenchmarkProbe?.ObserveControlTrace("effect.stop-playback", ownerTurnId, operationId);
        _ = coordinator.Playback.StopOwnedPlayback(ownerTurnId);
        coordinator.BenchmarkProbe?.ObserveControlTrace("effect.cancel-response", ownerTurnId, operationId);
        coordinator.RetireTurnAndFence(ownerTurnId, cancelTurnCts: true);

        // Step 4 (EO-12 / EO-13 / API #8): Publish Accepted strictly BEFORE ActiveUserChanged and StateChanged(Speaking -> Listening).
        BargeInAcceptReason reason = identityRequired ? BargeInAcceptReason.SpeakerMatch : BargeInAcceptReason.AudioConfirmed;
        PublishBargeInStateChanged(BargeInStage.Accepted, reason, newSpeaker);

        // Step 5 (EO-13 / EO-23 / EO-24): Commit new TurnState(Listening, newUserId) first, then ActiveUserChanged -> StateChanged.
        coordinator.BeginTurnAndFence(newTurnId, newUserId, isPlaybackBargeIn: true);
        _ = coordinator.CommitStateWithUserChangeAndPublish(nextListening, ActiveUserChangeReason.BargeIn, notifyWakeupActivity: true, out bool committed);
        if (!committed)
        {
            coordinator.RetireTurnAndFence(newTurnId, cancelTurnCts: true);
            coordinator.NearEnd.Abort(in lease);
            coordinator.Candidates.Clear();
            coordinator.SpeakerGate.Reset();
            ObserveBenchmarkProgress();
            return ControlVerdict.Rejected;
        }

        // Step 6 (EO-21): Open RecognitionSession synchronously with pre-roll before NearEnd.TryCommit.
        AudioSegment initialSegment = coordinator.ClampInitialSegment(lease.InitialSegment, lease.InitialTrackGeneration, out long initialTrackGeneration);

        bool initialSegmentDowngraded = lease.InitialSegment.IsNonEmpty && !initialSegment.IsNonEmpty;
        int committedPreRollSamples = lease.IsReady ? checked((int)initialSegment.Length) : -1;

        if (coordinator.StartRecognitionTurn(newTurnId, initialSegment, initialTrackGeneration) is null)
            return RollbackCommittedBargeIn(in lease, newTurnId, previousFocusUserId, abandonRecognition: false);

        // Step 7 (P0-5): Commit NearEndCapture after StateStore and RecognitionSession are active.
        if (!coordinator.NearEnd.TryCommit(in lease, newTurnId, ownerTurnId, initialSegmentDowngraded, committedPreRollSamples))
        {
            coordinator.Logger.LogWarning(
                "Near-end capture commit rejected after barge-in state transition: turnId={TurnId}; rolling back to Idle.",
                newTurnId);
            return RollbackCommittedBargeIn(in lease, newTurnId, previousFocusUserId, abandonRecognition: true);
        }

        coordinator.Candidates.Clear();
        coordinator.SpeakerGate.Reset();
        ObserveBenchmarkProgress();

        if (coordinator.Logger.IsEnabled(LogLevel.Debug))
        {
            coordinator.Logger.LogDebug(
                "播放期 barge-in 单步接受: turnId={TurnId}, interruptedTurnId={InterruptedTurnId}, reason={Reason}, samples={Samples}.",
                newTurnId,
                ownerTurnId,
                reason,
                initialSegment.Length);
        }

        return new ControlVerdict(Accepted: true, StateChanged: true);
    }

    public RecognitionSession? HandleThinkingBargeIn(SpeakingDecision decision, string? activeUserId, TurnUserAuthSource authSource)
    {
        TurnState current = coordinator.CurrentState;
        if (!TurnStateMachine.TryInterruptThinking(current, decision.InterruptedTurnId, decision.TurnId, out TurnState nextListening, activeUserId, authSource))
            return null;

        if (coordinator.Logger.IsEnabled(LogLevel.Debug))
        {
            coordinator.Logger.LogDebug(
                "Thinking barge-in accepted: turnId={TurnId}, interruptedTurnId={InterruptedTurnId}, user={UserId}, samples={Samples}.",
                decision.TurnId,
                decision.InterruptedTurnId,
                activeUserId ?? "default",
                decision.CandidateSamples);
        }

        _ = coordinator.Playback.StopOwnedPlayback(decision.InterruptedTurnId);
        coordinator.RetireTurnAndFence(decision.InterruptedTurnId, cancelTurnCts: true);

        string? previousFocusUserId = current.SessionFocusUserId;
        AudioSegment initialSegment = coordinator.Candidates.TakePendingSegmentAndClear();
        coordinator.BeginTurnAndFence(decision.TurnId, activeUserId);
        _ = coordinator.CommitStateWithUserChangeAndPublish(nextListening, ActiveUserChangeReason.BargeIn, notifyWakeupActivity: true, out bool committed);
        if (!committed)
        {
            coordinator.RetireTurnAndFence(decision.TurnId, cancelTurnCts: true);
            return null;
        }

        RecognitionSession? session = coordinator.StartRecognitionTurn(decision.TurnId, initialSegment);
        if (session is null)
        {
            RollbackTurnToIdle(decision.TurnId, previousFocusUserId);
            return null;
        }

        return session;
    }

    private ControlVerdict RollbackCommittedBargeIn(in NearEndConfirmationLease lease, long newTurnId, string? previousFocusUserId, bool abandonRecognition)
    {
        coordinator.NearEnd!.Abort(in lease);
        if (abandonRecognition)
        {
            coordinator.VadIngress.ClearDirectSession(newTurnId);
            string? abandonedAsr = coordinator.Recognition.AbandonTurn(newTurnId);
            if (abandonedAsr is not null)
                coordinator.Runtime.Tasks.Track(coordinator.Recognition.CancelSessionAsync(abandonedAsr), "recognition.cleanup-abandoned-session", newTurnId);
        }

        coordinator.Candidates.Clear();
        coordinator.SpeakerGate.Reset();
        RollbackTurnToIdle(newTurnId, previousFocusUserId);
        ObserveBenchmarkProgress();
        return ControlVerdict.Rejected;
    }

    private void RollbackTurnToIdle(long turnId, string? previousFocusUserId)
    {
        TurnState latest = coordinator.CurrentState;
        if (TurnStateMachine.TryReturnToIdle(latest, turnId, out TurnState idle, restoreSessionFocus: true, restoredSessionFocusUserId: previousFocusUserId)
            && coordinator.CommitStateOnly(idle))
        {
            coordinator.PublishActiveUserChangedIfNeeded(latest.SessionFocusUserId, idle.SessionFocusUserId, ActiveUserChangeReason.BargeIn);
            coordinator.CompleteTurnAndPublishIdle(
                turnId,
                latest.ConversationState,
                endConversationRequested: false,
                wasActiveTurn: true,
                suppressBackgroundDrain: true);
        }
        else
        {
            coordinator.CompleteTurn(turnId, endConversationRequested: false, wasActiveTurn: false, suppressBackgroundDrain: true);
        }
    }

    private void PublishBargeInStateChanged(BargeInStage stage, BargeInAcceptReason? reason, AssistantUserIdentity? user)
    {
        coordinator.Events.PublishBargeInStateChanged(new BargeInStateChangedEventArgs
        {
            Stage = stage,
            Reason = reason,
            User = user,
        });
    }

    private void ObserveBenchmarkProgress()
    {
        coordinator.BenchmarkProbe?.ObserveControlPlaneProgress(
            coordinator.NearEnd?.GetDiagnosticSnapshot() ?? default,
            coordinator.CurrentState.ConversationState,
            coordinator.IsSpeakingWithoutPendingCandidate);
    }

    private static BargeInDecisionDiagnostics DiagnosticsFromNearEndWindow(BargeInDecision decision)
        => new(
            decision.FrameCount,
            decision.AcceptedFrameCount,
            decision.RejectedFrameCount,
            decision.EchoLikeFrameCount,
            decision.AcceptedDurationMs,
            decision.RequiredDurationMs,
            decision.ScoreDurationMs,
            decision.PeakScoreDurationMs,
            decision.LastFrameRms,
            decision.LastRequiredRms,
            decision.MinRequiredRms,
            decision.MaxRequiredRms,
            decision.Reason);
}
