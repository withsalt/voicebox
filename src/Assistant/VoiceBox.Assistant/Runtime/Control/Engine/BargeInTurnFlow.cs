using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.Control.Engine;

/// <summary>
/// Owns playback barge-in (7-step atomic P0-5 flow), Thinking-state VAD interruption,
/// in-session wakeup interruption, and playback-transport startup guard resets.
/// </summary>
internal sealed class BargeInTurnFlow(TurnEngineDependencies deps, TurnEngine engine)
{
    private const string SpeakerMatchReason = "speaker-match";
    private const string AudioConfirmedReason = "audio-confirmed";

    public ControlVerdict HandlePlaybackTransportStarted(long turnId)
    {
        if (!deps.StateStore.IsCurrentTurn(turnId))
            return ControlVerdict.Rejected;

        deps.SpeechIngress.ClearDirectSession();
        engine.ClearCandidateAuthorizationState();
        deps.BargeInDataPlane.ResetDecisionState();
        deps.CapturePipeline.ResetVad();
        deps.NearEnd?.ClearAudioReservoirs(turnId);
        int startupGuardMs = checked((int)Math.Round(deps.Options.BargeIn.StartupGuard.TotalMilliseconds));
        if (startupGuardMs > 0 && deps.Playback.IsPlaybackActive && !deps.StartupGuard.IsActive)
            deps.StartupGuard.Start(startupGuardMs);
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    /// <summary>
    /// Exact 7-step atomic playback barge-in flow (P0-5 / EO-12 / EO-13 / EO-15 / EO-20 / EO-21):
    /// 1) Acquire & validate against Speaking + ownerTurnId + identity;
    /// 2) Publish Heard while state is still Speaking (EO-15);
    /// 3) StopOwnedPlayback then CancelResponse (unique physical stop);
    /// 4) Publish Accepted (EO-12 / EO-13);
    /// 5) Publish TurnState(Listening, IsPlaybackBargeIn=true) + StateChanged(Speaking -> Listening);
    /// 6) Open RecognitionSession synchronously with pre-roll in its single channel (preview opens on RecognitionStarted -> EO-21);
    /// 7) Commit NearEndCapture & clear candidates (Bug #8).
    /// </summary>
    public ControlVerdict HandleNearEndConfirmation(long operationId)
    {
        deps.BenchmarkProbe?.ObserveControlTrace("near-end.confirmation.reduce.begin", operationId: operationId);
        if (deps.NearEnd is null || !deps.NearEnd.TryAcquire(operationId, out NearEndConfirmationLease lease))
        {
            ObserveBenchmarkProgress();
            return ControlVerdict.Rejected;
        }

        TurnState current = engine.CurrentState;
        bool identityPermits = !lease.IdentityRequired || lease.IdentityAuthorized;
        bool acousticallyConfirmed = lease.Decision.Action == BargeInAction.Interrupt;
        bool authorized = identityPermits && (acousticallyConfirmed || (lease.IdentityRequired && lease.IdentityAuthorized));
        long newTurnId = current.NextTurnOrdinal;
        string? newUserId = lease.IdentityRequired ? lease.SpeakerResult.MatchedUserId : deps.UserSlots.DefaultUserId;
        bool userValid = !lease.IdentityRequired || deps.UserSlots.ContainsUser(newUserId);
        TurnUserAuthSource authSource = !lease.IdentityRequired
            ? TurnUserAuthSource.DefaultSlot
            : lease.SpeakerResult.Reason == SpeakerVerificationReason.SpeakerConditionedDtdFastConfirm
                ? TurnUserAuthSource.BargeInFastDtd
                : TurnUserAuthSource.BargeInVoiceprint;

        if (!authorized ||
            !userValid ||
            deps.Candidates.IsCandidateActive ||
            !TurnStateMachine.TryAcceptPlaybackBargeIn(current, lease.OwnerTurnId, newTurnId, out TurnState nextListening, newUserId, authSource))
        {
            deps.NearEnd.Abort(in lease);
            ObserveBenchmarkProgress();
            return ControlVerdict.Rejected;
        }

        long ownerTurnId = lease.OwnerTurnId;
        AssistantUserIdentity newSpeaker = deps.UserSlots.ResolveSpeakerInfo(newUserId);
        BargeInDecisionDiagnostics diagnostics = DiagnosticsFromNearEndWindow(lease.Decision);

        deps.BenchmarkProbe?.ObserveControlTrace("near-end.confirmation.reduced", newTurnId, operationId);
        deps.BenchmarkProbe?.ObserveAcceptedBargeIn(lease.Decision);
        deps.Journal.RecordConfirmed(newTurnId, in diagnostics);

        // Step 2 (EO-15): Publish Heard while TurnState is still Speaking (no StateChanged yet).
        PublishBargeInStateChanged(BargeInStage.Heard, reason: null, user: null);

        // Step 3 (EO-24): Unique physical stop — StopOwnedPlayback BEFORE CancelResponse.
        deps.BenchmarkProbe?.ObserveControlTrace("effect.stop-playback", ownerTurnId, operationId);
        deps.Playback.StopOwnedPlayback(ownerTurnId);
        deps.BenchmarkProbe?.ObserveControlTrace("effect.cancel-response", ownerTurnId, operationId);
        deps.Responses.Cancel(ownerTurnId);

        // Step 4 (EO-12 / EO-13 / EO-24): Publish Accepted strictly BEFORE ActiveUserChanged and StateChanged(Speaking -> Listening).
        string reason = lease.IdentityRequired ? SpeakerMatchReason : AudioConfirmedReason;
        PublishBargeInStateChanged(BargeInStage.Accepted, reason, newSpeaker);

        // Step 5 (EO-13 / EO-23 / EO-24): Commit new TurnState(Listening, newUserId) FIRST so ActiveUserChanged
        // subscribers always observe the updated ActiveUser snapshot, then publish ActiveUserChanged -> StateChanged.
        deps.Slots.BeginTurn(newTurnId);
        _ = engine.CommitStateWithUserChangeAndPublish(nextListening, ActiveUserChangeReason.BargeIn, notifyWakeupActivity: true);
        // Close any cancel-before-register race if the interrupted response attached right before BeginTurn.
        deps.Responses.Cancel(ownerTurnId);

        // Step 6 (EO-21): Synchronously create RecognitionSession with pre-roll segment BEFORE
        // NearEnd.TryCommit so direct-feed segments always land strictly after pre-roll in exact FIFO order.
        // If epoch/generation shifted before Step 6, gracefully downgrade to empty so Step 7 rebases cleanly.
        AudioSegment initialSegment = lease.InitialSegment;
        long initialTrackGeneration = lease.InitialTrackGeneration;
        if (initialSegment.IsNonEmpty)
        {
            AudioTrackBounds bounds = deps.AudioBuffer.Processed.GetBounds();
            bool trackCompatible = bounds.HasData &&
                bounds.StreamEpoch == initialSegment.StreamEpoch &&
                (initialTrackGeneration == 0 || bounds.TimelineGeneration == initialTrackGeneration) &&
                initialSegment.EndSampleExclusive <= bounds.EndSampleExclusive;
            if (!trackCompatible)
            {
                initialSegment = AudioSegment.Empty;
                initialTrackGeneration = 0;
            }
            else if (initialSegment.StartSample < bounds.RetainedStartSample)
            {
                initialSegment = initialSegment.ClampStart(bounds.RetainedStartSample);
                if (!initialSegment.IsNonEmpty)
                    initialTrackGeneration = 0;
            }
        }

        bool initialSegmentDowngraded = lease.InitialSegment.IsNonEmpty && !initialSegment.IsNonEmpty;
        int committedPreRollSamples = lease.IsReady ? checked((int)initialSegment.Length) : -1;

        if (engine.StartRecognitionTurn(newTurnId, initialSegment, initialTrackGeneration) is null)
        {
            deps.NearEnd.Abort(in lease);
            deps.Candidates.Clear();
            deps.SpeakerGate.Reset();
            ObserveBenchmarkProgress();
            return new ControlVerdict(Accepted: true, StateChanged: true);
        }

        // Step 7 (P0-5 & Bug #8): Commit NearEndCapture AFTER TurnStateStore and RecognitionSession are active, clear candidates.
        if (!deps.NearEnd.TryCommit(in lease, newTurnId, ownerTurnId, initialSegmentDowngraded, committedPreRollSamples))
        {
            deps.NearEnd.Abort(in lease);
            deps.Logger.LogWarning("Near-end capture commit rejected after barge-in state transition: turnId={TurnId}.", newTurnId);
        }
        deps.Candidates.Clear();
        deps.SpeakerGate.Reset();
        ObserveBenchmarkProgress();

        if (deps.Logger.IsEnabled(LogLevel.Debug))
        {
            deps.Logger.LogDebug(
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
        TurnState current = engine.CurrentState;
        if (!TurnStateMachine.TryInterruptThinking(current, decision.InterruptedTurnId, decision.TurnId, out TurnState nextListening, activeUserId, authSource))
            return null;

        if (deps.Logger.IsEnabled(LogLevel.Debug))
        {
            deps.Logger.LogDebug(
                "Thinking barge-in accepted: turnId={TurnId}, interruptedTurnId={InterruptedTurnId}, user={UserId}, samples={Samples}.",
                decision.TurnId,
                decision.InterruptedTurnId,
                activeUserId ?? "default",
                decision.CandidateSamples);
        }
        deps.Playback.StopOwnedPlayback(decision.InterruptedTurnId);
        deps.Responses.Cancel(decision.InterruptedTurnId);

        AudioSegment initialSegment = deps.Candidates.TakePendingSegmentAndClear();
        deps.Slots.BeginTurn(decision.TurnId);
        _ = engine.CommitStateWithUserChangeAndPublish(nextListening, ActiveUserChangeReason.BargeIn, notifyWakeupActivity: true);
        deps.Responses.Cancel(decision.InterruptedTurnId);
        return engine.StartRecognitionTurn(decision.TurnId, initialSegment);
    }

    public void HandleInSessionWakeupInterrupt(WakeupAudioDecision decision, long wakeupSequence)
    {
        TurnState current = engine.CurrentState;
        string? wakeupUserId = deps.IdentityRequired ? decision.MatchedUserId : deps.UserSlots.DefaultUserId;
        if (current.ConversationState == AssistantState.Idle)
        {
            long idleReplayToken = deps.SpeechIngress.ResetAfterWakeupInterrupt(muteUntilWakeupReplay: true);
            deps.Candidates.Clear();
            deps.SpeakerGate.Reset();
            engine.ClearCandidateAuthorizationState();
            deps.BargeInDataPlane.ResetDecisionState();
            deps.NearEnd?.Reset();
            deps.Wakeup?.MarkUserActivity();
            if (deps.Lifecycle.CanOpenInput)
                deps.Gate.Open();
            CompleteInSessionWakeup(wakeupSequence, decision, idleReplayToken, wakeupUserId);
            return;
        }

        long nextTurnId = current.NextTurnOrdinal;
        if (!TurnStateMachine.TryWakeupInterrupt(current, current.TurnId, nextTurnId, out TurnState idle, out bool hadActivePlayback))
        {
            deps.CapturePipeline.CancelPendingInSessionWakeup(wakeupSequence);
            return;
        }

        long interruptedTurnId = current.TurnId;
        if (deps.Logger.IsEnabled(LogLevel.Debug))
        {
            deps.Logger.LogDebug(
                "会话内唤醒词命中, 打断当前回合: keyword={Keyword}, oldState={OldState}, interruptedTurnId={InterruptedTurnId}, user={UserId}.",
                decision.Wakeup?.Keyword,
                current.ConversationState,
                interruptedTurnId,
                wakeupUserId ?? "default");
        }

        // Reset ingress admission epoch and mute stale VAD work BEFORE playback/cancel effects become visible.
        long replayToken = deps.SpeechIngress.ResetAfterWakeupInterrupt(muteUntilWakeupReplay: true);

        if (hadActivePlayback)
            deps.Playback.StopOwnedPlayback(interruptedTurnId);
        deps.Responses.Cancel(interruptedTurnId);

        string? abandonedAsr = deps.Recognition.AbandonTurn(interruptedTurnId);
        deps.Candidates.Clear();
        deps.SpeakerGate.Reset();
        engine.ClearCandidateAuthorizationState();
        deps.BargeInDataPlane.ResetDecisionState();
        deps.NearEnd?.Reset();
        deps.Wakeup?.MarkUserActivity();

        _ = engine.CommitStateAndPublish(idle);
        deps.Responses.Cancel(interruptedTurnId);
        // Do NOT return to wake word or open input early: the user just issued an in-session wake word and replay follows immediately.
        engine.CompleteTurn(interruptedTurnId, endConversationRequested: false, wasActiveTurn: true, suppressWakeWordReturn: true, openInput: false);

        if (abandonedAsr is not null)
            _ = deps.Tasks.Track(deps.Recognition.CancelSessionAsync(abandonedAsr), "recognition.cleanup-abandoned-session", interruptedTurnId);

        if (deps.Lifecycle.CanOpenInput)
            deps.Gate.Open();

        CompleteInSessionWakeup(wakeupSequence, decision, replayToken, wakeupUserId);
    }

    private void CompleteInSessionWakeup(long wakeupSequence, WakeupAudioDecision decision, long replayToken, string? wakeupUserId)
    {
        TimeSpan wakeupDuration = TimeSpan.FromMilliseconds(Math.Max(0, decision.Wakeup?.DurationMs ?? 0));
        deps.CapturePipeline.CompleteInSessionWakeup(
            wakeupSequence,
            decision.ReplaySegment,
            decision.WakeAnchor,
            replayToken,
            wakeupUserId,
            decision.Wakeup?.Keyword,
            wakeupDuration,
            decision.WakeEndSample,
            decision.WakeupGeneration);
    }

    private void PublishBargeInStateChanged(BargeInStage stage, string? reason, AssistantUserIdentity? user)
    {
        deps.Events.PublishBargeInStateChanged(new BargeInStateChangedEventArgs
        {
            Stage = stage,
            Reason = reason,
            User = user,
        });
    }

    private void ObserveBenchmarkProgress()
    {
        deps.BenchmarkProbe?.ObserveControlPlaneProgress(
            deps.NearEnd?.GetDiagnosticSnapshot() ?? default,
            engine.CurrentState.ConversationState,
            engine.IsSpeakingWithoutPendingCandidate);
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
