using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Runtime.Control.Engine;

/// <summary>
/// Single-consumer control-plane engine. Dispatches unified <see cref="ControlMessage"/> values
/// through pure <see cref="TurnStateMachine"/> transitions, atomic <see cref="TurnStateStore"/>
/// publication, dual-slot <see cref="TurnSlots"/> ownership, and FIFO event emission.
/// </summary>
internal sealed class TurnEngine : IControlMailboxHandler
{
    private readonly TurnEngineDependencies _deps;
    private readonly BargeInTurnFlow _bargeIn;
    private readonly ListeningTurnFlow _listening;
    private readonly ResponseTurnFlow _response;
    private int _faultEventPublished;

    public TurnEngine(TurnEngineDependencies deps)
    {
        _deps = deps ?? throw new ArgumentNullException(nameof(deps));
        _response = new ResponseTurnFlow(deps, this);
        _bargeIn = new BargeInTurnFlow(deps, this);
        _listening = new ListeningTurnFlow(deps, this, _bargeIn, _response);
    }

    internal TurnState CurrentState => _deps.StateStore.Snapshot;

    internal bool IsIdleWithoutCandidate => CurrentState.ConversationState == AssistantState.Idle && !_deps.Candidates.IsCandidateActive;

    internal bool IsSpeakingWithoutPendingCandidate => CurrentState.ConversationState == AssistantState.Speaking && !_deps.Candidates.IsCandidateActive;

    public ControlVerdict HandleMessage(ControlMessage message)
        => message.Kind switch
        {
            ControlMessageKind.WakeModeChanged => HandleWakeModeChanged(message.FromWakeMode, message.ToWakeMode),
            ControlMessageKind.WakeupObserved => HandleWakeupObserved((WakeupAudioDecision)message.Payload!, message.OperationId),
            ControlMessageKind.BargeInConfirmed => _bargeIn.HandleNearEndConfirmation(message.OperationId),
            ControlMessageKind.PlaybackTransportStarted => _bargeIn.HandlePlaybackTransportStarted(message.TurnId),
            ControlMessageKind.SpeechStarted => _listening.HandleSpeechStarted(message.Flag, message.Value, message.Flag2, message.OperationId),
            ControlMessageKind.SpeechAudioAvailable => _listening.HandleSpeechAudioAvailable(),
            ControlMessageKind.SpeechEnded =>
                _listening.HandleSpeechEnded(TimeSpan.FromTicks(message.DurationTicks), message.Flag, message.Value, message.OperationId),
            ControlMessageKind.CaptureDiscontinuity => _listening.HandleCaptureDiscontinuity(),
            ControlMessageKind.NearEndSpeechEnded => _listening.HandleNearEndSpeechEnded(message.TurnId, TimeSpan.FromTicks(message.DurationTicks)),
            ControlMessageKind.SpeakerGateResolved => _listening.HandleSpeakerGateResolved((VadSpeakerGateVerdict)message.Payload!),
            ControlMessageKind.RecognitionStarted => _listening.HandleRecognitionStarted(message.TurnId, message.Text ?? string.Empty),
            ControlMessageKind.RecognitionCompleted =>
                _listening.HandleRecognitionCompleted(message.TurnId, message.Text ?? string.Empty, TimeSpan.FromTicks(message.DurationTicks)),
            ControlMessageKind.RecognitionFailed => _listening.HandleRecognitionFailed(message.TurnId),
            ControlMessageKind.BackgroundResponseStarted => _response.HandleBackgroundResponseStarted(message.TurnId),
            ControlMessageKind.ResponseSpeakableStarted => _response.HandleResponseSpeakableStarted(message.TurnId),
            ControlMessageKind.ResponseGenerated => _response.HandleResponseGenerated(message.TurnId, message.Text ?? string.Empty),
            ControlMessageKind.PlaybackCompleted =>
                _response.HandlePlaybackCompleted(message.TurnId, message.Text ?? string.Empty, TimeSpan.FromTicks(message.DurationTicks)),
            ControlMessageKind.ResponseTerminated => _response.HandleResponseTerminated(message.TurnId, message.Flag),
            ControlMessageKind.TurnCompleted => _response.HandleTurnCompleted(message.TurnId, message.Flag),
            _ => ControlVerdict.Rejected,
        };

    public void HandleTerminalFault(AssistantFailure failure)
    {
        PublishFaultedOnce(failure);
        _deps.Lifecycle.ConvergeFault(failure, failure.Cause);
    }

    internal void ClearCandidateAuthorizationState() => _listening.ClearCandidateAuthorizationState();

    internal void ResetSessionTracking()
    {
        _listening.ResetSessionTracking();
        _deps.CapturePipeline.ResetState();
    }

    internal string? TakeAbandonedAsrSession() => _deps.Recognition.AbandonTurn(CurrentState.TurnId);

    internal Task CleanupAbandonedAsrSessionAsync(string sessionId) => _deps.Recognition.CancelSessionAsync(sessionId);

    internal bool CommitStateAndPublish(TurnState next, bool notifyWakeupActivity = false)
    {
        TurnState previous = CurrentState;
        if (notifyWakeupActivity && _deps.Options.ContinuousConversationEnabled)
            _deps.Wakeup?.MarkUserActivity();

        _deps.Lifecycle.RecordCommittedState(next.ConversationState);
        _deps.StateStore.Publish(next);

        if (previous.ConversationState != next.ConversationState)
        {
            _deps.Events.PublishStateChanged(previous.ConversationState, next.ConversationState);
            return true;
        }
        return false;
    }

    internal void CommitStateOnly(TurnState next, bool notifyWakeupActivity = false)
    {
        if (notifyWakeupActivity && _deps.Options.ContinuousConversationEnabled)
            _deps.Wakeup?.MarkUserActivity();

        _deps.Lifecycle.RecordCommittedState(next.ConversationState);
        _deps.StateStore.Publish(next);
    }

    internal void CompleteTurn(long turnId, bool endConversationRequested, bool wasActiveTurn, bool suppressWakeWordReturn = false, bool openInput = true)
    {
        WakeupTimeoutDecision wakeDecision = CompleteTurnState(turnId, endConversationRequested, wasActiveTurn, suppressWakeWordReturn, openInput);
        PublishTurnCompletionWakeMode(wakeDecision);
    }

    internal void CompleteTurnAndPublishIdle(long turnId, AssistantState previousState, bool endConversationRequested, bool wasActiveTurn)
    {
        WakeupTimeoutDecision wakeDecision = CompleteTurnState(turnId, endConversationRequested, wasActiveTurn);
        if (previousState != AssistantState.Idle)
            _deps.Events.PublishStateChanged(previousState, AssistantState.Idle);
        PublishTurnCompletionWakeMode(wakeDecision);
    }

    internal WakeupTimeoutDecision CompleteTurnState(
        long turnId,
        bool endConversationRequested,
        bool wasActiveTurn,
        bool suppressWakeWordReturn = false,
        bool openInput = true)
    {
        bool isCurrentTurn = CurrentState.TurnId == turnId;
        if (wasActiveTurn)
            _deps.StartupGuard.Clear();

        _deps.Slots.RetireTurn(turnId);

        WakeupTimeoutDecision wakeDecision = default;
        if (!suppressWakeWordReturn && _deps.Wakeup is not null && CurrentState.ConversationState == AssistantState.Idle)
        {
            if (endConversationRequested && isCurrentTurn && _deps.Options.ContinuousConversationEnabled)
                wakeDecision = _deps.Wakeup.ReturnToWakeWord();
            else if (wasActiveTurn && !_deps.Options.ContinuousConversationEnabled)
                wakeDecision = _deps.Wakeup.ReturnToWakeWord();
        }

        if (wasActiveTurn && _deps.Logger.IsEnabled(LogLevel.Debug))
            _deps.Logger.LogDebug(new EventId(1100, "TurnCompleted"), "Turn {TurnId} completed.", turnId);

        if (wasActiveTurn && openInput && _deps.Lifecycle.CanOpenInput && IsIdleWithoutCandidate)
            _deps.Gate.Open();

        return wakeDecision;
    }

    internal void PublishTurnCompletionWakeMode(WakeupTimeoutDecision wakeDecision)
    {
        if (wakeDecision.ModeChanged)
            ApplyWakeModeChanged(wakeDecision.OldMode, wakeDecision.NewMode);
    }

    internal void ApplyWakeModeChanged(AssistantWakeMode fromMode, AssistantWakeMode toMode)
    {
        if (TurnStateMachine.TryWakeModeChanged(CurrentState, toMode, out TurnState next))
        {
            CommitStateOnly(next);
            _deps.Events.PublishWakeModeChanged(fromMode, toMode);
        }
    }

    internal RecognitionSession? StartRecognitionTurn(long turnId, AudioSegment initialSegment = default, long expectedTrackGeneration = 0)
    {
        if (initialSegment.IsNonEmpty)
        {
            AudioTrackBounds bounds = _deps.AudioBuffer.Processed.GetBounds();
            bool trackCompatible = bounds.HasData &&
                bounds.StreamEpoch == initialSegment.StreamEpoch &&
                (expectedTrackGeneration == 0 || bounds.TimelineGeneration == expectedTrackGeneration) &&
                initialSegment.EndSampleExclusive <= bounds.EndSampleExclusive;
            if (!trackCompatible)
            {
                initialSegment = AudioSegment.Empty;
                expectedTrackGeneration = 0;
            }
            else if (initialSegment.StartSample < bounds.RetainedStartSample)
            {
                initialSegment = initialSegment.ClampStart(bounds.RetainedStartSample);
                if (!initialSegment.IsNonEmpty)
                    expectedTrackGeneration = 0;
            }
        }

        long operationId = _deps.Mailbox.NextOperationId();
        CancellationToken runToken = _deps.Lifecycle.Token;
        RecognitionSession? session = _deps.Recognition.OpenSession(
            turnId,
            operationId,
            runToken,
            initialSegment,
            expectedTrackGeneration,
            out bool capacityOverflow);
        if (session is null)
        {
            if (capacityOverflow)
            {
                _deps.Mailbox.TryTerminate(new AssistantFailure("VBX-CTRL-020", "capacity", "recognition-audio-data-plane", "asr-pending-queue-overflow"));
            }
            return null;
        }

        _deps.Tasks.Schedule("recognition.start", turnId, () => _deps.Recognition.StartProviderSessionAsync(session, runToken));
        return session;
    }

    private ControlVerdict HandleWakeModeChanged(AssistantWakeMode fromMode, AssistantWakeMode toMode)
    {
        TurnState current = CurrentState;
        if (!TurnStateMachine.TryWakeModeChanged(current, fromMode, toMode, out TurnState next))
            return ControlVerdict.Rejected;

        CommitStateOnly(next);
        _deps.Events.PublishWakeModeChanged(fromMode, toMode);
        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    private ControlVerdict HandleWakeupObserved(WakeupAudioDecision decision, long wakeupSequence)
    {
        TurnState current = CurrentState;
        bool modeChanged = decision.OldMode != decision.NewMode;
        if (modeChanged && TurnStateMachine.TryWakeModeChanged(current, decision.NewMode, out TurnState nextMode))
        {
            CommitStateOnly(nextMode);
            _deps.Events.PublishWakeModeChanged(decision.OldMode, decision.NewMode);
        }

        if (decision.Wakeup is { } wakeup)
        {
            _deps.Events.PublishWakeupDetected(new AssistantWakeupDetectedEventArgs
            {
                Wakeup = new WakeupEventArgs(wakeup.Keyword, wakeup.Score, wakeup.Threshold, wakeup.DurationMs, wakeup.StartTimeMs),
            });
        }

        if (decision.TriggerKind == WakeupTriggerKind.InSessionWakeup && decision.Wakeup is not null)
            _bargeIn.HandleInSessionWakeupInterrupt(decision, wakeupSequence);
        else if (wakeupSequence > 0)
            _deps.CapturePipeline.CancelPendingInSessionWakeup(wakeupSequence);

        return new ControlVerdict(Accepted: true, StateChanged: false);
    }

    private void PublishFaultedOnce(AssistantFailure failure)
    {
        if (_deps.Events.IsFaulted)
            return;
        if (Interlocked.Exchange(ref _faultEventPublished, 1) != 0)
            return;

        Exception exception = failure.Cause
            ?? (failure.Code == "VBX-CTRL-006" ? _deps.BargeInDataPlane.FatalFault : null)
            ?? new InvalidOperationException($"{failure.Code}:{failure.Component}:{failure.MessageKey}");
        try
        {
            _deps.Events.PublishFaulted(new AssistantFaultedEventArgs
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
