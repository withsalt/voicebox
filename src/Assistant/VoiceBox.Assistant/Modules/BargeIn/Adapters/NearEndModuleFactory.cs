using VoiceBox.Assistant.Modules.BargeIn.Buffering;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.State;

namespace VoiceBox.Assistant.Modules.BargeIn.Adapters;

/// <summary>
/// Builds and validates one near-end module. Mode-specific trigger strategies and state slots are
/// selected statically at build time so acoustic-only and identity-confirmed compositions never
/// carry each other's unused state, locks or background wait paths.
/// </summary>
internal static class NearEndModuleFactory
{
    public static NearEndModule Create(NearEndModuleDependencies dependencies)
    {
        ArgumentNullException.ThrowIfNull(dependencies);
        ArgumentNullException.ThrowIfNull(dependencies.Options);
        ArgumentNullException.ThrowIfNull(dependencies.Conversation);
        ArgumentNullException.ThrowIfNull(dependencies.Decisions);
        ArgumentNullException.ThrowIfNull(dependencies.AudioFormat);
        ArgumentNullException.ThrowIfNull(dependencies.Logger);
        ArgumentNullException.ThrowIfNull(dependencies.Runtime);
        ArgumentNullException.ThrowIfNull(dependencies.Playback);
        ArgumentNullException.ThrowIfNull(dependencies.Control);
        ArgumentNullException.ThrowIfNull(dependencies.RecognitionAudio);

        bool identityRequired = dependencies.SpeakerEvidence is not null;
        BargeInRuntimeOptions options = BargeInRuntimeOptions.From(dependencies.Options, dependencies.AudioFormat, identityRequired);
        TimeProvider timeProvider = dependencies.TimeProvider ?? TimeProvider.System;

        var timeline = new NearEndTimelineBuffer(options.ReservoirSamples);
        var endpointTracker = new NearEndEndpointTracker(timeline);
        var candidate = new NearEndCandidateStateMachine();
        var captureState = new NearEndCaptureStateMachine();
        var journal = new NearEndConfirmationJournal();
        var pendingTimer = new NearEndPendingTimerSlot();
        PlaybackDuckingPolicy? ducking = identityRequired ? null : new PlaybackDuckingPolicy();
        NearEndSpeakerWaitSlot? speakerWait = identityRequired ? new NearEndSpeakerWaitSlot() : null;

        var effects = new NearEndEffectExecutor(dependencies.Playback, dependencies.Control, dependencies.RecognitionAudio, dependencies.SpeakerEvidence);
        var state = new NearEndState(
            options,
            dependencies.AudioFormat,
            timeline,
            endpointTracker,
            candidate,
            captureState,
            journal,
            pendingTimer,
            ducking,
            speakerWait);
        var capture = new NearEndCapturePipeline(state, effects, timeProvider, dependencies.Logger);
        var endpoint = new NearEndEndpointCoordinator(state, capture);
        var confirmation = new NearEndConfirmationCoordinator(state, capture, dependencies.Conversation, effects, dependencies.Logger);
        INearEndTriggerStrategy trigger = identityRequired
            ? new SpeakerNearEndTrigger(state, confirmation, dependencies.Conversation, effects, timeProvider, dependencies.Logger, dependencies.TaskTracker)
            : new AcousticNearEndTrigger(state, confirmation, dependencies.Conversation, effects);

        var dataPlane = new NearEndDataPlane(
            state,
            trigger,
            confirmation,
            capture,
            endpoint,
            dependencies.Conversation,
            dependencies.Decisions,
            dependencies.Runtime,
            effects);

        return new NearEndModule
        {
            DataPlane = dataPlane,
            Timeline = timeline,
            Endpoint = endpointTracker,
            Candidate = candidate,
            Capture = captureState,
            Journal = journal,
        };
    }
}
