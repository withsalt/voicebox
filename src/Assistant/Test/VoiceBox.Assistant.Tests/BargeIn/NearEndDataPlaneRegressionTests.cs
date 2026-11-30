using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Adapters;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.Playback.Contracts;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// Targeted concurrency, cleanup-ordering, ABA, and mode-isolation regression tests for the
/// layered <see cref="NearEndDataPlane"/> architecture.
/// </summary>
public sealed class NearEndDataPlaneRegressionTests
{
    [Fact]
    public void Discontinuity_CancelsActiveSpeakerCandidateAndClearsSpeechOriginOnSameEpoch()
    {
        var speaker = new FakeSpeakerEvidence();
        speaker.NextResult = PendingInferenceResult(streamEpoch: 1, start: 0, end: 320);
        var rig = TestRig.Create(speaker: speaker);

        // Open an active speaker candidate on epoch 1.
        rig.ObserveMainAudio(streamEpoch: 1, startSample: 0, sampleCount: 320);
        rig.Decisions.Current = EvidenceDecision(streamEpoch: 1, start: 0, end: 320, action: BargeInAction.Continue);
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(streamEpoch: 1, startSample: 0, sampleCount: 320), playbackStartupGuardActive: false);
        Assert.True(rig.Module.Candidate.Active);
        SpeakerCandidateId candidateId = rig.Module.Candidate.CandidateId;

        // Discontinuity on main recognition audio must cancel the active external speaker candidate.
        rig.ObserveMainAudio(streamEpoch: 1, startSample: 640, sampleCount: 320, hasDiscontinuity: true);
        Assert.False(rig.Module.Candidate.Active);
        Assert.Contains(candidateId, speaker.CancelledCandidates);

        // Same-epoch discontinuity on an active capture must also clear SpeechOrigin so later
        // endpoints on the same epoch are not filtered by a pre-discontinuity origin.
        var origin = new NearEndSpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 900);
        rig.Module.Capture.Start(turnId: 5, firstFeedSample: 960, speechDurationMs: 40, "test", 0, in origin);
        Assert.True(rig.Module.Capture.EndpointPredatesSpeech(1, 800));

        rig.ObserveMainAudio(streamEpoch: 1, startSample: 1280, sampleCount: 320, hasDiscontinuity: true);
        Assert.Equal(default, rig.Module.Capture.SpeechOrigin);
        Assert.False(rig.Module.Capture.EndpointPredatesSpeech(1, 800));
    }

    [Fact]
    public void CleanupOrder_ExecutesCancelCandidateBeforeRestorePlayback_AndResetIncrementsGenerationOnce()
    {
        var events = new List<string>();
        var playback = new RecordingPlayback(events);
        var speaker = new FakeSpeakerEvidence(events);
        var executor = new NearEndEffectExecutor(playback, new RecordingSignalSink(), new RecordingRecognitionSink(), speaker);

        var duckPolicy = new PlaybackDuckingPolicy();
        BargeInDecision evidence = EvidenceDecision(streamEpoch: 1, start: 0, end: 320, action: BargeInAction.Continue);
        _ = duckPolicy.Update(DuplexFrame(1, 0, 320), in evidence, confirmationPending: false, ownerTurnId: 7, duckGain: 0.2f, releaseMs: 200);
        PlaybackDuckingPolicy.Command restore = duckPolicy.Restore();

        var intents = new NearEndCleanupIntents(new SpeakerCandidateId(42), SpeakerWaitToCancel: null, PendingTimerToDispose: null, restore);
        executor.ExecuteCleanup(in intents);

        Assert.Equal(["cancel:42", "restore:7"], events);

        // Reset() must increment timeline generation exactly once and notify recognition reset.
        var rig = TestRig.Create();
        rig.ObserveMainAudio(streamEpoch: 1, startSample: 0, sampleCount: 320);
        long generationBefore = rig.Module.Timeline.Generation;

        rig.DataPlane.Reset();

        Assert.Equal(generationBefore + 1, rig.Module.Timeline.Generation);
        Assert.Single(rig.Recognition.ResetTurnIds);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public void SpeechOrigin_FiltersOlderUnownedEndpointsAcrossImmediateAndPendingActivation(bool immediateReady)
    {
        var rig = TestRig.Create();
        rig.ObserveMainAudio(streamEpoch: 1, startSample: 0, sampleCount: 640);

        BargeInDecision decision = EvidenceDecision(streamEpoch: 1, start: 320, end: 640, action: BargeInAction.Interrupt);
        var plan = new NearEndCapturePlan(
            StreamEpoch: 1,
            StartSample: 320,
            Source: "main-timeline",
            EndpointVadCandidate: false,
            PreferEndpointVadStart: false,
            Ready: immediateReady);
        ActiveNearEndPreRollSelection selection = immediateReady
            ? new ActiveNearEndPreRollSelection("main-timeline", 320, 1, 320, 640, 320, 640)
            : NearEndTimelineMath.CreatePendingSelection(in plan, in decision);
        NearEndCaptureStart captureStart = immediateReady
            ? NearEndCaptureStart.Ready(plan, selection, [new float[320]])
            : NearEndCaptureStart.Pending(plan, selection);

        var lease = new NearEndConfirmationLease(
            OperationId: 10,
            CandidateId: default,
            OwnerTurnId: rig.Conversation.CurrentTurnId,
            CaptureStart: captureStart,
            Decision: decision,
            EndpointVadCandidate: false,
            IdentityRequired: false,
            IdentityAuthorized: false,
            SpeakerResult: default);
        Assert.True(rig.Module.Journal.TryQueue(in lease));
        Assert.True(rig.DataPlane.TryAcquire(10, out NearEndConfirmationLease acquired));

        // Record an older unowned endpoint predating decision.EndSampleExclusive (640).
        rig.Module.Endpoint.RecordUnowned(rig.Module.Timeline.Generation, streamEpoch: 1, endSample: 400);
        rig.Module.Endpoint.MarkUnownedProcessed();

        SpeakingDecision confirmed = default(SpeakingDecision) with { TurnId = 2, InterruptedTurnId = rig.Conversation.CurrentTurnId };
        Assert.True(rig.DataPlane.TryCommit(in acquired, in confirmed));

        // Capture must remain active and not enter end-drain from the stale endpoint at 400.
        Assert.Equal(2, rig.Module.Capture.ActiveTurnId);
        Assert.False(rig.Module.Capture.EndDrainPending);
        Assert.Equal(new NearEndSpeechOrigin(1, 640), rig.Module.Capture.SpeechOrigin);

        // Even if a stale captureCommittedAfterEndpoint callback arrives later for sample 400, it is ignored.
        rig.Module.Endpoint.RecordUnowned(rig.Module.Timeline.Generation, streamEpoch: 1, endSample: 400);
        rig.DataPlane.ObserveEndpointSpeechEnded(captureCommittedAfterEndpoint: true);
        Assert.False(rig.Module.Capture.EndDrainPending);
        Assert.Empty(rig.Signals.SpeechEndedTurns);
    }

    [Fact]
    public void ConfirmationJournal_AbortAndOverflowPreventAbaLeakageOnSameEpoch()
    {
        var rig = TestRig.Create();
        rig.ObserveMainAudio(streamEpoch: 1, startSample: 0, sampleCount: 640);
        rig.Decisions.Current = EvidenceDecision(streamEpoch: 1, start: 0, end: 320, action: BargeInAction.Interrupt);

        // Case 1: Overflow during QueueConfirmation discards pending lease and clears resumed speech metadata.
        rig.Signals.AcceptConfirmation = false;
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 0, 320), playbackStartupGuardActive: false);
        Assert.False(rig.Module.Journal.HasQueued);
        Assert.Equal("failed:confirmation-overflow", rig.DataPlane.GetDiagnosticSnapshot().LastCandidateOutcome);

        // Case 2: Queued lease records resumed speech, then aborts; next same-epoch lease starts clean.
        rig.Signals.AcceptConfirmation = true;
        rig.Decisions.Current = EvidenceDecision(streamEpoch: 1, start: 0, end: 320, action: BargeInAction.Continue);
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 0, 320), playbackStartupGuardActive: false);
        rig.Decisions.Current = EvidenceDecision(streamEpoch: 1, start: 0, end: 320, action: BargeInAction.Interrupt);
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 0, 320), playbackStartupGuardActive: false);
        long firstOpId = Assert.Single(rig.Signals.ConfirmationOpIds);
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 640, 320), playbackStartupGuardActive: false, latestNearEndSpeech: true);
        Assert.Equal(960, rig.Module.Journal.ResumedSpeechEndSample);

        int restoresBeforeAbort = rig.Playback.RestoreCount;
        Assert.True(rig.DataPlane.TryAcquire(firstOpId, out NearEndConfirmationLease firstLease));
        rig.DataPlane.Abort(in firstLease);
        Assert.Equal(restoresBeforeAbort + 1, rig.Playback.RestoreCount);
        Assert.Equal(0, rig.Module.Journal.ResumedSpeechEndSample);
        Assert.Null(rig.Module.Journal.LocatedVadStart);

        // Queue and commit a second lease on the same epoch with earlier end sample (320).
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 0, 320), playbackStartupGuardActive: false);
        long secondOpId = rig.Signals.ConfirmationOpIds[^1];
        Assert.True(rig.DataPlane.TryAcquire(secondOpId, out NearEndConfirmationLease secondLease));
        SpeakingDecision confirmed = default(SpeakingDecision) with { TurnId = 9, InterruptedTurnId = rig.Conversation.CurrentTurnId };
        Assert.True(rig.DataPlane.TryCommit(in secondLease, in confirmed));

        // Second capture's SpeechOrigin must come from its own decision (320), never stale 960 from the aborted lease.
        Assert.Equal(new NearEndSpeechOrigin(1, 320), rig.Module.Capture.SpeechOrigin);
    }

    [Fact]
    public async Task SpeakerWait_CancellationExitIsStrictlyInert()
    {
        var clock = new ManualTimerTimeProvider();
        var speaker = new FakeSpeakerEvidence();
        speaker.NextResult = PendingInferenceResult(streamEpoch: 1, start: 0, end: 320);
        var logger = new RecordingLogger();
        var tracker = new RecordingTaskTracker();
        var rig = TestRig.Create(speaker: speaker, timeProvider: clock, logger: logger, taskTracker: tracker);

        rig.ObserveMainAudio(streamEpoch: 1, startSample: 0, sampleCount: 320);
        rig.Decisions.Current = EvidenceDecision(streamEpoch: 1, start: 0, end: 320, action: BargeInAction.Continue);
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 0, 320), playbackStartupGuardActive: false);

        Task waitTask = Assert.Single(tracker.TrackedTasks);
        int evalsBeforeCancel = speaker.EvaluateCount;
        int logsBeforeCancel = logger.Entries.Count;

        // Leave Speaking so the candidate clears and cancels the background wait strictly outside _lock.
        rig.Conversation.IsSpeakingWithoutPendingCandidate = false;
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 320, 320), playbackStartupGuardActive: false);

        await waitTask.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(evalsBeforeCancel, speaker.EvaluateCount);
        Assert.Empty(rig.Signals.ConfirmationOpIds);
        Assert.Equal(logsBeforeCancel, logger.Entries.Count);
        Assert.Single(speaker.CancelledCandidates);
    }

    [Fact]
    public void AcousticConcurrencyGuard_SkipsInterruptWhileCaptureIsActiveOrPending()
    {
        var rig = TestRig.Create();
        rig.ObserveMainAudio(streamEpoch: 1, startSample: 0, sampleCount: 640);
        BargeInDecision interrupt = EvidenceDecision(streamEpoch: 1, start: 0, end: 320, action: BargeInAction.Interrupt);

        // Put capture directly into Pending state (simulating a concurrent CommitCapture racing a duplex Interrupt).
        var pendingPlan = new NearEndCapturePlan(1, 900, "main-timeline", EndpointVadCandidate: false, PreferEndpointVadStart: false, Ready: false);
        var dummyLease = new NearEndConfirmationLease(
            OperationId: 99,
            CandidateId: default,
            OwnerTurnId: rig.Conversation.CurrentTurnId,
            CaptureStart: NearEndCaptureStart.Pending(pendingPlan, NearEndTimelineMath.CreatePendingSelection(in pendingPlan, in interrupt)),
            Decision: interrupt,
            EndpointVadCandidate: false,
            IdentityRequired: false,
            IdentityAuthorized: false,
            SpeakerResult: default);
        rig.Module.Capture.BeginPending(turnId: 4, in pendingPlan, in dummyLease, speechDurationMs: 40, new NearEndSpeechOrigin(1, 320));

        // Drive the acoustic confirmation coordinator directly while capture is Pending.
        NearEndState state = GetPrivateField<NearEndState>(rig.DataPlane, "_state");
        Assert.False(state.TryPrepareAcousticConfirmation(
            rig.Conversation.CurrentTurnId,
            in interrupt,
            out _,
            out bool logCannotStart,
            out _,
            out NearEndCleanupIntents cleanup));
        Assert.False(logCannotStart);
        Assert.True(cleanup.IsEmpty);
        Assert.Equal("skipped:candidate-state-mismatch", rig.DataPlane.GetDiagnosticSnapshot().LastCandidateOutcome);
        Assert.Empty(rig.Signals.ConfirmationOpIds);
    }

    [Fact]
    public void DeniedAnchor_PreservedOnInactiveAndFailedPlanButClearedOnOnsetDiscontinuityStopAndReset()
    {
        var speaker = new FakeSpeakerEvidence();
        var rig = TestRig.Create(speaker: speaker, cooldownMs: 0);
        rig.ObserveMainAudio(streamEpoch: 1, startSample: 0, sampleCount: 960);

        // 1. Trigger denial to establish DeniedAnchorFloor on epoch 1.
        speaker.NextResult = new SpeakerVerificationResult(
            SpeakerVerificationStatus.Mismatch,
            0.1f,
            0.5f,
            1,
            0,
            320,
            SpeakerVerificationReason.MajorityMismatch,
            LatestEvaluatedWindowStartSample: 200);
        rig.Decisions.Current = EvidenceDecision(streamEpoch: 1, start: 0, end: 320, action: BargeInAction.Continue);
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 0, 320), playbackStartupGuardActive: false);
        Assert.True(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out long floor));
        Assert.Equal(201, floor);

        // 2. Open a second candidate past floor, then leave Speaking -> preserves DeniedAnchor.
        speaker.NextResult = PendingInferenceResult(streamEpoch: 1, start: 201, end: 640);
        rig.Decisions.Current = EvidenceDecision(streamEpoch: 1, start: 201, end: 640, action: BargeInAction.Continue);
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 320, 320), playbackStartupGuardActive: false);
        Assert.True(rig.Module.Candidate.Active);
        rig.Conversation.IsSpeakingWithoutPendingCandidate = false;
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 640, 320), playbackStartupGuardActive: false);
        Assert.False(rig.Module.Candidate.Active);
        Assert.True(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));

        // 3. Open candidate again, then playback becomes inactive -> preserves DeniedAnchor.
        rig.Conversation.IsSpeakingWithoutPendingCandidate = true;
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 320, 320), playbackStartupGuardActive: false);
        Assert.True(rig.Module.Candidate.Active);
        rig.Playback.IsPlaybackActive = false;
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 640, 320), playbackStartupGuardActive: false);
        Assert.False(rig.Module.Candidate.Active);
        Assert.True(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));
        rig.Playback.IsPlaybackActive = true;

        // 4. Failed plan (!hasPlan) in TryPrepareAcousticConfirmation -> preserves DeniedAnchor.
        NearEndState state = GetPrivateField<NearEndState>(rig.DataPlane, "_state");
        BargeInDecision unusable = EvidenceDecision(streamEpoch: 1, start: 201, end: 640, action: BargeInAction.Interrupt) with { HasDiscontinuity = true };
        Assert.False(state.TryPrepareAcousticConfirmation(rig.Conversation.CurrentTurnId, in unusable, out _, out _, out _, out _));
        Assert.True(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));

        // 5. ObserveEndpointSpeechStarted clears DeniedAnchor.
        rig.DataPlane.ObserveEndpointSpeechStarted();
        Assert.False(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));

        // Re-establish DeniedAnchor, then verify discontinuity clears it.
        speaker.NextResult = new SpeakerVerificationResult(
            SpeakerVerificationStatus.Mismatch, 0.1f, 0.5f, 1, 0, 320, SpeakerVerificationReason.MajorityMismatch, LatestEvaluatedWindowStartSample: 200);
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 0, 320), playbackStartupGuardActive: false);
        Assert.True(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));
        rig.ObserveMainAudio(streamEpoch: 1, startSample: 960, sampleCount: 320, hasDiscontinuity: true);
        Assert.False(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));

        // Re-establish DeniedAnchor, then verify StopCapture clears it.
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 0, 320), playbackStartupGuardActive: false);
        Assert.True(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));
        rig.Module.Capture.Start(turnId: 8, firstFeedSample: 0, speechDurationMs: 40, "test", 0, default);
        Assert.True(rig.DataPlane.StopCapture(turnId: 8, startCooldown: false));
        Assert.False(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));

        // Re-establish DeniedAnchor, then verify Reset clears it.
        rig.DataPlane.ObserveDuplexAudio(DuplexFrame(1, 0, 320), playbackStartupGuardActive: false);
        Assert.True(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));
        rig.DataPlane.Reset();
        Assert.False(rig.Module.Candidate.TryGetDeniedAnchorFloor(1, out _));
    }

    // ---------------------------------------------------------------------------------------
    // Helpers & test doubles
    // ---------------------------------------------------------------------------------------

    private static T GetPrivateField<T>(object instance, string fieldName)
        => (T)instance.GetType().GetField(fieldName, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(instance)!;

    private static SpeakerVerificationResult PendingInferenceResult(long streamEpoch, long start, long end)
        => new(
            SpeakerVerificationStatus.Pending,
            0f,
            0.5f,
            streamEpoch,
            start,
            end,
            SpeakerVerificationReason.WaitingForInference,
            PendingWindowStartSample: start,
            PendingWindowEndSampleExclusive: end);

    private static BargeInDecision EvidenceDecision(long streamEpoch, long start, long end, BargeInAction action)
        => new(
            Action: action,
            FrameCount: 8,
            AcceptedFrameCount: 8,
            RejectedFrameCount: 0,
            EchoLikeFrameCount: 0,
            TotalDurationMs: 160,
            AcceptedDurationMs: 160,
            RequiredDurationMs: 100,
            ScoreDurationMs: 160,
            PeakScoreDurationMs: 160,
            LastFrameRms: 0.1,
            LastRequiredRms: 0.05,
            MinRequiredRms: 0.05,
            MaxRequiredRms: 0.05,
            Reason: "test",
            StreamEpoch: streamEpoch,
            StartSample: start,
            EndSampleExclusive: end,
            LatestFrameAccepted: true);

    private static DuplexAudioFrame DuplexFrame(long streamEpoch, long startSample, int sampleCount)
    {
        float[] audio = new float[sampleCount];
        return new DuplexAudioFrame(
            SequenceNumber: 1,
            TimestampTicks: 1,
            SampleRate: 16000,
            Channels: 1,
            FrameCount: (uint)sampleCount,
            CaptureProcessed: true,
            RenderReference: audio,
            CaptureRaw: audio,
            CaptureBeforeAec: audio,
            CaptureAfterAec: audio,
            StreamEpoch: streamEpoch,
            StartSample: startSample,
            HasDiscontinuity: false,
            PlaybackGain: 1f);
    }

    private sealed class TestRig
    {
        public required NearEndModule Module { get; init; }
        public NearEndDataPlane DataPlane => Module.DataPlane;
        public required MutableConversationView Conversation { get; init; }
        public required MutableDecisionSource Decisions { get; init; }
        public required RecordingPlayback Playback { get; init; }
        public required RecordingSignalSink Signals { get; init; }
        public required RecordingRecognitionSink Recognition { get; init; }

        public void ObserveMainAudio(long streamEpoch, long startSample, int sampleCount, bool hasDiscontinuity = false)
        {
            float[] audio = new float[sampleCount];
            var range = new CaptureRange(streamEpoch, 1, 1, startSample, startSample + sampleCount, 1);
            var frame = new ProcessedCaptureFrame(range, 16000, 1, audio, sampleCount, hasDiscontinuity);
            DataPlane.ObserveRecognitionAudio(in frame);
        }

        public static TestRig Create(
            ISpeakerEvidenceProvider? speaker = null,
            TimeProvider? timeProvider = null,
            ILogger? logger = null,
            IRuntimeTaskTracker? taskTracker = null,
            int cooldownMs = 500)
        {
            var conversation = new MutableConversationView();
            var decisions = new MutableDecisionSource();
            var playback = new RecordingPlayback();
            var signals = new RecordingSignalSink();
            var recognition = new RecordingRecognitionSink();
            var options = new VoiceAssistantBargeInOptions
            {
                Enable = true,
                ActiveNearEndPreRollMs = 0,
                ActiveNearEndCooldownMs = cooldownMs,
                PlaybackDuckGain = 0.2f,
                PlaybackDuckReleaseMs = 200,
            };
            NearEndModule module = NearEndModuleFactory.Create(new NearEndModuleDependencies
            {
                Options = options,
                Conversation = conversation,
                Decisions = decisions,
                AudioFormat = new AssistantAudioFormat(new StubAudioInput(), new StubSynthesizer()),
                Logger = logger ?? new RecordingLogger(),
                Runtime = new StubLivenessView(),
                Playback = playback,
                Control = signals,
                RecognitionAudio = recognition,
                SpeakerEvidence = speaker,
                TimeProvider = timeProvider,
                TaskTracker = taskTracker,
            });
            return new TestRig
            {
                Module = module,
                Conversation = conversation,
                Decisions = decisions,
                Playback = playback,
                Signals = signals,
                Recognition = recognition,
            };
        }
    }

    private sealed class MutableConversationView : IActiveNearEndConversationView
    {
        public bool IsSpeakingWithoutPendingCandidate { get; set; } = true;
        public long CurrentTurnId { get; set; } = 1;
    }

    private sealed class MutableDecisionSource : IActiveNearEndDecisionSource
    {
        public BargeInDecision Current { get; set; }
        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => Current;
    }

    private sealed class StubLivenessView : IRuntimeLivenessView
    {
        public bool IsStopping => false;
    }

    private sealed class RecordingPlayback : IPlaybackDuckingControl
    {
        private readonly List<string>? _events;
        public RecordingPlayback(List<string>? events = null) => _events = events;
        public bool IsPlaybackActive { get; set; } = true;
        public int RestoreCount { get; private set; }

        public bool TryDuckPlayback(long ownerTurnId, float gain, float originalGain)
        {
            _events?.Add($"duck:{ownerTurnId}");
            return true;
        }

        public bool TryRestorePlayback(long ownerTurnId)
        {
            RestoreCount++;
            _events?.Add($"restore:{ownerTurnId}");
            return true;
        }
    }

    private sealed class RecordingSignalSink : IActiveNearEndSignalSink
    {
        private long _nextOpId;
        public bool AcceptConfirmation { get; set; } = true;
        public List<long> ConfirmationOpIds { get; } = [];
        public List<long> SpeechEndedTurns { get; } = [];
        public List<AssistantFailure> Faults { get; } = [];

        public long NextOperationId() => Interlocked.Increment(ref _nextOpId);

        public bool TryEnqueueConfirmation(long operationId)
        {
            if (!AcceptConfirmation)
                return false;
            ConfirmationOpIds.Add(operationId);
            return true;
        }

        public void EnqueueSpeechEnded(long turnId, TimeSpan duration) => SpeechEndedTurns.Add(turnId);
        public void ReportDataPlaneFault(AssistantFailure failure) => Faults.Add(failure);
    }

    private sealed class RecordingRecognitionSink : INearEndRecognitionAudioSink
    {
        public List<long> ResetTurnIds { get; } = [];
        public bool TryFeed(long turnId, ReadOnlySpan<float> audio) => true;
        public bool HasAttachedSession(long turnId) => true;
        public void Reset(long turnId) => ResetTurnIds.Add(turnId);
    }

    private sealed class FakeSpeakerEvidence : ISpeakerEvidenceProvider
    {
        private readonly List<string>? _events;
        private readonly TaskCompletionSource _evidenceChanged = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private long _nextId;
        private int _evaluateCount;

        public FakeSpeakerEvidence(List<string>? events = null) => _events = events;
        public SpeakerVerificationResult NextResult { get; set; }
        public List<SpeakerCandidateId> CancelledCandidates { get; } = [];
        public int EvaluateCount => Volatile.Read(ref _evaluateCount);
        public Task? EvidenceChanged => _evidenceChanged.Task;

        public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextId));

        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
        {
            Interlocked.Increment(ref _evaluateCount);
            return NextResult;
        }

        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
            => Task.FromResult(NextResult);

        public void Cancel(SpeakerCandidateId candidateId)
        {
            CancelledCandidates.Add(candidateId);
            _events?.Add($"cancel:{candidateId.Value}");
        }

        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromSeconds(10);
    }

    private sealed class RecordingTaskTracker : IRuntimeTaskTracker
    {
        public List<Task> TrackedTasks { get; } = [];
        public void Track(Task task, string taskName, long? ownerTurnId = null) => TrackedTasks.Add(task);
    }

    private sealed class RecordingLogger : ILogger
    {
        public List<string> Entries { get; } = [];
        public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;
        public bool IsEnabled(LogLevel logLevel) => true;

        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
            => Entries.Add(formatter(state, exception));
    }

    private sealed class StubAudioInput : IAssistantAudioInput
    {
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;
        public SampleFormat SampleFormat => SampleFormat.Float32;
        public bool IsCapturing => true;
    }

    private sealed class StubSynthesizer : ISpeechSynthesizer
    {
        public int OutputSampleRate => 16000;
        public int OutputChannels => 1;
        public IAsyncEnumerable<SynthesizedAudioChunk> SynthesizeAsync(string text, CancellationToken cancellationToken)
            => AsyncEnumerable.Empty<SynthesizedAudioChunk>();
    }
}
