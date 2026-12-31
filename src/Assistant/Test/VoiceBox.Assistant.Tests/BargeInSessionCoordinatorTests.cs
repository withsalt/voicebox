using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.State;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Controllers;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class BargeInSessionCoordinatorTests
{
    private static readonly PcmFormat Format16kMono = new(16000, 1);

    [Fact]
    public async Task PlaybackDuckingExecutor_StaleRestoreNeverOverwritesNewDuck_AndIndependentOwnersStayIsolated()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play, clock);
        var observer = new RecordingPlaybackObserver();
        var startupGuard = new PlaybackStartupGuard(clock);
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1);
        await using var playback = new PlaybackCoordinator(
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono),
            config,
            new FakeTtsService(),
            frontend.Output,
            startupGuard,
            observer,
            logger: NullLogger.Instance);
        using var runCts = new CancellationTokenSource();
        await playback.StartAsync(runCts.Token);

        var started1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle turn1 = await playback.EnqueueAsync(ownerTurnId: 1, HoldOpenAsync(started1), CancellationToken.None);
        await started1.Task.WaitAsync(TimeSpan.FromSeconds(5));
        var executor = new PlaybackDuckingExecutor(playback);

        // Act & Assert: Duck seq=1 -> Restore seq=2 -> Duck seq=3 -> late stale Restore(seq=2) dropped -> older Duck(seq=1) dropped -> Restore(seq=4).
        Assert.True(executor.ExecuteDuck(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Duck, 1, 1, 0.25f, 1.0f)));
        Assert.Equal(0.25f, play.Gain);

        executor.ExecuteRestore(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Restore, 2, 1, 0f, 0f));
        Assert.Equal(1.0f, play.Gain);

        Assert.True(executor.ExecuteDuck(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Duck, 3, 1, 0.2f, 1.0f)));
        Assert.Equal(0.2f, play.Gain);

        executor.ExecuteRestore(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Restore, 2, 1, 0f, 0f));
        Assert.Equal(0.2f, play.Gain);

        Assert.True(executor.ExecuteDuck(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Duck, 1, 1, 0.5f, 1.0f)));
        Assert.Equal(0.2f, play.Gain);

        executor.ExecuteRestore(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Restore, 4, 1, 0f, 0f));
        Assert.Equal(1.0f, play.Gain);

        Assert.True(playback.StopOwnedPlayback(1));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn1.Completion);

        // Turn 2 starts with independent sequence tracking (seq=1 is not blocked by Turn 1's seq=4).
        var started2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle turn2 = await playback.EnqueueAsync(ownerTurnId: 2, HoldOpenAsync(started2), CancellationToken.None);
        await started2.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.True(executor.ExecuteDuck(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Duck, 1, 2, 0.3f, 1.0f)));
        Assert.Equal(0.3f, play.Gain);

        Assert.True(playback.StopOwnedPlayback(2));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn2.Completion);
        await playback.StopAsync();
    }

    [Fact]
    public void BargeInSessionCoordinator_DiscontinuityAndEpochChange_InvalidatesTimelineConsistently_AndCooldownUsesInjectedTimeProvider()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(16000 * 35);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        var recognition = new RecognitionPipeline(
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono),
            new ControlledAsrService(),
            new RecordingRecognitionObserver(),
            track,
            logger: NullLogger.Instance);
        var ducker = new FakePlaybackDucker();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        using var detector = new StubPlaybackBargeInDetector();
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions(),
            assistantContext,
            track,
            conversation,
            detector,
            observer,
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            ducker,
            logger: NullLogger.Instance,
            tuning: new BargeInTuning { ActiveNearEndCooldownMs = 300 });

        // Act 1: Ingest epoch-1 frame and open an endpoint VAD candidate.
        float[] chunk1 = [0.11f, 0.22f, 0.33f, 0.44f];
        var seg1 = new AudioSegment(1, 0, 4);
        AudioWriteResult w1 = track.Write(chunk1, in seg1);
        MainAudioObservation obs1 = coordinator.ObserveRecognitionAudio(in seg1, w1.TimelineGeneration, hasDiscontinuity: false);
        coordinator.ObserveEndpointSpeechStarted(seg1);
        Assert.True(coordinator.GetProcessingState().HasPendingCandidate);

        // Act 2: Discontinuity + StreamEpoch change (1 -> 2) advances Generation and clears candidate.
        float[] chunk2 = [0.55f, 0.66f, 0.77f, 0.88f];
        var seg2 = new AudioSegment(2, 0, 4);
        AudioWriteResult w2 = track.Write(chunk2, in seg2, hasDiscontinuity: true);
        MainAudioObservation obs2 = coordinator.ObserveRecognitionAudio(in seg2, w2.TimelineGeneration, hasDiscontinuity: true);

        // Assert 1 & 2
        Assert.True(obs2.HasDiscontinuity);
        Assert.Equal(2, obs2.StreamEpoch);
        Assert.True(obs2.Generation > obs1.Generation);
        Assert.False(coordinator.GetProcessingState().HasPendingCandidate);

        AudioTrackBounds bounds = track.GetBounds();
        Assert.Equal(2, bounds.StreamEpoch);
        Assert.Equal(0, bounds.RetainedStartSample);
        Assert.Equal(4, bounds.EndSampleExclusive);
        float[] readBuf = new float[4];
        Assert.False(track.TryReadRange(in seg1, 0, readBuf, out _, out AudioReadStatus oldStatus));
        Assert.Equal(AudioReadStatus.EpochChanged, oldStatus);
        Assert.True(track.TryReadRange(in seg2, 0, readBuf, out int readNew, out AudioReadStatus newStatus));
        Assert.Equal(AudioReadStatus.Ok, newStatus);
        Assert.Equal(4, readNew);
        Assert.Equal(chunk2, readBuf);

        // Act & Assert 3: Cooldown strictly obeys injected SteppingTimeProvider.
        Assert.False(coordinator.IsInCooldown());
        coordinator.StartCooldown();
        Assert.True(coordinator.IsInCooldown());
        clock.Advance(TimeSpan.FromMilliseconds(299));
        Assert.True(coordinator.IsInCooldown());
        clock.Advance(TimeSpan.FromMilliseconds(1));
        Assert.False(coordinator.IsInCooldown());
    }

    [Fact]
    public void NearEndCaptureState_StreamEpochChangeAndBackwardDiscontinuity_RebasesWithoutStallingDirectFeed()
    {
        var capture = new NearEndCaptureState();
        var origin = new NearEndCaptureState.SpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 48000);
        capture.Start(5, 1, 48000, 200, "main", 1600, in origin);

        capture.RebaseDirectFeedOnDiscontinuity(streamEpoch: 2, endSample: 320);
        Assert.Equal(320, capture.DirectFeedNextSample);

        var nextObs = new MainAudioObservation(2, 2, 2, 320, 640, false);
        NearEndCaptureState.FeedDecision decision = capture.ReserveFeed(in nextObs, currentGeneration: 2, currentStreamEpoch: 2);
        Assert.True(decision.Handled);
        Assert.True(decision.Reservation.IsValid);
        Assert.Equal(2, decision.Reservation.StreamEpoch);
        Assert.Equal(320, decision.Reservation.StartSample);
        Assert.Equal(640, decision.Reservation.EndSampleExclusive);
        Assert.Equal(640, capture.DirectFeedNextSample);

        var staleEpoch1 = new NearEndCaptureState.FeedReservation(5, 1, 320, 640);
        capture.CompleteFeed(5, in staleEpoch1, failed: true);
        Assert.Equal(640, capture.DirectFeedNextSample);
    }

    [Fact]
    public void NearEndCaptureState_Draining_StreamEpochChangeWithLowerSampleForcesEndDrain()
    {
        var capture = new NearEndCaptureState();
        var origin = new NearEndCaptureState.SpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 48000);
        capture.Start(7, 1, 48000, 200, "main", 1600, in origin);
        capture.BeginDrain(streamEpoch: 1, endSampleExclusive: 56000, hasDiscontinuity: false, timeoutSamples: 16000);

        var epoch2Obs = new MainAudioObservation(2, 2, 2, 0, 320, false);
        NearEndCaptureState.FeedDecision decision = capture.ReserveFeed(in epoch2Obs, currentGeneration: 2, currentStreamEpoch: 2);

        Assert.True(decision.Handled);
        Assert.False(decision.Reservation.IsValid);
        Assert.True(decision.Finalized);
        Assert.Equal("stream-epoch-changed", decision.Outcome.Reason);
        Assert.Equal(48000, decision.Outcome.FedThroughSample);
        Assert.Equal(8000, decision.Outcome.MissingSamples);
    }

    [Fact]
    public void NearEndCaptureState_BeginDrainOnNewEpoch_DoesNotTreatOldEpochWatermarkAsAligned()
    {
        var capture = new NearEndCaptureState();
        var origin = new NearEndCaptureState.SpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 48000);
        capture.Start(8, 1, 48000, 200, "main", 1600, in origin);

        capture.BeginDrain(streamEpoch: 2, endSampleExclusive: 640, hasDiscontinuity: false, timeoutSamples: 16000);
        Assert.False(capture.TryClaimEndFinalization(out _, out _));

        var obs = new MainAudioObservation(2, 2, 2, 0, 640, false);
        NearEndCaptureState.FeedDecision decision = capture.ReserveFeed(in obs, currentGeneration: 2, currentStreamEpoch: 2);
        Assert.True(decision.Handled);
        Assert.True(decision.Reservation.IsValid);
        Assert.Equal(2, decision.Reservation.StreamEpoch);
        Assert.Equal(0, decision.Reservation.StartSample);
        Assert.Equal(640, decision.Reservation.EndSampleExclusive);

        capture.CompleteFeed(8, decision.Reservation, failed: false);
        Assert.True(capture.TryClaimEndFinalization(out _, out NearEndCaptureState.DrainOutcome outcome));
        Assert.Equal("aligned", outcome.Reason);
        Assert.Equal(640, outcome.FedThroughSample);
        Assert.Equal(0, outcome.MissingSamples);
    }

    [Fact]
    public void NearEndCaptureState_RebasePending_ClearsStaleEndpointVadFlags()
    {
        var capture = new NearEndCaptureState();
        var plan = new NearEndCapturePlan(1, 48000, "main-vad-timeline", EndpointVadCandidate: true, PreferEndpointVadStart: true, Ready: false);
        var lease = new NearEndConfirmationLease(
            1,
            default,
            1,
            plan,
            ActiveNearEndPreRollSelection.Empty("main-vad-timeline"),
            AudioSegment.Empty,
            0,
            default,
            EndpointVadCandidate: true,
            IdentityRequired: false,
            IdentityAuthorized: false,
            default);
        var origin = new NearEndCaptureState.SpeechOrigin(1, 48000);

        capture.BeginPending(9, in plan, in lease, 200, in origin);
        Assert.True(capture.RebasePending(streamEpoch: 2, endSample: 320));
        Assert.True(capture.TryGetPending(out NearEndCaptureState.PendingCapture rebased));
        Assert.Equal(2, rebased.Plan.StreamEpoch);
        Assert.Equal(320, rebased.Plan.StartSample);
        Assert.False(rebased.Plan.EndpointVadCandidate);
        Assert.False(rebased.Plan.PreferEndpointVadStart);
    }

    [Fact]
    public void NearEndCaptureState_SuppressedSameEpochDiscontinuity_AdvancesWatermarkPastSkippedFrame()
    {
        var capture = new NearEndCaptureState();
        var origin = new NearEndCaptureState.SpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 0);
        capture.Start(4, 1, 320, 100, "main", 320, in origin);

        capture.RebaseDirectFeedOnDiscontinuity(streamEpoch: 1, endSample: 640);
        Assert.Equal(640, capture.DirectFeedNextSample);

        var nextObs = new MainAudioObservation(2, 2, 1, 640, 960, false);
        NearEndCaptureState.FeedDecision decision = capture.ReserveFeed(in nextObs, currentGeneration: 2, currentStreamEpoch: 1);
        Assert.Equal(960, capture.DirectFeedNextSample);
        Assert.True(decision.Handled);
        Assert.True(decision.Reservation.IsValid);
        Assert.Equal(640, decision.Reservation.StartSample);
        Assert.Equal(960, decision.Reservation.EndSampleExclusive);
    }

    [Fact]
    public void NearEndCaptureState_PlanCommitWithDowngradedInitialSegment_RebasesToTimelineEnd()
    {
        var plan = new NearEndCapturePlan(1, 0, "main-timeline", EndpointVadCandidate: false, PreferEndpointVadStart: false, Ready: true);
        var selection = new ActiveNearEndPreRollSelection("main-timeline", 320, 1, 0, 320, 0, 320);
        var lease = new NearEndConfirmationLease(10, default, 1, plan, selection, new AudioSegment(1, 0, 320), 1, default, false, false, false, default);

        NearEndCaptureState.CommitIntent intent = BargeInCapturePlanner.PlanCommit(
            in lease,
            committedStreamEpoch: 1,
            committedTrackGeneration: 1,
            timelineGeneration: 1,
            timelineEndSample: 640,
            locatedVadStart: null,
            resumedSpeechEndSample: 0,
            endpointUnownedObserved: false,
            preRollSamples: 0,
            recognitionAudioLimitSamples: 0,
            initialSegmentDowngraded: true);

        Assert.False(intent.IsPending);
        Assert.True(intent.RebasedAfterStreamEpochChange);
        Assert.Equal(640, intent.FirstFeedSample);
    }

    [Fact]
    public void NearEndCaptureState_PlaybackRecognitionAudioLimitMs_CapsPreConfirmationAcrossAllPathsWithoutTruncatingPostConfirmationAudio()
    {
        var cappedTuning = new BargeInTuning { PlaybackRecognitionAudioLimitMs = 100, ActiveNearEndPreRollMs = 0 };
        BargeInRuntimeOptions cappedRuntime = BargeInRuntimeOptions.From(new(), Format16kMono, identityRequired: false, tuning: cappedTuning);
        var track = new AudioTrack(cappedRuntime.ReservoirSamples);
        var timeline = new NearEndTimeline(track);
        var seg0 = new AudioSegment(1, 0, 16000);
        AudioWriteResult w0 = track.Write(new float[16000], in seg0);
        timeline.Observe(in seg0, w0.TimelineGeneration, hasDiscontinuity: false);

        BargeInDecision decision = CreateInterruptDecision(streamEpoch: 1, startSample: 10240, endSample: 16000);

        // 1. main-timeline (pure DTD)
        Assert.True(BargeInCapturePlanner.TryBuildPlan(in decision, timeline, 0, -1, cappedRuntime, Format16kMono, out NearEndCapturePlan dtdPlan));
        Assert.Equal("main-timeline", dtdPlan.Source);
        Assert.Equal(14400, dtdPlan.StartSample);
        Assert.True(BargeInCapturePlanner.TryResolvePlanSegment(
            in dtdPlan,
            in decision,
            timeline,
            cappedRuntime.TimelineAlignedAudioLimitSamples,
            out ActiveNearEndPreRollSelection dtdSelection,
            out _,
            out _));
        Assert.Equal(1600, dtdSelection.Samples);

        // 2. main-candidate (speaker anchor at 3200)
        Assert.True(BargeInCapturePlanner.TryBuildPlan(in decision, timeline, 1, 3200, cappedRuntime, Format16kMono, out NearEndCapturePlan candidatePlan));
        Assert.Equal("main-candidate", candidatePlan.Source);
        Assert.Equal(14400, candidatePlan.StartSample);
        Assert.True(BargeInCapturePlanner.TryResolvePlanSegment(
            in candidatePlan,
            in decision,
            timeline,
            cappedRuntime.TimelineAlignedAudioLimitSamples,
            out ActiveNearEndPreRollSelection candidateSelection,
            out _,
            out _));
        Assert.Equal(1600, candidateSelection.Samples);

        // 3. main-vad-timeline (located VAD start at 3200)
        timeline.BeginCandidate();
        timeline.ExtendCandidate(1, 3200, 16000);
        Assert.True(BargeInCapturePlanner.TryBuildPlan(in decision, timeline, 0, -1, cappedRuntime, Format16kMono, out NearEndCapturePlan vadPlan));
        Assert.Equal("main-vad-timeline", vadPlan.Source);
        Assert.Equal(14400, vadPlan.StartSample);
        Assert.True(BargeInCapturePlanner.TryResolvePlanSegment(
            in vadPlan,
            in decision,
            timeline,
            cappedRuntime.TimelineAlignedAudioLimitSamples,
            out ActiveNearEndPreRollSelection vadSelection,
            out _,
            out _));
        Assert.Equal(1600, vadSelection.Samples);

        // 4. Post-confirmation live audio [16000, 19200) must NOT be truncated.
        var segPost = new AudioSegment(1, 16000, 19200);
        AudioWriteResult wPost = track.Write(new float[3200], in segPost);
        timeline.Observe(in segPost, wPost.TimelineGeneration, hasDiscontinuity: false);
        Assert.True(BargeInCapturePlanner.TryResolvePlanSegment(
            in vadPlan,
            in decision,
            timeline,
            cappedRuntime.TimelineAlignedAudioLimitSamples,
            out ActiveNearEndPreRollSelection postConfirmSnap,
            out _,
            out _));
        Assert.Equal(14400, postConfirmSnap.SelectedStartSample);
        Assert.Equal(19200, postConfirmSnap.SelectedEndSample);
        Assert.Equal(4800, postConfirmSnap.Samples);

        // 5. Delayed PlanCommit with late locatedVadStart=3200 stays clamped at 14400.
        NearEndCapturePlan pendingPlan = dtdPlan with { PreferEndpointVadStart = true, Ready = false };
        var pendingLease = new NearEndConfirmationLease(
            7,
            default,
            1,
            pendingPlan,
            BargeInCapturePlanner.CreatePendingSelection(in pendingPlan, in decision),
            AudioSegment.Empty,
            0,
            decision,
            false,
            false,
            false,
            default);
        NearEndCaptureState.CommitIntent commitIntent = BargeInCapturePlanner.PlanCommit(
            in pendingLease,
            1,
            timeline.TrackGeneration,
            timeline.Generation,
            19200,
            (timeline.Generation, 3200),
            0,
            false,
            0,
            cappedRuntime.RecognitionAudioLimitSamples);
        Assert.True(commitIntent.IsPending);
        Assert.Equal(14400, commitIntent.PendingPlan.StartSample);

        // 6. Delayed PlanActivation preserves [16000, 19200) while clamping pre-confirmation at 14400.
        NearEndCaptureState.ActivationIntent activationIntent = BargeInCapturePlanner.PlanActivation(
            in pendingPlan,
            in decision,
            1,
            0,
            19200,
            timeline,
            0,
            cappedRuntime.MaxCandidateAgeSamples,
            allowVadFallback: false,
            cappedRuntime.RecognitionAudioLimitSamples);
        Assert.True(activationIntent.CanActivate);
        Assert.True(activationIntent.LocatedVad);
        Assert.Equal(14400, activationIntent.StartSample);
        Assert.Equal(19200, activationIntent.EndSampleExclusive);

        // 7. Unlimited (PlaybackRecognitionAudioLimitMs = 0) preserves full VAD start 3200.
        BargeInRuntimeOptions unlimitedLimitRuntime = BargeInRuntimeOptions.From(
            new(),
            Format16kMono,
            identityRequired: false,
            tuning: new BargeInTuning { PlaybackRecognitionAudioLimitMs = 0, ActiveNearEndPreRollMs = 0 });
        Assert.True(BargeInCapturePlanner.TryBuildPlan(
            in decision,
            timeline,
            0,
            -1,
            unlimitedLimitRuntime,
            Format16kMono,
            out NearEndCapturePlan unlimitedPlan));
        Assert.Equal("main-vad-timeline", unlimitedPlan.Source);
        Assert.Equal(3200, unlimitedPlan.StartSample);

        // 8. Pre-roll > recognition limit still obeys recognition limit.
        BargeInRuntimeOptions largePreRollRuntime = BargeInRuntimeOptions.From(
            new(),
            Format16kMono,
            identityRequired: false,
            tuning: new BargeInTuning { PlaybackRecognitionAudioLimitMs = 100, ActiveNearEndPreRollMs = 360 });
        Assert.True(BargeInCapturePlanner.TryBuildPlan(in decision, timeline, 0, -1, largePreRollRuntime, Format16kMono, out NearEndCapturePlan preRollPlan));
        Assert.Equal(14400, preRollPlan.StartSample);

        // 9. PlanCommit defensive clamp (without locatedVadStart) + PlanActivation allowVadFallback=true.
        var unclampedPlan = new NearEndCapturePlan(1, 3200, "main-timeline", false, PreferEndpointVadStart: true, Ready: false);
        NearEndConfirmationLease unclampedLease = pendingLease with { CapturePlan = unclampedPlan };
        NearEndCaptureState.CommitIntent clampedNoVadCommit = BargeInCapturePlanner.PlanCommit(
            in unclampedLease,
            1,
            timeline.TrackGeneration,
            timeline.Generation,
            19200,
            locatedVadStart: null,
            0,
            false,
            0,
            cappedRuntime.RecognitionAudioLimitSamples);
        Assert.True(clampedNoVadCommit.IsPending);
        Assert.Equal(14400, clampedNoVadCommit.PendingPlan.StartSample);

        timeline.RestartCandidate();
        NearEndCaptureState.ActivationIntent fallbackActivation = BargeInCapturePlanner.PlanActivation(
            in unclampedPlan,
            in decision,
            1,
            0,
            19200,
            timeline,
            0,
            cappedRuntime.MaxCandidateAgeSamples,
            allowVadFallback: true,
            cappedRuntime.RecognitionAudioLimitSamples);
        Assert.True(fallbackActivation.CanActivate);
        Assert.False(fallbackActivation.LocatedVad);
        Assert.Equal(14400, fallbackActivation.StartSample);
        Assert.Equal(19200, fallbackActivation.EndSampleExclusive);
    }

    [Fact]
    public void BargeInRuntimeOptions_MinDurationFailFastAndMaxCandidateMsNormalization()
    {
        // API Cleanup #6: MinDuration < 1ms and invalid BargeInTuning durations fail fast.
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            BargeInRuntimeOptions.From(new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.Zero }, Format16kMono, identityRequired: false));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            BargeInRuntimeOptions.From(new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.FromMilliseconds(0.6) }, Format16kMono, false));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            BargeInRuntimeOptions.From(new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.FromMilliseconds(-10) }, Format16kMono, false));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            BargeInRuntimeOptions.From(new(), Format16kMono, false, tuning: new BargeInTuning { ActiveNearEndWindowMs = 0 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            BargeInRuntimeOptions.From(new(), Format16kMono, false, tuning: new BargeInTuning { PlaybackMaxCandidateMs = -1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            BargeInRuntimeOptions.From(new(), Format16kMono, false, tuning: new BargeInTuning { ActiveNearEndPreRollMs = -1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            BargeInRuntimeOptions.From(new(), Format16kMono, false, tuning: new BargeInTuning { AcousticPathChangeGuardMs = -1 }));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            BargeInRuntimeOptions.From(
                new(),
                Format16kMono,
                false,
                tuning: new BargeInTuning { RenderAlignment = new RenderAlignmentTuning { MaxTrackedDelayMs = -1 } }));

        BargeInRuntimeOptions defaultRuntime = BargeInRuntimeOptions.From(new(), Format16kMono, identityRequired: false);
        BargeInRuntimeOptions unlimitedCandidate = BargeInRuntimeOptions.From(
            new(),
            Format16kMono,
            identityRequired: false,
            tuning: new BargeInTuning { PlaybackMaxCandidateMs = 0 });
        BargeInRuntimeOptions bounded500 = BargeInRuntimeOptions.From(
            new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.FromMilliseconds(260) },
            Format16kMono,
            identityRequired: false,
            tuning: new BargeInTuning { PlaybackMaxCandidateMs = 500 });

        Assert.Equal(180, defaultRuntime.MinDurationMs);
        Assert.Equal(260, bounded500.MinDurationMs);
        Assert.Equal(19200, defaultRuntime.MaxCandidateAgeSamples);
        Assert.Equal(long.MaxValue, unlimitedCandidate.MaxCandidateAgeSamples);
        Assert.Equal(8000, bounded500.MaxCandidateAgeSamples);

        BargeInDecision decision = CreateInterruptDecision(streamEpoch: 1, startSample: 10240, endSample: 16000);
        var track = new AudioTrack(unlimitedCandidate.ReservoirSamples);
        var timeline = new NearEndTimeline(track);
        var tSeg = new AudioSegment(1, 0, 16000);
        AudioWriteResult tw = track.Write(new float[16000], in tSeg);
        timeline.Observe(in tSeg, tw.TimelineGeneration, hasDiscontinuity: false);
        timeline.BeginCandidate();
        timeline.ExtendCandidate(1, 3200, 16000);

        Assert.True(BargeInCapturePlanner.TryBuildPlan(in decision, timeline, 0, -1, unlimitedCandidate, Format16kMono, out NearEndCapturePlan unlimitedPlan));
        Assert.Equal("main-vad-timeline", unlimitedPlan.Source);
        Assert.Equal(0, unlimitedPlan.StartSample);

        // 1500ms candidate age works with PlaybackMaxCandidateMs=0 + PlaybackRecognitionAudioLimitMs=0,
        // while default 1200ms falls back to main-timeline.
        BargeInRuntimeOptions fullyUnlimited = BargeInRuntimeOptions.From(
            new(),
            Format16kMono,
            identityRequired: false,
            tuning: new BargeInTuning { PlaybackMaxCandidateMs = 0, PlaybackRecognitionAudioLimitMs = 0, ActiveNearEndPreRollMs = 0 });
        var longTrack = new AudioTrack(fullyUnlimited.ReservoirSamples);
        var longTimeline = new NearEndTimeline(longTrack);
        var longSeg = new AudioSegment(1, 0, 24000);
        AudioWriteResult lw = longTrack.Write(new float[24000], in longSeg);
        longTimeline.Observe(in longSeg, lw.TimelineGeneration, hasDiscontinuity: false);
        longTimeline.BeginCandidate();
        longTimeline.ExtendCandidate(1, 0, 24000);
        BargeInDecision longDecision = decision with { StartSample = 18240, FirstAcceptedStartSample = 18240, EndSampleExclusive = 24000 };

        Assert.True(BargeInCapturePlanner.TryBuildPlan(in longDecision, longTimeline, 0, -1, fullyUnlimited, Format16kMono, out NearEndCapturePlan longPlan));
        Assert.Equal("main-vad-timeline", longPlan.Source);
        Assert.Equal(0, longPlan.StartSample);

        Assert.True(BargeInCapturePlanner.TryBuildPlan(
            in longDecision,
            longTimeline,
            0,
            -1,
            defaultRuntime,
            Format16kMono,
            out NearEndCapturePlan defaultLongPlan));
        Assert.Equal("main-timeline", defaultLongPlan.Source);

        Assert.True(BargeInCapturePlanner.TryBuildPlan(in decision, timeline, 0, -1, bounded500, Format16kMono, out NearEndCapturePlan rejectedPlan));
        Assert.Equal("main-timeline", rejectedPlan.Source);

        timeline.RestartCandidate();
        timeline.ExtendCandidate(1, 9600, 16000);
        Assert.True(BargeInCapturePlanner.TryBuildPlan(in decision, timeline, 0, -1, bounded500, Format16kMono, out NearEndCapturePlan acceptedShortPlan));
        Assert.Equal("main-vad-timeline", acceptedShortPlan.Source);
    }

    [Fact]
    public async Task BargeInSessionCoordinator_SameEpochDiscontinuityDuringVadOwnedCapture_ClearsCaptureObservationAndFinalizesOnSilence()
    {
        const int hop = 320;
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(16000 * 35);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var recognition = new RecognitionPipeline(
            assistantContext,
            new ControlledAsrService(),
            new RecordingRecognitionObserver(),
            track,
            logger: NullLogger.Instance);
        var ducker = new FakePlaybackDucker();
        using var detector = new StubPlaybackBargeInDetector();
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions(),
            assistantContext,
            track,
            conversation,
            detector,
            observer,
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            ducker,
            logger: NullLogger.Instance,
            tuning: new BargeInTuning { ActiveNearEndEndSilenceMs = 100, ActiveNearEndAudioDrainTimeoutMs = 100 });

        float[] voiced = Enumerable.Repeat(0.2f, hop).ToArray();
        var seg0 = new AudioSegment(2, 0, hop);
        AudioWriteResult w0 = track.Write(voiced, in seg0);
        _ = coordinator.ObserveRecognitionAudio(in seg0, w0.TimelineGeneration, hasDiscontinuity: false);
        coordinator.ObserveEndpointSpeechStarted(seg0);
        coordinator.ObserveEndpointSpeechSegment(in seg0);

        BargeInDecision confirmDecision = CreateInterruptDecision(streamEpoch: 2, startSample: 0, endSample: hop);
        coordinator.QueueAcousticConfirmation(ownerTurnId: 1, in confirmDecision);
        long operationId = await observer.FirstConfirmed.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(coordinator.TryAcquire(operationId, out NearEndConfirmationLease lease));
        Assert.True(lease.EndpointVadCandidate);

        conversation.CurrentTurnId = 2;
        conversation.IsSpeakingWithoutPendingCandidate = false;
        Assert.True(coordinator.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));
        Assert.True(coordinator.HasActiveCapture);

        // Silent DTD alone must NOT end VAD-owned capture while endpoint VAD is active.
        float[] silence = new float[hop];
        detector.Decision = confirmDecision with { Action = BargeInAction.Continue, AcceptedFrameCount = 0, LatestFrameAccepted = false };
        for (int i = 1; i <= 8; i++)
        {
            long start = i * hop;
            DuplexAudioFrame duplex = CreateDuplexFrame(i + 1, 2, start, silence, silence, silence);
            coordinator.ObserveDuplexAudio(in duplex, false, false, false, out _, out _);
            var seg = new AudioSegment(2, start, start + hop);
            AudioWriteResult written = track.Write(silence, in seg);
            MainAudioObservation obs = coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
            coordinator.AdvanceFromRecognitionAudio(obs);
        }

        Assert.True(coordinator.HasActiveCapture);
        Assert.False(observer.FirstEnded.Task.IsCompleted);

        // Same-epoch discontinuity clears CaptureObserved so subsequent silent duplex frames finalize cleanly.
        long discStart = 12 * hop;
        var discSeg = new AudioSegment(2, discStart, discStart + hop);
        AudioWriteResult wDisc = track.Write(silence, in discSeg, hasDiscontinuity: true);
        MainAudioObservation discObs = coordinator.ObserveRecognitionAudio(in discSeg, wDisc.TimelineGeneration, hasDiscontinuity: true);
        coordinator.AdvanceFromRecognitionAudio(discObs);

        for (int i = 13; i <= 25 && !observer.FirstEnded.Task.IsCompleted; i++)
        {
            long start = i * hop;
            DuplexAudioFrame duplex = CreateDuplexFrame(i + 1, 2, start, silence, silence, silence);
            coordinator.ObserveDuplexAudio(in duplex, false, false, false, out _, out _);
            var seg = new AudioSegment(2, start, start + hop);
            AudioWriteResult written = track.Write(silence, in seg);
            MainAudioObservation obs = coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
            coordinator.AdvanceFromRecognitionAudio(obs);
        }

        long endedTurnId = await observer.FirstEnded.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(2, endedTurnId);
        Assert.False(coordinator.HasActiveCapture);
    }

    [Fact]
    public async Task BargeInSessionCoordinator_VadResetBeforeCommitAndSameEpochPendingDiscontinuity_NeverDeadlocksInListening()
    {
        const int hop = 320;
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(16000 * 35);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var recognition = new RecognitionPipeline(
            assistantContext,
            new ControlledAsrService(),
            new RecordingRecognitionObserver(),
            track,
            logger: NullLogger.Instance);
        var ducker = new FakePlaybackDucker();
        using var detector = new StubPlaybackBargeInDetector();
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions(),
            assistantContext,
            track,
            conversation,
            detector,
            observer,
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            ducker,
            logger: NullLogger.Instance,
            tuning: new BargeInTuning { ActiveNearEndEndSilenceMs = 100, ActiveNearEndAudioDrainTimeoutMs = 100 });

        // Part A: ObserveEndpointVadReset after TryAcquire and before TryCommit clears stale EndpointVadCandidate.
        float[] voiced = Enumerable.Repeat(0.2f, hop).ToArray();
        var seg0 = new AudioSegment(2, 0, hop);
        AudioWriteResult w0 = track.Write(voiced, in seg0);
        _ = coordinator.ObserveRecognitionAudio(in seg0, w0.TimelineGeneration, hasDiscontinuity: false);
        coordinator.ObserveEndpointSpeechStarted(seg0);
        coordinator.ObserveEndpointSpeechSegment(in seg0);

        BargeInDecision decision = CreateInterruptDecision(streamEpoch: 2, startSample: 0, endSample: hop);
        coordinator.QueueAcousticConfirmation(ownerTurnId: 1, in decision);
        long operationId = await observer.FirstConfirmed.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(coordinator.TryAcquire(operationId, out NearEndConfirmationLease lease));
        Assert.True(lease.EndpointVadCandidate);

        coordinator.ObserveEndpointVadReset();

        conversation.CurrentTurnId = 2;
        conversation.IsSpeakingWithoutPendingCandidate = false;
        Assert.True(coordinator.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));

        float[] silence = new float[hop];
        detector.Decision = decision with { Action = BargeInAction.Continue, AcceptedFrameCount = 0, LatestFrameAccepted = false };
        for (int i = 1; i <= 15 && !observer.FirstEnded.Task.IsCompleted; i++)
        {
            long start = i * hop;
            DuplexAudioFrame duplex = CreateDuplexFrame(i + 1, 2, start, silence, silence, silence);
            coordinator.ObserveDuplexAudio(in duplex, false, false, false, out _, out _);
            var seg = new AudioSegment(2, start, start + hop);
            AudioWriteResult written = track.Write(silence, in seg);
            MainAudioObservation obs = coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
            coordinator.AdvanceFromRecognitionAudio(obs);
        }

        Assert.Equal(2, await observer.FirstEnded.Task.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.False(coordinator.HasActiveCapture);

        // Part B: Same-epoch discontinuity during Pending capture clears EndpointVadCandidate & PreferEndpointVadStart.
        var capture = new NearEndCaptureState();
        var pendingPlan = new NearEndCapturePlan(2, 1000, "main-vad-timeline", EndpointVadCandidate: true, PreferEndpointVadStart: true, Ready: false);
        NearEndConfirmationLease pendingLease = lease with { CapturePlan = pendingPlan, EndpointVadCandidate = true };
        var origin = new NearEndCaptureState.SpeechOrigin(2, 1000);
        capture.BeginPending(3, in pendingPlan, in pendingLease, 20, in origin);
        capture.ClearPendingEndpointVad();
        Assert.False(capture.RebasePending(streamEpoch: 2, endSample: 2000));
        Assert.True(capture.TryGetPending(out NearEndCaptureState.PendingCapture updatedPending));
        Assert.False(updatedPending.Plan.EndpointVadCandidate);
        Assert.False(updatedPending.Plan.PreferEndpointVadStart);
        Assert.False(updatedPending.Lease.EndpointVadCandidate);
    }

    [Fact]
    public async Task BargeInSessionCoordinator_DtdBeforeVad_PendingCaptureActivatesOnEndpointSpeechAndFeedsPreRollToAsr()
    {
        var clock = new SteppingTimeProvider();
        var track = new AudioTrack(48_000);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        var asr = new ControlledAsrService();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var recognition = new RecognitionPipeline(assistantContext, asr, new RecordingRecognitionObserver(), track, logger: NullLogger.Instance);
        var ducker = new FakePlaybackDucker();
        using var detector = new StubPlaybackBargeInDetector
        {
            Decision = CreateInterruptDecision(streamEpoch: 1, startSample: 29_600, endSample: 32_000, durationMs: 160),
        };
        var tuning = new BargeInTuning
        {
            PlaybackMaxCandidateMs = 500,
            ActiveNearEndWindowMs = 150,
            ActiveNearEndPreRollMs = 25,
            PlaybackRecognitionAudioLimitMs = 1000,
        };
        var nearEnd = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.FromMilliseconds(100), MinRms = 0.01f, StartupGuard = TimeSpan.Zero },
            assistantContext,
            track,
            conversation,
            detector,
            observer,
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            ducker,
            logger: NullLogger.Instance,
            tuning: tuning);

        float[] pcm = new float[32_000];
        Array.Fill(pcm, 0.11f, 0, 23_600);
        Array.Fill(pcm, 0.44f, 23_600, 2_400);
        Array.Fill(pcm, 0.77f, 26_000, 6_000);
        var fullSeg = new AudioSegment(1, 0, 32_000);
        AudioWriteResult written = track.Write(pcm, in fullSeg);
        _ = nearEnd.ObserveRecognitionAudio(in fullSeg, written.TimelineGeneration, hasDiscontinuity: false);

        // Endpoint VAD announces SpeechStarted without sample location yet -> PreferEndpointVadStart=true when DTD confirms.
        nearEnd.ObserveEndpointSpeechStarted();
        var duplexRange = new CaptureRange(1, 1, 1, 31_680, 32_000, 1);
        CaptureSignalTimeline tl = CaptureSignalTimeline.FromWholeBuffer(in duplexRange, 320);
        var duplexFrame = new DuplexAudioFrame(
            1,
            1,
            16000,
            1,
            320,
            true,
            new float[320],
            pcm.AsMemory(31_680, 320),
            pcm.AsMemory(31_680, 320),
            pcm.AsMemory(31_680, 320),
            1,
            31_680,
            false,
            new DuplexCaptureTimeline(tl, tl, tl));
        nearEnd.ObserveDuplexAudio(in duplexFrame, false, true, false, out _, out _);

        Assert.True(nearEnd.TryAcquire(1, out NearEndConfirmationLease lease));
        Assert.True(lease.CapturePlan.PreferEndpointVadStart);
        Assert.Equal(23_600, lease.CapturePlan.StartSample);

        conversation.CurrentTurnId = 2;
        conversation.IsSpeakingWithoutPendingCandidate = false;
        RecognitionSession session = recognition.OpenSession(2, 2, CancellationToken.None, AudioSegment.Empty, 0, out bool capacityOverflow)!;
        Assert.False(capacityOverflow);
        Assert.True(session.TryAttach("rec-1"));
        Assert.True(session.TryStartFeeding(asr));
        Assert.True(nearEnd.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));
        Assert.True(nearEnd.HasActiveCapture);
        Assert.Empty(asr.GetAllSamples("rec-1"));

        // Endpoint VAD locates speech at [26000..32000) -> activates pending capture and feeds [23600..32000).
        var endpointSpeechSeg = new AudioSegment(1, 26_000, 32_000);
        nearEnd.ObserveEndpointSpeechSegment(in endpointSpeechSeg);
        await asr.WaitForSamplesAsync("rec-1", 8_400, TimeSpan.FromSeconds(5));

        float[] fed = asr.GetAllSamples("rec-1");
        Assert.Equal(8_400, fed.Length);
        Assert.All(fed.Take(2_400), static s => Assert.Equal(0.44f, s));
        Assert.All(fed.Skip(2_400), static s => Assert.Equal(0.77f, s));

        await session.BeginFinishAndDrainAsync(asr, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();
    }

    [Fact]
    public async Task BargeInSessionCoordinator_PendingCaptureTimerExpiry_FinalizesUsingInjectedTimeProvider()
    {
        var clock = new SteppingTimeProvider();
        var track = new AudioTrack(48_000);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var recognition = new RecognitionPipeline(
            assistantContext,
            new ControlledAsrService(),
            new RecordingRecognitionObserver(),
            track,
            logger: NullLogger.Instance);
        var ducker = new FakePlaybackDucker();
        using var detector = new StubPlaybackBargeInDetector
        {
            Decision = CreateInterruptDecision(streamEpoch: 1, startSample: 29_600, endSample: 32_000, durationMs: 160),
        };
        var nearEnd = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.FromMilliseconds(100), MinRms = 0.01f, StartupGuard = TimeSpan.Zero },
            assistantContext,
            track,
            conversation,
            detector,
            observer,
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            ducker,
            logger: NullLogger.Instance,
            tuning: new BargeInTuning { ActiveNearEndAudioDrainTimeoutMs = 200 });

        var seg = new AudioSegment(1, 0, 32_000);
        AudioWriteResult written = track.Write(new float[32_000], in seg);
        _ = nearEnd.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
        nearEnd.ObserveEndpointSpeechStarted();
        nearEnd.QueueAcousticConfirmation(1, detector.Decision);
        Assert.True(nearEnd.TryAcquire(1, out NearEndConfirmationLease lease));

        conversation.CurrentTurnId = 2;
        conversation.IsSpeakingWithoutPendingCandidate = false;
        Assert.True(nearEnd.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));
        Assert.True(nearEnd.HasActiveCapture);

        await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(200));
        long endedTurn = await observer.FirstEnded.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(2, endedTurn);
        Assert.False(nearEnd.HasActiveCapture);
    }

    [Fact]
    public void ThreeTierGate_GreenFastConfirm_AuthorizesShortUtteranceWithoutWaitingForWeSpeaker()
    {
        using var harness = SpeakerConditionedHarness.Create(nearProb: 0.95f, targetProb: 0.88f);

        harness.PushHops(5);

        BargeInDecision decision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.True(decision.HasSpeakerConditioning);
        Assert.Equal(SpeakerConditionedDtdTier.FastConfirm, decision.SpeakerTier);
        Assert.True(decision.TargetConfirmedFrameCount >= 3);

        ActiveNearEndDiagnosticSnapshot diag = harness.Coordinator.GetDiagnosticSnapshot();
        Assert.True(diag.ConfirmationPending, $"Expected Green fast confirm; outcome={diag.LastCandidateOutcome}");
        Assert.NotEmpty(harness.SpeakerVerifier.CancelledCandidates);

        Assert.True(harness.Coordinator.TryAcquire(1, out NearEndConfirmationLease lease));
        Assert.True(lease.IdentityRequired);
        Assert.True(lease.IdentityAuthorized);
        Assert.Equal("owner", lease.SpeakerResult.MatchedUserId);
        Assert.Equal(SpeakerVerificationStatus.Match, lease.SpeakerResult.Status);
        Assert.Equal(SpeakerVerificationReason.SpeakerConditionedDtdFastConfirm, lease.SpeakerResult.Reason);
        Assert.True(lease.SpeakerResult.HighConfidenceMatch);
    }

    [Fact]
    public void ThreeTierGate_YellowSpeculativeDuck_DucksPlaybackAndHandsOffToTier2WeSpeaker()
    {
        using var harness = SpeakerConditionedHarness.Create(nearProb: 0.90f, targetProb: 0.52f);

        harness.PushHops(5);

        BargeInDecision decision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.SpeculativeDuck, decision.SpeakerTier);

        ActiveNearEndDiagnosticSnapshot diag = harness.Coordinator.GetDiagnosticSnapshot();
        Assert.True(diag.CandidateActive);
        Assert.False(diag.CandidateAuthorized);
        Assert.False(diag.ConfirmationPending);
        Assert.True(harness.SpeakerVerifier.EvaluateCallCount > 0);
        Assert.True(harness.Ducker.Gain < 0.99f, $"Expected speculative soft-ducking, got gain={harness.Ducker.Gain:F2}");

        harness.SpeakerVerifier.NextResult = q => CreateOwnerMatch(in q);
        harness.PushHops(1);

        Assert.True(harness.Coordinator.GetDiagnosticSnapshot().ConfirmationPending);
        Assert.True(harness.Coordinator.TryAcquire(1, out NearEndConfirmationLease lease));
        Assert.True(lease.IdentityAuthorized);
        Assert.Equal("owner", lease.SpeakerResult.MatchedUserId);
    }

    [Fact]
    public void ThreeTierGate_YellowSpeculativeDuck_HonorsEnableSpeculativeDuckingFalse()
    {
        using var harness = SpeakerConditionedHarness.Create(nearProb: 0.90f, targetProb: 0.52f, enableSpeculativeDucking: false);

        harness.PushHops(5);

        BargeInDecision decision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.SpeculativeDuck, decision.SpeakerTier);
        Assert.True(harness.Coordinator.GetDiagnosticSnapshot().CandidateActive);
        Assert.Equal(1.0f, harness.Ducker.Gain, precision: 3);
    }

    [Fact]
    public void ThreeTierGate_NeutralTier_DoesNotOverDuckPlayback()
    {
        using var harness = SpeakerConditionedHarness.Create(nearProb: 0.90f, targetProb: 0.30f, enableSpeculativeDucking: true);

        harness.PushHops(12);

        BargeInDecision decision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.Neutral, decision.SpeakerTier);
        Assert.Equal(1.0f, harness.Ducker.Gain, precision: 3);
    }

    [Fact]
    public void ThreeTierGate_RedImpostorReject_SuppressesBargeInAndNeverDucks_ThenAllowsOwnerImmediately()
    {
        using var harness = SpeakerConditionedHarness.Create(nearProb: 0.95f, targetProb: 0.10f);

        harness.PushHops(10);

        BargeInDecision redDecision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.RejectImpostor, redDecision.SpeakerTier);
        Assert.Equal(1.0f, harness.Ducker.Gain, precision: 3);
        Assert.Equal(0, harness.SpeakerVerifier.EvaluateCallCount);
        ActiveNearEndDiagnosticSnapshot redDiag = harness.Coordinator.GetDiagnosticSnapshot();
        Assert.False(redDiag.CandidateActive);
        Assert.False(redDiag.ConfirmationPending);

        harness.Dtd.NextTargetProbability = 0.92f;
        harness.PushHops(5);

        BargeInDecision ownerDecision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.FastConfirm, ownerDecision.SpeakerTier);
        Assert.True(harness.Coordinator.GetDiagnosticSnapshot().ConfirmationPending);
    }

    [Theory]
    [InlineData(1, "RejectImpostor", "Interrupt", true, "SuppressImpostor")]
    [InlineData(2, "RejectImpostor", "Interrupt", false, "Proceed")]
    [InlineData(2, "RejectImpostor", "Continue", true, "Proceed")]
    [InlineData(2, "RejectImpostor", "Continue", false, "SuppressImpostor")]
    [InlineData(1, "Neutral", "Continue", true, "SuppressNeutral")]
    [InlineData(2, "Neutral", "Continue", true, "Proceed")]
    [InlineData(1, "Neutral", "Interrupt", false, "Proceed")]
    public void NearEndTriggerEvaluator_MultiUserRejectImpostorAndNeutral_FollowsExpectedGatePolicy(
        int enrolledUserCount,
        string tierName,
        string actionName,
        bool strongNearEnd,
        string expectedName)
    {
        var tier = Enum.Parse<SpeakerConditionedDtdTier>(tierName);
        var action = Enum.Parse<BargeInAction>(actionName);
        var expected = Enum.Parse<NearEndSpeakerGateAction>(expectedName);
        BargeInDecision decision = CreateInterruptDecision(1, 0, 320) with
        {
            Action = action,
            HasSpeakerConditioning = true,
            SpeakerTier = tier,
        };

        NearEndSpeakerGateAction actual = NearEndTriggerEvaluator.EvaluateSpeakerGate(
            in decision,
            candidateActive: false,
            candidateAuthorized: false,
            strongNearEnd,
            enrolledUserCount);

        Assert.Equal(expected, actual);
    }

    [Theory]
    [InlineData(false, 1.0f)]
    [InlineData(true, 0.30f)]
    public void BargeInSessionCoordinator_SpeakerSpeculativeDucking_DefaultOffAndOptInDucksAndRestoresOnDeny(
        bool enableSpeculativeDucking,
        float expectedPendingGain)
    {
        const int hop = 320;
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(16000 * 35);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var recognition = new RecognitionPipeline(
            assistantContext,
            new ControlledAsrService(),
            new RecordingRecognitionObserver(),
            track,
            logger: NullLogger.Instance);
        var ducker = new FakePlaybackDucker();
        using var detector = new StubPlaybackBargeInDetector();
        using var verifier = new ScriptedSpeakerVerifier(TimeSpan.FromSeconds(2));
        var speakerSession = new SpeakerCandidateSession(verifier, clock);
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero, EnableSpeculativeDucking = enableSpeculativeDucking },
            assistantContext,
            track,
            conversation,
            detector,
            observer,
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            ducker,
            speakerSession: speakerSession,
            logger: NullLogger.Instance,
            tuning: new BargeInTuning { SpeakerSpeculativeDuckGain = 0.30f });

        verifier.NextResult = q => SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        detector.Decision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: hop);
        DuplexAudioFrame frame1 = CreateDuplexFrame(1, 1, 0, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in frame1, false, true, false, out _, out _);
        Assert.Equal(1.0f, ducker.Gain, precision: 4);

        detector.Decision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 2 * hop);
        DuplexAudioFrame frame2 = CreateDuplexFrame(2, 1, hop, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in frame2, false, true, false, out _, out _);
        Assert.Equal(expectedPendingGain, ducker.Gain, precision: 4);

        verifier.NextResult = q => new SpeakerVerificationResult(
            SpeakerVerificationStatus.Mismatch,
            0.2f,
            0.65f,
            q.StreamEpoch,
            q.CandidateStartSample,
            q.CandidateEndSampleExclusive,
            SpeakerVerificationReason.MajorityMismatch,
            1,
            0,
            1);
        detector.Decision = CreateDecision(acceptedFrames: 3, acceptedMs: 60, endSample: 3 * hop);
        DuplexAudioFrame frame3 = CreateDuplexFrame(3, 1, 2 * hop, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in frame3, false, true, false, out _, out _);

        Assert.Equal(1.0f, ducker.Gain, precision: 4);
        Assert.Single(observer.RejectedVerdicts);
        Assert.Equal("command-denied-mismatch", coordinator.GetDiagnosticSnapshot().LastCandidateOutcome);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData("stranger")]
    public void BargeInSessionCoordinator_Bug15_UnverifiedOrUnenrolledMatch_IsRejectedNeverQueuedAndRestoresDucking(string? invalidUserId)
    {
        const int hop = 320;
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(16000 * 35);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var recognition = new RecognitionPipeline(
            assistantContext,
            new ControlledAsrService(),
            new RecordingRecognitionObserver(),
            track,
            logger: NullLogger.Instance);
        var ducker = new FakePlaybackDucker();
        using var detector = new StubPlaybackBargeInDetector();
        using var verifier = new ScriptedSpeakerVerifier(TimeSpan.FromSeconds(2));
        var speakerSession = new SpeakerCandidateSession(verifier, clock);
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero, EnableSpeculativeDucking = true },
            assistantContext,
            track,
            conversation,
            detector,
            observer,
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            ducker,
            speakerSession: speakerSession,
            logger: NullLogger.Instance,
            tuning: new BargeInTuning { SpeakerSpeculativeDuckGain = 0.30f });

        // Write audio to track so a valid timeline exists if confirmation were mistakenly attempted.
        var seg = new AudioSegment(1, 0, hop * 4);
        AudioWriteResult w = track.Write(Enumerable.Repeat(0.2f, hop * 4).ToArray(), in seg);
        _ = coordinator.ObserveRecognitionAudio(in seg, w.TimelineGeneration, hasDiscontinuity: false);

        // Engage speculative ducking over 2 Pending frames.
        verifier.NextResult = q => SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        detector.Decision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: hop);
        DuplexAudioFrame f1 = CreateDuplexFrame(1, 1, 0, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in f1, false, true, false, out _, out _);

        detector.Decision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 2 * hop);
        DuplexAudioFrame f2 = CreateDuplexFrame(2, 1, hop, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in f2, false, true, false, out _, out _);
        Assert.Equal(0.30f, ducker.Gain, precision: 4);

        // BUG-15: Verifier returns Match status WITHOUT a valid MatchedUserId -> MUST reject, restore ducking, and never queue!
        verifier.NextResult = q => new SpeakerVerificationResult(
            SpeakerVerificationStatus.Match,
            0.92f,
            0.65f,
            q.StreamEpoch,
            q.CandidateStartSample,
            q.CandidateEndSampleExclusive,
            SpeakerVerificationReason.HighConfidenceMatch,
            1,
            1,
            1,
            HighConfidenceMatch: true,
            CandidateId: q.CandidateId,
            MatchedUserId: invalidUserId);
        detector.Decision = CreateDecision(acceptedFrames: 3, acceptedMs: 60, endSample: 3 * hop);
        DuplexAudioFrame f3 = CreateDuplexFrame(3, 1, 2 * hop, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in f3, false, true, false, out _, out _);

        Assert.Empty(observer.ConfirmedOperationIds);
        Assert.False(coordinator.GetDiagnosticSnapshot().ConfirmationPending);
        Assert.False(coordinator.GetDiagnosticSnapshot().CandidateActive);
        Assert.Equal("rejected:unverified-identity", coordinator.GetDiagnosticSnapshot().LastCandidateOutcome);
        Assert.Equal(1.0f, ducker.Gain, precision: 4);
        Assert.Single(observer.RejectedVerdicts);
    }

    [Fact]
    public void BargeInSessionCoordinator_Bug15_FailedTryCommitPreservesLeasedSlotForCleanAbort_AndOverflowRestoresDucking()
    {
        const int hop = 320;
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(16000 * 35);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var recognition = new RecognitionPipeline(
            assistantContext,
            new ControlledAsrService(),
            new RecordingRecognitionObserver(),
            track,
            logger: NullLogger.Instance);
        var ducker = new FakePlaybackDucker();
        using var detector = new StubPlaybackBargeInDetector();
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero },
            assistantContext,
            track,
            conversation,
            detector,
            observer,
            new RecognitionPipelineNearEndFeedAdapter(recognition),
            ducker,
            logger: NullLogger.Instance);

        var seg = new AudioSegment(1, 0, hop * 3);
        AudioWriteResult w = track.Write(Enumerable.Repeat(0.2f, hop * 3).ToArray(), in seg);
        _ = coordinator.ObserveRecognitionAudio(in seg, w.TimelineGeneration, hasDiscontinuity: false);

        // Acoustic duck on 2 accepted frames, then Interrupt queues confirmation while ducked at 0.15f.
        detector.Decision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: hop);
        DuplexAudioFrame f1 = CreateDuplexFrame(1, 1, 0, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in f1, false, true, false, out _, out _);

        detector.Decision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 2 * hop);
        DuplexAudioFrame f2 = CreateDuplexFrame(2, 1, hop, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in f2, false, true, false, out _, out _);
        Assert.Equal(BargeInTuning.PlaybackDuckGain, ducker.Gain, precision: 4);

        detector.Decision = CreateInterruptDecision(1, 0, 3 * hop);
        DuplexAudioFrame f3 = CreateDuplexFrame(3, 1, 2 * hop, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in f3, false, true, false, out _, out _);

        Assert.True(coordinator.TryAcquire(1, out NearEndConfirmationLease lease));
        Assert.True(coordinator.GetDiagnosticSnapshot().ConfirmationPending);

        // Failed TryCommit #1 (conversation turnId mismatch) must NOT clear _taken.
        Assert.False(coordinator.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));
        Assert.True(coordinator.GetDiagnosticSnapshot().ConfirmationPending);

        // Failed TryCommit #2 (forged unverified identity lease) must NOT clear _taken.
        conversation.CurrentTurnId = 2;
        NearEndConfirmationLease forgedUnverified = lease with { IdentityRequired = true, IdentityAuthorized = false };
        Assert.False(coordinator.TryCommit(in forgedUnverified, newTurnId: 2, expectedInterruptedTurnId: 1));
        Assert.True(coordinator.GetDiagnosticSnapshot().ConfirmationPending);

        // Clean Abort on the preserved leased slot restores ducking and clears _taken.
        coordinator.Abort(in lease);
        Assert.False(coordinator.GetDiagnosticSnapshot().ConfirmationPending);
        Assert.Equal(1.0f, ducker.Gain, precision: 4);

        // Also verify observer queue overflow rolls back pending confirmation and restores ducking.
        conversation.CurrentTurnId = 1;
        observer.AdmitConfirmations = false;
        var seg2 = new AudioSegment(1, 3 * hop, 6 * hop);
        AudioWriteResult w2 = track.Write(Enumerable.Repeat(0.2f, hop * 3).ToArray(), in seg2);
        _ = coordinator.ObserveRecognitionAudio(in seg2, w2.TimelineGeneration, hasDiscontinuity: false);

        detector.Decision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: 4 * hop);
        DuplexAudioFrame f4 = CreateDuplexFrame(4, 1, 3 * hop, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in f4, false, true, false, out _, out _);

        detector.Decision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 5 * hop);
        DuplexAudioFrame f5 = CreateDuplexFrame(5, 1, 4 * hop, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in f5, false, true, false, out _, out _);
        Assert.Equal(BargeInTuning.PlaybackDuckGain, ducker.Gain, precision: 4);

        detector.Decision = CreateInterruptDecision(1, 3 * hop, 6 * hop);
        DuplexAudioFrame f6 = CreateDuplexFrame(6, 1, 5 * hop, new float[hop], new float[hop], new float[hop]);
        coordinator.ObserveDuplexAudio(in f6, false, true, false, out _, out _);
        Assert.False(coordinator.GetDiagnosticSnapshot().ConfirmationPending);
        Assert.Equal("failed:confirmation-overflow", coordinator.GetDiagnosticSnapshot().LastCandidateOutcome);
        Assert.Equal(1.0f, ducker.Gain, precision: 4);
    }

    [Fact]
    public void BargeInSessionCoordinator_ApplyActiveSpeakerConditioning_SwitchClearAndFatalFaultConvergesOnce()
    {
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(16000);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        using var detector = new StubPlaybackBargeInDetector { SupportsSpeakerConditioning = true };
        var observer = new RecordingBargeInSessionObserver();
        using var stopSignal = new AssistantStopSignal();
        var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
        var lookup = new MapSpeakerConditioningLookup(new Dictionary<string, float[]>(StringComparer.Ordinal)
        {
            ["alice"] = [1f, 0f, 0f, 0f],
            ["bob"] = [0f, 1f, 0f, 0f],
        });
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero },
            assistantContext,
            track,
            conversation,
            detector,
            observer,
            new RejectingRecognitionFeed(),
            new FakePlaybackDucker(),
            conditioningLookup: lookup,
            logger: NullLogger.Instance);

        // First set for alice -> atomic ApplySpeakerConditioning (ResetSpeaker + Set + ResetDecision).
        coordinator.ApplyActiveSpeakerConditioning("alice");
        Assert.Equal(1, detector.SetSpeakerCount);
        Assert.Equal(1, detector.ResetSpeakerCount);
        Assert.Equal(1, detector.ResetDecisionCount);
        Assert.Equal([1f, 0f, 0f, 0f], detector.LastSpeakerEmbedding!);

        // Same user alice again -> skips redundant SetSpeakerEmbedding, still resets speaker + decision state.
        coordinator.ApplyActiveSpeakerConditioning("alice");
        Assert.Equal(1, detector.SetSpeakerCount);
        Assert.Equal(2, detector.ResetSpeakerCount);
        Assert.Equal(2, detector.ResetDecisionCount);

        // Switch to bob -> sets bob embedding.
        coordinator.ApplyActiveSpeakerConditioning("bob");
        Assert.Equal(2, detector.SetSpeakerCount);
        Assert.Equal([0f, 1f, 0f, 0f], detector.LastSpeakerEmbedding!);

        // Clear on null/unknown -> ClearSpeakerConditioning (Clear + ResetSpeaker + ResetDecision).
        coordinator.ApplyActiveSpeakerConditioning(null);
        Assert.Equal(1, detector.ClearSpeakerCount);
        Assert.Null(detector.LastSpeakerEmbedding);

        // Fatal fault converges exactly once with VBX-CTRL-006.
        detector.ThrowOnSetSpeakerEmbedding = new InvalidOperationException("onnx-boom");
        coordinator.ApplyActiveSpeakerConditioning("alice");
        coordinator.ApplyActiveSpeakerConditioning("bob");

        Assert.IsType<InvalidOperationException>(coordinator.FatalDetectorFault);
        AssistantFailure failure = Assert.Single(observer.Faults);
        Assert.Equal("VBX-CTRL-006", failure.Code);
        Assert.Equal("render-aware-dtd", failure.Component);

        // ObjectDisposedException during stopping is ignored without reporting a new fault.
        using var stoppingSignal = new AssistantStopSignal();
        stoppingSignal.SignalStop();
        var observer2 = new RecordingBargeInSessionObserver();
        using var disposedDetector = new StubPlaybackBargeInDetector { ThrowOnResetDecision = new ObjectDisposedException("dtd") };
        var stoppingCoordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero },
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stoppingSignal),
            track,
            conversation,
            disposedDetector,
            observer2,
            new RejectingRecognitionFeed(),
            new FakePlaybackDucker(),
            logger: NullLogger.Instance);
        stoppingCoordinator.ResetDetectorDecisionState();
        Assert.Null(stoppingCoordinator.FatalDetectorFault);
        Assert.Empty(observer2.Faults);
    }

    [Fact]
    public void BargeInSessionCoordinator_Bug15_MultiUserFastConfirmWithoutCurrentUserId_NeverForgesSingleUserFallback()
    {
        using var harness = SpeakerConditionedHarness.Create(
            nearProb: 0.95f,
            targetProb: 0.90f,
            currentUserId: null,
            enrolledUsers: [new AssistantUserProfile("alice", "Alice"), new AssistantUserProfile("bob", "Bob")]);

        harness.PushHops(5);

        Assert.False(harness.Coordinator.GetDiagnosticSnapshot().ConfirmationPending);
        Assert.True(harness.SpeakerVerifier.EvaluateCallCount > 0, "Multi-user FastConfirm with null CurrentUserId must fall back to Tier 2 streaming.");
    }

    [Fact]
    public void BargeInSessionCoordinator_DataPlaneFaultObserver_InvokedStrictlyOutsideFeedGateAllowsCrossThreadFeedWithoutDeadlock()
    {
        const int hop = 320;
        var clock = new ManualTimeProvider();
        var track = new AudioTrack(16000);
        var conversation = new MutableNearEndConversationState { CurrentTurnId = 1, IsSpeakingWithoutPendingCandidate = true };
        BargeInSessionCoordinator? coordinatorRef = null;
        bool crossThreadFeedAcquiredGate = false;
        bool reenteredStop = false;
        var observer = new ReentrantFaultObserver(() =>
        {
            if (coordinatorRef is null)
                return;

            // Spawn a separate thread that acquires _feedGate via AdvanceFromRecognitionAudio;
            // if ReportDataPlaneFault were called while holding _feedGate, this would deadlock even in Release builds!
            Task crossThreadCheck = Task.Run(() =>
            {
                coordinatorRef.AdvanceFromRecognitionAudio(new MainAudioObservation(1, 1, 1, 2 * hop, 3 * hop, HasDiscontinuity: false));
                crossThreadFeedAcquiredGate = true;
            });
            Assert.True(crossThreadCheck.Wait(TimeSpan.FromSeconds(5)), "Cross-thread _feedGate acquisition deadlocked inside NotifyDataPlaneFault.");
            reenteredStop = coordinatorRef.StopCapture(turnId: 2, startCooldown: true);
        });
        var ducker = new FakePlaybackDucker();
        using var stopSignal = new AssistantStopSignal();
        using var detector = new StubPlaybackBargeInDetector();
        var coordinator = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero },
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal),
            track,
            conversation,
            detector,
            observer,
            new RejectingRecognitionFeed(),
            ducker,
            logger: NullLogger.Instance);
        coordinatorRef = coordinator;

        var seg0 = new AudioSegment(1, 0, hop);
        AudioWriteResult w0 = track.Write(Enumerable.Repeat(0.2f, hop).ToArray(), in seg0);
        _ = coordinator.ObserveRecognitionAudio(in seg0, w0.TimelineGeneration, hasDiscontinuity: false);
        coordinator.QueueAcousticConfirmation(1, CreateInterruptDecision(1, 0, hop));
        Assert.True(coordinator.TryAcquire(1, out NearEndConfirmationLease lease));

        conversation.CurrentTurnId = 2;
        conversation.IsSpeakingWithoutPendingCandidate = false;
        Assert.True(coordinator.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));

        var seg1 = new AudioSegment(1, hop, 2 * hop);
        AudioWriteResult w1 = track.Write(Enumerable.Repeat(0.2f, hop).ToArray(), in seg1);
        MainAudioObservation obs1 = coordinator.ObserveRecognitionAudio(in seg1, w1.TimelineGeneration, hasDiscontinuity: false);
        coordinator.AdvanceFromRecognitionAudio(obs1);

        Assert.Single(observer.Faults);
        Assert.Equal("VBX-CTRL-018", observer.Faults[0].Code);
        Assert.True(crossThreadFeedAcquiredGate);
        Assert.True(reenteredStop);
        Assert.False(coordinator.HasActiveCapture);
    }

    [Fact]
    public void BargeInDecisionJournal_ValidatesFormatAndRecordsDiagnostics()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new BargeInDecisionJournal(100, 0.01f, default, NullLogger.Instance));

        var logger = new RecordingLogger();
        var journal = new BargeInDecisionJournal(100, 0.01f, Format16kMono, logger);
        var diagnostics = new BargeInDecisionDiagnostics(10, 9, 1, 0, 180, 180, 180, 180, 0.2, 0.03, 0.03, 0.03, "ok");
        journal.RecordConfirmed(1, in diagnostics);
        journal.LogDiscardedListeningCandidate(2, 320, 0.005f);
        journal.RecordDiscardedPlaybackCandidate(3, 640, 0.02f, AssistantState.Speaking);

        Assert.Equal(3, logger.Entries.Count);
        Assert.Contains("turnId=1", logger.Entries[0].Message, StringComparison.Ordinal);
        Assert.Contains("acceptedMs=180", logger.Entries[0].Message, StringComparison.Ordinal);
        Assert.Contains("turnId=2", logger.Entries[1].Message, StringComparison.Ordinal);
        Assert.Contains("20ms", logger.Entries[1].Message, StringComparison.Ordinal);
        Assert.Contains("turnId=3", logger.Entries[2].Message, StringComparison.Ordinal);
        Assert.Contains("40ms", logger.Entries[2].Message, StringComparison.Ordinal);
    }

    private static BargeInDecision CreateDecision(int acceptedFrames, double acceptedMs, long endSample)
        => new(
            BargeInAction.Continue,
            acceptedFrames,
            acceptedFrames,
            0,
            0,
            acceptedMs,
            acceptedMs,
            180,
            acceptedMs,
            acceptedMs,
            0.2,
            0.03,
            0.03,
            0.03,
            "accepted",
            StreamEpoch: 1,
            StartSample: 0,
            EndSampleExclusive: endSample,
            HasDiscontinuity: false,
            LatestFrameAccepted: true);

    private static BargeInDecision CreateInterruptDecision(long streamEpoch, long startSample, long endSample, double durationMs = 360)
        => new BargeInDecision(
            BargeInAction.Interrupt,
            18,
            18,
            0,
            0,
            durationMs,
            durationMs,
            180,
            durationMs,
            durationMs,
            0.2,
            0.03,
            0.03,
            0.03,
            "confirmed",
            StreamEpoch: streamEpoch,
            StartSample: startSample,
            EndSampleExclusive: endSample,
            HasDiscontinuity: false,
            LatestFrameAccepted: true) with
        {
            FirstAcceptedStartSample = startSample,
        };

    private static DuplexAudioFrame CreateDuplexFrame(
        long seq,
        long streamEpoch,
        long startSample,
        float[] render,
        float[] mic,
        float[] afterAec,
        float playbackGain = 1.0f)
        => new(
            SequenceNumber: seq,
            TimestampTicks: seq * TimeSpan.TicksPerMillisecond * 20,
            SampleRate: 16000,
            Channels: 1,
            FrameCount: (uint)mic.Length,
            CaptureProcessed: true,
            RenderReference: render,
            CaptureRaw: mic,
            CaptureBeforeAec: mic,
            CaptureAfterAec: afterAec,
            StreamEpoch: streamEpoch,
            StartSample: startSample,
            PlaybackGain: playbackGain);

    private static SpeakerVerificationResult CreateOwnerMatch(in SpeakerEvidenceQuery query)
        => new(
            SpeakerVerificationStatus.Match,
            0.90f,
            0.65f,
            query.StreamEpoch,
            query.CandidateStartSample,
            query.CandidateEndSampleExclusive,
            SpeakerVerificationReason.HighConfidenceMatch,
            ObservedWindows: 1,
            MatchedWindows: 1,
            RequiredMatches: 1,
            HighConfidenceMatch: true,
            CandidateId: query.CandidateId,
            MatchedUserId: "owner");

    private static float[] CreateTone(int samples, float amplitude, float frequencyHz)
    {
        var data = new float[samples];
        for (int i = 0; i < samples; i++)
            data[i] = amplitude * MathF.Sin(2f * MathF.PI * frequencyHz * i / 16000f);
        return data;
    }

    private static async IAsyncEnumerable<SpeakableTextDelta> HoldOpenAsync(
        TaskCompletionSource started,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        started.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
        yield break;
    }

    private sealed class SpeakerConditionedHarness : IDisposable
    {
        private readonly AudioTrack _track;
        private readonly AssistantStopSignal _stopSignal;
        private readonly SpeakerCandidateSession _speakerSession;
        private readonly ManualTimeProvider _clock;
        private long _hopIndex;

        public DeterministicDtdService Dtd { get; }
        public RenderAwarePlaybackBargeInDetector Detector { get; }
        public ScriptedSpeakerVerifier SpeakerVerifier { get; }
        public BargeInSessionCoordinator Coordinator { get; }
        public FakePlaybackDucker Ducker { get; }

        private SpeakerConditionedHarness(
            DeterministicDtdService dtd,
            RenderAwarePlaybackBargeInDetector detector,
            ScriptedSpeakerVerifier speakerVerifier,
            SpeakerCandidateSession speakerSession,
            BargeInSessionCoordinator coordinator,
            FakePlaybackDucker ducker,
            AudioTrack track,
            AssistantStopSignal stopSignal,
            ManualTimeProvider clock)
        {
            Dtd = dtd;
            Detector = detector;
            SpeakerVerifier = speakerVerifier;
            _speakerSession = speakerSession;
            Coordinator = coordinator;
            Ducker = ducker;
            _track = track;
            _stopSignal = stopSignal;
            _clock = clock;
        }

        public static SpeakerConditionedHarness Create(
            float nearProb,
            float targetProb,
            bool enableSpeculativeDucking = true,
            string? currentUserId = "owner",
            IReadOnlyList<AssistantUserProfile>? enrolledUsers = null)
        {
            var clock = new ManualTimeProvider();
            var dtd = new DeterministicDtdService(nearEnd: nearProb >= 0.55f, probability: nearProb, supportsSpeakerConditioning: true)
            {
                NextTargetProbability = targetProb,
                SkipFirstFrame = true,
            };
            var options = new VoiceAssistantBargeInOptions
            {
                MinDuration = TimeSpan.FromMilliseconds(180),
                MinRms = 0.03f,
                StartupGuard = TimeSpan.Zero,
                EnableSpeculativeDucking = enableSpeculativeDucking,
            };
            var tuning = new BargeInTuning
            {
                SpeakerSpeculativeDuckGain = 0.30f,
                EnableLinearAecFrontend = false,
            };
            var detector = new RenderAwarePlaybackBargeInDetector(options, dtd, clock, tuning: tuning);
            detector.ApplySpeakerConditioning(new float[256]);

            var track = new AudioTrack(16000 * 35);
            var conversation = new MutableNearEndConversationState
            {
                CurrentTurnId = 1,
                CurrentUserId = currentUserId,
                IsSpeakingWithoutPendingCandidate = true,
            };
            var observer = new RecordingBargeInSessionObserver();
            var stopSignal = new AssistantStopSignal();
            var assistantContext = TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono, stopSignal: stopSignal);
            var recognition = new RecognitionPipeline(
                assistantContext,
                new ControlledAsrService(),
                new RecordingRecognitionObserver(),
                track,
                logger: NullLogger.Instance);
            var ducker = new FakePlaybackDucker { OwnerTurnId = 1, IsActive = true, Gain = 1.0f };
            var verifier = new ScriptedSpeakerVerifier(TimeSpan.FromSeconds(2));
            if (enrolledUsers is not null)
                verifier.EnrolledUsers = enrolledUsers;
            var speakerSession = new SpeakerCandidateSession(verifier, clock);
            var coordinator = BargeInSessionCoordinator.Create(
                options,
                assistantContext,
                track,
                conversation,
                detector,
                observer,
                new RecognitionPipelineNearEndFeedAdapter(recognition),
                ducker,
                speakerSession: speakerSession,
                logger: NullLogger.Instance,
                tuning: tuning);

            return new SpeakerConditionedHarness(dtd, detector, verifier, speakerSession, coordinator, ducker, track, stopSignal, clock);
        }

        public void PushHops(int count)
        {
            const int hop = 320;
            float[] render = CreateTone(hop, 0.12f, 300f);
            float[] near = CreateTone(hop, 0.25f, 820f);
            var mic = new float[hop];
            for (int i = 0; i < hop; i++)
                mic[i] = 0.4f * render[i] + near[i];

            for (int k = 0; k < count; k++)
            {
                long idx = _hopIndex++;
                long start = idx * hop;
                long ticks = _clock.GetTimestamp();
                _clock.Advance(TimeSpan.FromMilliseconds(20));

                var range = new CaptureRange(1, idx + 1, idx + 1, start, start + hop, ticks);
                var timeline = new CaptureSignalTimeline(range, 0, hop);
                var seg = AudioSegment.From(in range);
                AudioWriteResult written = _track.Write(near, in seg);
                Coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);

                var duplex = new DuplexAudioFrame(
                    idx + 1,
                    ticks,
                    16000,
                    1,
                    hop,
                    true,
                    render,
                    mic,
                    mic,
                    near,
                    1,
                    start,
                    false,
                    new DuplexCaptureTimeline(timeline, timeline, timeline),
                    PlaybackGain: Ducker.Gain);
                DtdProcessBatch batch = Detector.Push(
                    in duplex,
                    new RenderDelayHint(0, ticks, IsStable: true),
                    decisionEnabled: true,
                    echoLearningEnabled: true,
                    qualityObservationEnabled: true);
                Coordinator.ObserveDuplexAudio(
                    in duplex,
                    playbackStartupGuardActive: false,
                    latestNearEndSpeech: batch.IsNearEndSpeech,
                    acousticPathChangeGuardActive: batch.AcousticPathChangeGuardActive,
                    out _,
                    out _);
            }
        }

        public void Dispose()
        {
            _speakerSession.Reset();
            SpeakerVerifier.Dispose();
            Detector.Dispose();
            _stopSignal.Dispose();
        }
    }

    private sealed class RejectingRecognitionFeed : Capabilities.BargeIn.Session.Contracts.INearEndRecognitionFeed
    {
        public bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration) => false;
        public bool HasAttachedSession(long turnId) => true;
        public void ResetAudio(long turnId) { }
    }

    private sealed class ReentrantFaultObserver(Action onFault) : Capabilities.BargeIn.Session.Contracts.IBargeInSessionObserver
    {
        private long _nextOp;
        public List<AssistantFailure> Faults { get; } = [];
        public long NextOperationId() => Interlocked.Increment(ref _nextOp);
        public bool TrySubmitBargeInConfirmed(long operationId) => true;
        public void NotifyNearEndSpeechEnded(long turnId, TimeSpan speechDuration) { }
        public void NotifySpeakerRejected(in SpeakerVerificationResult verdict) { }
        public void NotifyDataPlaneFault(AssistantFailure failure)
        {
            Faults.Add(failure);
            onFault();
        }
    }
}
