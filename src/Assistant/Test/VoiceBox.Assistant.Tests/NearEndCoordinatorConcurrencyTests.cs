using Microsoft.Extensions.Logging.Abstractions;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Realtime.Buffering;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Pipelines;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class NearEndCoordinatorConcurrencyTests
{
    [Fact]
    public async Task PlaybackDuckingExecutor_StaleRestoreNeverOverwritesNewDuck_AndIndependentOwnersStayIsolated()
    {
        // Acceptance gate §6.3 #10: stale restore must NEVER overwrite a newer duck for the same
        // owner under concurrent reordering, and different owners maintain independent sequences.
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var startupGuard = new PlaybackStartupGuard();
        using var playback = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            frontend.Output,
            startupGuard,
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.Zero },
            16000,
            1);
        using var runCts = new CancellationTokenSource();
        _ = playback.Start(runCts.Token);

        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle turn1 = await playback.EnqueueAsync(ownerTurnId: 1, HoldOpenAsync(started), CancellationToken.None);
        await started.Task.WaitAsync(TimeSpan.FromSeconds(5));

        var executor = new PlaybackDuckingExecutor(playback);

        // Duck seq=1 -> Restore seq=2 -> new Duck seq=3.
        Assert.True(executor.ExecuteDuck(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Duck, Sequence: 1, OwnerTurnId: 1, Gain: 0.25f, OriginalGain: 1.0f)));
        Assert.Equal(0.25f, play.Gain);

        executor.ExecuteRestore(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Restore, Sequence: 2, OwnerTurnId: 1, Gain: 0f, OriginalGain: 0f));
        Assert.Equal(1.0f, play.Gain);

        Assert.True(executor.ExecuteDuck(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Duck, Sequence: 3, OwnerTurnId: 1, Gain: 0.2f, OriginalGain: 1.0f)));
        Assert.Equal(0.2f, play.Gain);

        // Stale Restore(seq=2) arriving late MUST be dropped and never overwrite Duck(seq=3)!
        executor.ExecuteRestore(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Restore, Sequence: 2, OwnerTurnId: 1, Gain: 0f, OriginalGain: 0f));
        Assert.Equal(0.2f, play.Gain);

        // Even an older Duck(seq=1) cannot downgrade/alter Duck(seq=3).
        Assert.True(executor.ExecuteDuck(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Duck, Sequence: 1, OwnerTurnId: 1, Gain: 0.5f, OriginalGain: 1.0f)));
        Assert.Equal(0.2f, play.Gain);

        // Newer Restore(seq=4) succeeds cleanly.
        executor.ExecuteRestore(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Restore, Sequence: 4, OwnerTurnId: 1, Gain: 0f, OriginalGain: 0f));
        Assert.Equal(1.0f, play.Gain);

        // Stop Turn 1, start Turn 2, and verify Turn 2 starts fresh (seq=1 is NOT blocked by Turn 1's seq=4).
        Assert.True(playback.StopOwnedPlayback(1));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn1.Completion);

        var started2 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle turn2 = await playback.EnqueueAsync(ownerTurnId: 2, HoldOpenAsync(started2), CancellationToken.None);
        await started2.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.True(executor.ExecuteDuck(new PlaybackDuckingPolicy.Command(PlaybackDuckingPolicy.Kind.Duck, Sequence: 1, OwnerTurnId: 2, Gain: 0.3f, OriginalGain: 1.0f)));
        Assert.Equal(0.3f, play.Gain);

        Assert.True(playback.StopOwnedPlayback(2));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn2.Completion);
    }

    [Fact]
    public void NearEndCoordinator_DiscontinuityAndEpochChange_InvalidatesTimelineConsistently_AndCooldownUsesInjectedTimeProvider()
    {
        // Acceptance gate §6.3 #10 + Bug #9a: HasDiscontinuity / StreamEpoch changes atomically
        // advance Generation and invalidate prior endpoint candidates, and cooldown strictly uses
        // the injected TimeProvider (no Environment.TickCount64 wall-clock bypass).
        var fakeClock = new SteppingTimeProvider();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        var stateStore = new TurnStateStore();
        var track = new AudioTrack(16000 * 35);
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(track, 100, 0.01f, 16000, 1),
            new BargeInConfirmationSettings(100, 0.01f),
            null,
            stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        using var mailbox = new ControlMailbox();
        using var lifecycle = new AssistantLifecycle();
        var recognition = new RecognitionPipeline(new FakeAsrService(), mailbox, track, NullLogger.Instance);
        using var playback = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            frontend.Output,
            new PlaybackStartupGuard(fakeClock),
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.Zero },
            16000,
            1);
        using var detector = new StubPlaybackBargeInDetector();

        var bargeInOptions = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning { ActiveNearEndCooldownMs = 300 };
        NearEndCoordinator coordinator = NearEndCoordinator.Create(
            bargeInOptions,
            track,
            conversation,
            detector,
            audioFormat,
            mailbox,
            recognition,
            playback,
            lifecycle,
            NullLogger.Instance,
            timeProvider: fakeClock,
            tuning: bargeInTuning);

        // 1. Ingest continuous epoch-1 frame and open an endpoint VAD candidate.
        float[] chunk1 = [0.11f, 0.22f, 0.33f, 0.44f];
        var seg1 = new AudioSegment(1, 0, 4);
        AudioWriteResult w1 = track.Write(chunk1, in seg1);
        MainAudioObservation obs1 = coordinator.ObserveRecognitionAudio(in seg1, w1.TimelineGeneration, hasDiscontinuity: false);
        coordinator.ObserveEndpointSpeechStarted(seg1);
        Assert.True(coordinator.GetProcessingState().HasPendingCandidate);

        // 2. Discontinuity + StreamEpoch change (1 -> 2) must advance Generation and clear endpoint candidate.
        float[] chunk2 = [0.55f, 0.66f, 0.77f, 0.88f];
        var seg2 = new AudioSegment(2, 0, 4);
        AudioWriteResult w2 = track.Write(chunk2, in seg2, hasDiscontinuity: true);
        MainAudioObservation obs2 = coordinator.ObserveRecognitionAudio(in seg2, w2.TimelineGeneration, hasDiscontinuity: true);

        Assert.True(obs2.HasDiscontinuity);
        Assert.Equal(2, obs2.StreamEpoch);
        Assert.True(obs2.Generation > obs1.Generation);
        Assert.False(coordinator.GetProcessingState().HasPendingCandidate);

        // Verify AudioTrack bounds shifted cleanly to epoch 2 and old epoch 1 audio is no longer readable.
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

        // 3. Bug #9a verification: cooldown strictly obeys fakeClock without wall-clock sleep.
        Assert.False(coordinator.IsInCooldown());
        coordinator.StartCooldown();
        Assert.True(coordinator.IsInCooldown());

        fakeClock.Advance(TimeSpan.FromMilliseconds(299));
        Assert.True(coordinator.IsInCooldown());

        fakeClock.Advance(TimeSpan.FromMilliseconds(1));
        Assert.False(coordinator.IsInCooldown());
    }

    [Fact]
    public void NearEndCaptureState_StreamEpochChangeAndBackwardDiscontinuity_RebasesWithoutStallingDirectFeed()
    {
        var capture = new Modules.BargeIn.State.NearEndCaptureState();
        var origin = new Modules.BargeIn.State.NearEndCaptureState.SpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 48000);
        capture.Start(turnId: 5, streamEpoch: 1, firstFeedSample: 48000, speechDurationMs: 200, preRollSource: "main", preRollSamples: 1600, in origin);

        // Epoch 1 -> Epoch 2 discontinuity resets sample coordinate back to [0, 320).
        capture.RebaseDirectFeedOnDiscontinuity(streamEpoch: 2, endSample: 320);
        Assert.Equal(320, capture.DirectFeedNextSample);

        var nextObs = new MainAudioObservation(Generation: 2, TrackGeneration: 2, StreamEpoch: 2, StartSample: 320, EndSample: 640, HasDiscontinuity: false);
        Modules.BargeIn.State.NearEndCaptureState.FeedDecision decision = capture.ReserveFeed(in nextObs, currentGeneration: 2, currentStreamEpoch: 2);
        Assert.True(decision.Handled);
        Assert.True(decision.Reservation.IsValid);
        Assert.Equal(2, decision.Reservation.StreamEpoch);
        Assert.Equal(320, decision.Reservation.StartSample);
        Assert.Equal(640, decision.Reservation.EndSampleExclusive);
        Assert.Equal(640, capture.DirectFeedNextSample);

        // A late failed Epoch 1 completion must NOT roll back Epoch 2's watermark.
        var staleEpoch1 = new Modules.BargeIn.State.NearEndCaptureState.FeedReservation(TurnId: 5, StreamEpoch: 1, StartSample: 320, EndSampleExclusive: 640);
        capture.CompleteFeed(turnId: 5, in staleEpoch1, failed: true);
        Assert.Equal(640, capture.DirectFeedNextSample);
    }

    [Fact]
    public void NearEndCaptureState_Draining_StreamEpochChangeWithLowerSampleForcesEndDrain()
    {
        var capture = new Modules.BargeIn.State.NearEndCaptureState();
        var origin = new Modules.BargeIn.State.NearEndCaptureState.SpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 48000);
        capture.Start(turnId: 7, streamEpoch: 1, firstFeedSample: 48000, speechDurationMs: 200, preRollSource: "main", preRollSamples: 1600, in origin);
        capture.BeginDrain(streamEpoch: 1, endSampleExclusive: 56000, hasDiscontinuity: false, timeoutSamples: 16000);

        // Epoch 2 starts from sample 0, which is strictly below Epoch 1's _nextSample (48000).
        // ReserveFeed must still detect stream-epoch-changed and force finalization rather than returning early.
        var epoch2Obs = new MainAudioObservation(Generation: 2, TrackGeneration: 2, StreamEpoch: 2, StartSample: 0, EndSample: 320, HasDiscontinuity: false);
        Modules.BargeIn.State.NearEndCaptureState.FeedDecision decision = capture.ReserveFeed(in epoch2Obs, currentGeneration: 2, currentStreamEpoch: 2);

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
        var capture = new Modules.BargeIn.State.NearEndCaptureState();
        var origin = new Modules.BargeIn.State.NearEndCaptureState.SpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 48000);
        capture.Start(turnId: 8, streamEpoch: 1, firstFeedSample: 48000, speechDurationMs: 200, preRollSource: "main", preRollSamples: 1600, in origin);

        // Duplex switched to Epoch 2 and triggers drain at sample 640 while feed watermark is still Epoch 1 @ 48000.
        capture.BeginDrain(streamEpoch: 2, endSampleExclusive: 640, hasDiscontinuity: false, timeoutSamples: 16000);
        Assert.False(capture.TryClaimEndFinalization(out _, out _));

        // When Epoch 2 main audio arrives, ReserveFeed rebases watermark to Epoch 2 and feeds [0, 640).
        var obs = new MainAudioObservation(Generation: 2, TrackGeneration: 2, StreamEpoch: 2, StartSample: 0, EndSample: 640, HasDiscontinuity: false);
        Modules.BargeIn.State.NearEndCaptureState.FeedDecision decision = capture.ReserveFeed(in obs, currentGeneration: 2, currentStreamEpoch: 2);
        Assert.True(decision.Handled);
        Assert.True(decision.Reservation.IsValid);
        Assert.Equal(2, decision.Reservation.StreamEpoch);
        Assert.Equal(0, decision.Reservation.StartSample);
        Assert.Equal(640, decision.Reservation.EndSampleExclusive);

        capture.CompleteFeed(turnId: 8, decision.Reservation, failed: false);
        Assert.True(capture.TryClaimEndFinalization(out _, out Modules.BargeIn.State.NearEndCaptureState.DrainOutcome outcome));
        Assert.Equal("aligned", outcome.Reason);
        Assert.Equal(640, outcome.FedThroughSample);
        Assert.Equal(0, outcome.MissingSamples);
    }

    [Fact]
    public void NearEndCaptureState_RebasePending_ClearsStaleEndpointVadFlags()
    {
        var capture = new Modules.BargeIn.State.NearEndCaptureState();
        var plan = new NearEndCapturePlan(
            StreamEpoch: 1,
            StartSample: 48000,
            Source: "main-vad-timeline",
            EndpointVadCandidate: true,
            PreferEndpointVadStart: true,
            Ready: false);
        var lease = new NearEndConfirmationLease(
            OperationId: 1,
            CandidateId: default,
            OwnerTurnId: 1,
            CapturePlan: plan,
            Selection: ActiveNearEndPreRollSelection.Empty("main-vad-timeline"),
            InitialSegment: AudioSegment.Empty,
            InitialTrackGeneration: 0,
            Decision: default,
            EndpointVadCandidate: true,
            IdentityRequired: false,
            IdentityAuthorized: false,
            SpeakerResult: default);
        var origin = new Modules.BargeIn.State.NearEndCaptureState.SpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 48000);

        capture.BeginPending(turnId: 9, in plan, in lease, speechDurationMs: 200, in origin);
        Assert.True(capture.RebasePending(streamEpoch: 2, endSample: 320));
        Assert.True(capture.TryGetPending(out Modules.BargeIn.State.NearEndCaptureState.PendingCapture rebased));
        Assert.Equal(2, rebased.Plan.StreamEpoch);
        Assert.Equal(320, rebased.Plan.StartSample);
        Assert.False(rebased.Plan.EndpointVadCandidate);
        Assert.False(rebased.Plan.PreferEndpointVadStart);
    }

    [Fact]
    public void NearEndCaptureState_PlaybackRecognitionAudioLimitMs_CapsPreConfirmationAcrossAllPathsWithoutTruncatingPostConfirmationAudio()
    {
        var audioFormat = new AssistantAudioFormat(new AudioRecordInputAdapter(new FakeAudioRecordService()), 16000, 1);
        var cappedTuning = new BargeInTuning
        {
            PlaybackRecognitionAudioLimitMs = 100,
            ActiveNearEndPreRollMs = 0,
        };
        BargeInRuntimeOptions cappedRuntime = BargeInRuntimeOptions.From(
            new VoiceAssistantBargeInOptions(),
            audioFormat,
            identityRequired: false,
            tuning: cappedTuning);
        var track = new AudioTrack(cappedRuntime.ReservoirSamples);
        var timeline = new Modules.BargeIn.State.NearEndTimeline(track);
        var seg0 = new AudioSegment(1, 0, 16000);
        AudioWriteResult w0 = track.Write(new float[16000], in seg0);
        timeline.Observe(in seg0, w0.TimelineGeneration, hasDiscontinuity: false);

        var decision = new BargeInDecision(
            BargeInAction.Interrupt,
            18,
            18,
            0,
            0,
            360,
            360,
            180,
            360,
            360,
            1,
            0,
            0,
            0,
            "test",
            1,
            10240,
            16000,
            false,
            true) with
        {
            FirstAcceptedStartSample = 10240,
        };

        // 1. main-timeline (pure DTD): capped at 100 ms (1600 samples) before confirmation anchor 16000.
        Assert.True(NearEndCaptureState.TryBuildPlan(in decision, timeline, 0, -1, cappedRuntime, audioFormat, out NearEndCapturePlan dtdPlan));
        Assert.Equal("main-timeline", dtdPlan.Source);
        Assert.Equal(14400, dtdPlan.StartSample);
        bool dtdSnapped = NearEndCaptureState.TryResolvePlanSegment(
            in dtdPlan,
            in decision,
            timeline,
            cappedRuntime.TimelineAlignedAudioLimitSamples,
            out ActiveNearEndPreRollSelection dtdSelection,
            out _,
            out _);
        Assert.True(dtdSnapped);
        Assert.Equal(1600, dtdSelection.Samples);

        // 2. main-candidate (speaker anchor at 3200): also capped at 100 ms before confirmation anchor 16000.
        bool candidateBuilt = NearEndCaptureState.TryBuildPlan(
            in decision,
            timeline,
            candidateStreamEpoch: 1,
            candidateMainStartSample: 3200,
            cappedRuntime,
            audioFormat,
            out NearEndCapturePlan candidatePlan);
        Assert.True(candidateBuilt);
        Assert.Equal("main-candidate", candidatePlan.Source);
        Assert.Equal(14400, candidatePlan.StartSample);
        bool candidateSnapped = NearEndCaptureState.TryResolvePlanSegment(
            in candidatePlan,
            in decision,
            timeline,
            cappedRuntime.TimelineAlignedAudioLimitSamples,
            out ActiveNearEndPreRollSelection candidateSelection,
            out _,
            out _);
        Assert.True(candidateSnapped);
        Assert.Equal(1600, candidateSelection.Samples);

        // 3. main-vad-timeline (located VAD start at 3200): also capped at 100 ms before confirmation anchor 16000.
        timeline.BeginCandidate();
        timeline.ExtendCandidate(streamEpoch: 1, startSample: 3200, endSample: 16000);
        Assert.True(NearEndCaptureState.TryBuildPlan(in decision, timeline, 0, -1, cappedRuntime, audioFormat, out NearEndCapturePlan vadPlan));
        Assert.Equal("main-vad-timeline", vadPlan.Source);
        Assert.Equal(14400, vadPlan.StartSample);
        bool vadSnapped = NearEndCaptureState.TryResolvePlanSegment(
            in vadPlan,
            in decision,
            timeline,
            cappedRuntime.TimelineAlignedAudioLimitSamples,
            out ActiveNearEndPreRollSelection vadSelection,
            out _,
            out _);
        Assert.True(vadSnapped);
        Assert.Equal(1600, vadSelection.Samples);

        // 4. Post-confirmation live audio [16000, 19200) (200 ms) must NOT be truncated in immediate snapshot or delayed activation!
        var segPost = new AudioSegment(1, 16000, 19200);
        AudioWriteResult wPost = track.Write(new float[3200], in segPost);
        timeline.Observe(in segPost, wPost.TimelineGeneration, hasDiscontinuity: false);
        bool postConfirmSnapped = NearEndCaptureState.TryResolvePlanSegment(
            in vadPlan,
            in decision,
            timeline,
            cappedRuntime.TimelineAlignedAudioLimitSamples,
            out ActiveNearEndPreRollSelection postConfirmSnap,
            out _,
            out _);
        Assert.True(postConfirmSnapped);
        Assert.Equal(14400, postConfirmSnap.SelectedStartSample);
        Assert.Equal(19200, postConfirmSnap.SelectedEndSample);
        Assert.Equal(4800, postConfirmSnap.Samples);

        // 5. Delayed PlanCommit with late locatedVadStart=3200 must remain clamped to 14400.
        var pendingPlan = dtdPlan with
        {
            PreferEndpointVadStart = true,
            Ready = false,
        };
        var pendingLease = new NearEndConfirmationLease(
            OperationId: 7,
            CandidateId: default,
            OwnerTurnId: 1,
            CapturePlan: pendingPlan,
            Selection: NearEndCaptureState.CreatePendingSelection(in pendingPlan, in decision),
            InitialSegment: AudioSegment.Empty,
            InitialTrackGeneration: 0,
            Decision: decision,
            EndpointVadCandidate: false,
            IdentityRequired: false,
            IdentityAuthorized: false,
            SpeakerResult: default);
        NearEndCaptureState.CommitIntent commitIntent = NearEndCaptureState.PlanCommit(
            in pendingLease,
            committedStreamEpoch: 1,
            committedTrackGeneration: timeline.TrackGeneration,
            timelineGeneration: timeline.Generation,
            timelineEndSample: 19200,
            locatedVadStart: (timeline.Generation, 3200),
            resumedSpeechEndSample: 0,
            endpointUnownedObserved: false,
            preRollSamples: 0,
            recognitionAudioLimitSamples: cappedRuntime.RecognitionAudioLimitSamples);
        Assert.True(commitIntent.IsPending);
        Assert.Equal(14400, commitIntent.PendingPlan.StartSample);

        // 6. Delayed PlanActivation with PreferEndpointVadStart=true (VAD at 3200) must clamp pre-confirmation to 14400 while preserving full [16000, 19200).
        NearEndCaptureState.ActivationIntent activationIntent = NearEndCaptureState.PlanActivation(
            in pendingPlan,
            in decision,
            streamEpoch: 1,
            retainedStartSample: 0,
            endSample: 19200,
            timeline,
            preRollSamples: 0,
            maxCandidateAgeSamples: cappedRuntime.MaxCandidateAgeSamples,
            allowVadFallback: false,
            recognitionAudioLimitSamples: cappedRuntime.RecognitionAudioLimitSamples);
        Assert.True(activationIntent.CanActivate);
        Assert.True(activationIntent.LocatedVad);
        Assert.Equal(14400, activationIntent.StartSample);
        Assert.Equal(19200, activationIntent.EndSampleExclusive);

        // 7. Unlimited (PlaybackRecognitionAudioLimitMs = 0) preserves full VAD start 3200.
        var unlimitedLimitTuning = new BargeInTuning
        {
            PlaybackRecognitionAudioLimitMs = 0,
            ActiveNearEndPreRollMs = 0,
        };
        BargeInRuntimeOptions unlimitedLimitRuntime = BargeInRuntimeOptions.From(
            new VoiceAssistantBargeInOptions(),
            audioFormat,
            identityRequired: false,
            tuning: unlimitedLimitTuning);
        bool unlimitedBuilt = NearEndCaptureState.TryBuildPlan(
            in decision,
            timeline,
            0,
            -1,
            unlimitedLimitRuntime,
            audioFormat,
            out NearEndCapturePlan unlimitedLimitPlan);
        Assert.True(unlimitedBuilt);
        Assert.Equal("main-vad-timeline", unlimitedLimitPlan.Source);
        Assert.Equal(3200, unlimitedLimitPlan.StartSample);

        // 8. ActiveNearEndPreRollMs (360 ms) > PlaybackRecognitionAudioLimitMs (100 ms): pre-roll must NOT exceed recognition limit.
        var largePreRollTuning = new BargeInTuning
        {
            PlaybackRecognitionAudioLimitMs = 100,
            ActiveNearEndPreRollMs = 360,
        };
        BargeInRuntimeOptions largePreRollRuntime = BargeInRuntimeOptions.From(
            new VoiceAssistantBargeInOptions(),
            audioFormat,
            identityRequired: false,
            tuning: largePreRollTuning);
        Assert.True(NearEndCaptureState.TryBuildPlan(in decision, timeline, 0, -1, largePreRollRuntime, audioFormat, out NearEndCapturePlan preRollPlan));
        Assert.Equal(14400, preRollPlan.StartSample);

        // 9. PlanCommit else-if defensive clamp (without locatedVadStart) and PlanActivation with allowVadFallback=true.
        var unclampedPendingPlan = new NearEndCapturePlan(
            StreamEpoch: 1,
            StartSample: 3200,
            Source: "main-timeline",
            EndpointVadCandidate: false,
            PreferEndpointVadStart: true,
            Ready: false);
        var unclampedLease = pendingLease with
        {
            CapturePlan = unclampedPendingPlan,
        };
        NearEndCaptureState.CommitIntent clampedNoVadCommit = NearEndCaptureState.PlanCommit(
            in unclampedLease,
            committedStreamEpoch: 1,
            committedTrackGeneration: timeline.TrackGeneration,
            timelineGeneration: timeline.Generation,
            timelineEndSample: 19200,
            locatedVadStart: null,
            resumedSpeechEndSample: 0,
            endpointUnownedObserved: false,
            preRollSamples: 0,
            recognitionAudioLimitSamples: cappedRuntime.RecognitionAudioLimitSamples);
        Assert.True(clampedNoVadCommit.IsPending);
        Assert.Equal(14400, clampedNoVadCommit.PendingPlan.StartSample);

        timeline.RestartCandidate();
        NearEndCaptureState.ActivationIntent fallbackActivation = NearEndCaptureState.PlanActivation(
            in unclampedPendingPlan,
            in decision,
            streamEpoch: 1,
            retainedStartSample: 0,
            endSample: 19200,
            timeline,
            preRollSamples: 0,
            maxCandidateAgeSamples: cappedRuntime.MaxCandidateAgeSamples,
            allowVadFallback: true,
            recognitionAudioLimitSamples: cappedRuntime.RecognitionAudioLimitSamples);
        Assert.True(fallbackActivation.CanActivate);
        Assert.False(fallbackActivation.LocatedVad);
        Assert.Equal(14400, fallbackActivation.StartSample);
        Assert.Equal(19200, fallbackActivation.EndSampleExclusive);
    }

    [Fact]
    public void BargeInRuntimeOptions_MinDurationAndMaxCandidateMs_NormalizeDefaultAndUnlimitedConsistently()
    {
        var audioFormat = new AssistantAudioFormat(new AudioRecordInputAdapter(new FakeAudioRecordService()), 16000, 1);

        // MinDurationMs: omitted (180), explicit 0 (-> 180), explicit positive (260).
        var omittedOptions = new VoiceAssistantBargeInOptions();
        var explicitZeroOptions = new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.Zero };
        var explicitZeroTuning = new BargeInTuning { PlaybackMaxCandidateMs = 0 };
        var explicitPositiveOptions = new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.FromMilliseconds(260) };
        var explicitPositiveTuning = new BargeInTuning { PlaybackMaxCandidateMs = 500 };
        BargeInRuntimeOptions omitted = BargeInRuntimeOptions.From(omittedOptions, audioFormat, identityRequired: false);
        BargeInRuntimeOptions explicitZero = BargeInRuntimeOptions.From(
            explicitZeroOptions,
            audioFormat,
            identityRequired: false,
            tuning: explicitZeroTuning);
        BargeInRuntimeOptions explicitPositive = BargeInRuntimeOptions.From(
            explicitPositiveOptions,
            audioFormat,
            identityRequired: false,
            tuning: explicitPositiveTuning);

        Assert.Equal(180, omitted.MinDurationMs);
        Assert.Equal(180, explicitZero.MinDurationMs);
        Assert.Equal(260, explicitPositive.MinDurationMs);
        Assert.Equal(19200, omitted.MaxCandidateAgeSamples);
        Assert.Equal(long.MaxValue, explicitZero.MaxCandidateAgeSamples);
        Assert.Equal(8000, explicitPositive.MaxCandidateAgeSamples);

        // PlaybackMaxCandidateMs = 0 selects located VAD start (800 ms age and even 1500 ms age within reservoir);
        // explicit positive 500 ms rejects 800 ms age and accepts 400 ms age.
        var decision = new BargeInDecision(
            BargeInAction.Interrupt,
            18,
            18,
            0,
            0,
            360,
            360,
            180,
            360,
            360,
            1,
            0,
            0,
            0,
            "test",
            1,
            10240,
            16000,
            false,
            true) with
        {
            FirstAcceptedStartSample = 10240,
        };

        var track = new AudioTrack(explicitZero.ReservoirSamples);
        var timeline = new Modules.BargeIn.State.NearEndTimeline(track);
        var tSeg = new AudioSegment(1, 0, 16000);
        AudioWriteResult tw = track.Write(new float[16000], in tSeg);
        timeline.Observe(in tSeg, tw.TimelineGeneration, hasDiscontinuity: false);
        timeline.BeginCandidate();
        timeline.ExtendCandidate(streamEpoch: 1, startSample: 3200, endSample: 16000);

        Assert.True(NearEndCaptureState.TryBuildPlan(in decision, timeline, 0, -1, explicitZero, audioFormat, out NearEndCapturePlan unlimitedPlan));
        Assert.Equal("main-vad-timeline", unlimitedPlan.Source);
        Assert.Equal(0, unlimitedPlan.StartSample);

        // Also test 1500 ms age (24000 samples > default 1200 ms) with PlaybackMaxCandidateMs=0 and PlaybackRecognitionAudioLimitMs=0:
        // must still select main-vad-timeline, bounded only by physical reservoir retention.
        var fullyUnlimitedTuning = new BargeInTuning
        {
            PlaybackMaxCandidateMs = 0,
            PlaybackRecognitionAudioLimitMs = 0,
            ActiveNearEndPreRollMs = 0,
        };
        BargeInRuntimeOptions fullyUnlimited = BargeInRuntimeOptions.From(
            new VoiceAssistantBargeInOptions(),
            audioFormat,
            identityRequired: false,
            tuning: fullyUnlimitedTuning);
        var longTrack = new AudioTrack(fullyUnlimited.ReservoirSamples);
        var longTimeline = new NearEndTimeline(longTrack);
        var longSeg = new AudioSegment(1, 0, 24000);
        AudioWriteResult lw = longTrack.Write(new float[24000], in longSeg);
        longTimeline.Observe(in longSeg, lw.TimelineGeneration, hasDiscontinuity: false);
        longTimeline.BeginCandidate();
        longTimeline.ExtendCandidate(streamEpoch: 1, startSample: 0, endSample: 24000);
        var longDecision = decision with
        {
            StartSample = 18240,
            FirstAcceptedStartSample = 18240,
            EndSampleExclusive = 24000,
        };
        bool longUnlimitedBuilt = NearEndCaptureState.TryBuildPlan(
            in longDecision,
            longTimeline,
            0,
            -1,
            fullyUnlimited,
            audioFormat,
            out NearEndCapturePlan longUnlimitedPlan);
        Assert.True(longUnlimitedBuilt);
        Assert.Equal("main-vad-timeline", longUnlimitedPlan.Source);
        Assert.Equal(0, longUnlimitedPlan.StartSample);

        bool defaultRejectedLong = NearEndCaptureState.TryBuildPlan(
            in longDecision,
            longTimeline,
            0,
            -1,
            omitted,
            audioFormat,
            out NearEndCapturePlan defaultRejectedLongPlan);
        Assert.True(defaultRejectedLong);
        Assert.Equal("main-timeline", defaultRejectedLongPlan.Source);

        Assert.True(NearEndCaptureState.TryBuildPlan(in decision, timeline, 0, -1, explicitPositive, audioFormat, out NearEndCapturePlan rejectedPlan));
        Assert.Equal("main-timeline", rejectedPlan.Source);

        timeline.RestartCandidate();
        timeline.ExtendCandidate(streamEpoch: 1, startSample: 9600, endSample: 16000);
        Assert.True(NearEndCaptureState.TryBuildPlan(in decision, timeline, 0, -1, explicitPositive, audioFormat, out NearEndCapturePlan acceptedShortPlan));
        Assert.Equal("main-vad-timeline", acceptedShortPlan.Source);

        // Validator allows PlaybackMaxCandidateMs=0 without speaker verification, and rejects it when both speaker verification & barge-in are enabled.
        var noSpeakerOptions = new VoiceAssistantOptions
        {
            BargeIn = new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.Zero },
        };
        var noSpeakerTuning = new AssistantTuning
        {
            BargeIn = new BargeInTuning { PlaybackMaxCandidateMs = 0 },
        };
        VoiceAssistantValidator.ValidateOptions(noSpeakerOptions, nameof(noSpeakerOptions));
        VoiceAssistantValidator.ValidateTuning(noSpeakerTuning, noSpeakerOptions, nameof(noSpeakerTuning));

        var duplex = new FakeAudioDuplexService();
        VoiceBox.Assistant.Composition.Builder.VoiceAssistantBuilder invalidBuilder = VoiceAssistant.CreateBuilder()
            .UseAudio(duplex)
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSessionFactory())
            .UseTts(new FakeTtsService())
            .AddSpeakerVerification(new FakeSpeakerService())
            .AddBargeIn(new FakeDelayEstimatorFactory())
            .UseTuning(new AssistantTuning { BargeIn = new BargeInTuning { PlaybackMaxCandidateMs = 0 } });
        Assert.Throws<ArgumentException>(() => invalidBuilder.Build());
    }

    [Fact]
    public async Task NearEndCoordinator_SameEpochDiscontinuityDuringVadOwnedCapture_ClearsCaptureObservationAndFinalizesOnSilence()
    {
        const int hop = 320;
        var fakeClock = new SteppingTimeProvider();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        var stateStore = new TurnStateStore();
        var track = new AudioTrack(16000 * 35);
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(track, 100, 0.01f, 16000, 1),
            new BargeInConfirmationSettings(100, 0.01f),
            null,
            stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        using var mailbox = new ControlMailbox();
        var messages = new ConcurrentQueue<ControlMessage>();
        var bargeInConfirmed = new TaskCompletionSource<long>(TaskCreationOptions.RunContinuationsAsynchronously);
        var nearEndEnded = new TaskCompletionSource<long>(TaskCreationOptions.RunContinuationsAsynchronously);
        mailbox.Bind(new RecordingMailboxHandler(messages, bargeInConfirmed, nearEndEnded));
        mailbox.EnsureStarted();

        using var lifecycle = new AssistantLifecycle();
        var recognition = new RecognitionPipeline(new FakeAsrService(), mailbox, track, NullLogger.Instance);
        using var playback = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            frontend.Output,
            new PlaybackStartupGuard(fakeClock),
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.Zero },
            16000,
            1);
        using var detector = new StubPlaybackBargeInDetector();
        var bargeInOptions = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning
        {
            ActiveNearEndEndSilenceMs = 100,
            ActiveNearEndAudioDrainTimeoutMs = 100,
        };
        NearEndCoordinator coordinator = NearEndCoordinator.Create(
            bargeInOptions,
            track,
            conversation,
            detector,
            audioFormat,
            mailbox,
            recognition,
            playback,
            lifecycle,
            NullLogger.Instance,
            timeProvider: fakeClock,
            tuning: bargeInTuning);

        // 1. Start Speaking turn 1, feed audio on epoch 2, and open an active endpoint-VAD candidate (main-vad-timeline).
        stateStore.Publish(TurnState.Initial with
        {
            ConversationState = AssistantState.Speaking,
            TurnId = 1,
        });
        float[] voiced = Enumerable.Repeat(0.2f, hop).ToArray();
        var seg0 = new AudioSegment(2, 0, hop);
        AudioWriteResult w0 = track.Write(voiced, in seg0);
        _ = coordinator.ObserveRecognitionAudio(in seg0, w0.TimelineGeneration, hasDiscontinuity: false);
        coordinator.ObserveEndpointSpeechStarted(seg0);
        coordinator.ObserveEndpointSpeechSegment(in seg0);

        var confirmDecision = new BargeInDecision(
            BargeInAction.Interrupt,
            1,
            1,
            0,
            0,
            20,
            20,
            180,
            180,
            180,
            0.2,
            0,
            0,
            0,
            "confirmed",
            StreamEpoch: 2,
            StartSample: 0,
            EndSampleExclusive: hop,
            HasDiscontinuity: false,
            LatestFrameAccepted: true);
        coordinator.QueueAcousticConfirmation(ownerTurnId: 1, in confirmDecision);
        long operationId = await bargeInConfirmed.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(coordinator.TryAcquire(operationId, out NearEndConfirmationLease lease));
        Assert.True(lease.EndpointVadCandidate);

        stateStore.Publish(TurnState.Initial with
        {
            ConversationState = AssistantState.Listening,
            TurnId = 2,
            IsPlaybackBargeIn = true,
        });
        Assert.True(coordinator.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));
        Assert.True(coordinator.HasActiveCapture);

        // 2. While VAD is still in speech (no discontinuity), silent DTD frames alone must NOT prematurely end capture.
        float[] silence = new float[hop];
        detector.Decision = confirmDecision with
        {
            Action = BargeInAction.Continue,
            AcceptedFrameCount = 0,
            LatestFrameAccepted = false,
        };
        for (int i = 1; i <= 8; i++)
        {
            long start = i * hop;
            var duplex = CreateSilentDuplexFrame(seq: i + 1, streamEpoch: 2, startSample: start, silence);
            coordinator.ObserveDuplexAudio(
                in duplex,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: false,
                acousticPathChangeGuardActive: false,
                out _,
                out _);
            var seg = new AudioSegment(2, start, start + hop);
            AudioWriteResult written = track.Write(silence, in seg);
            MainAudioObservation obs = coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
            coordinator.AdvanceFromRecognitionAudio(obs);
        }
        Assert.True(coordinator.HasActiveCapture);
        Assert.False(nearEndEnded.Task.IsCompleted);

        // 3. Same-epoch capture discontinuity (e.g. capture queue drop -> VAD.Reset without OnSpeechEnded):
        //    must clear CaptureObserved so subsequent silent duplex frames finalize cleanly instead of deadlocking in Listening.
        long discStart = 12 * hop;
        var discSeg = new AudioSegment(2, discStart, discStart + hop);
        AudioWriteResult wDisc = track.Write(silence, in discSeg, hasDiscontinuity: true);
        MainAudioObservation discObs = coordinator.ObserveRecognitionAudio(in discSeg, wDisc.TimelineGeneration, hasDiscontinuity: true);
        coordinator.AdvanceFromRecognitionAudio(discObs);

        for (int i = 13; i <= 25 && !nearEndEnded.Task.IsCompleted; i++)
        {
            long start = i * hop;
            var duplex = CreateSilentDuplexFrame(seq: i + 1, streamEpoch: 2, startSample: start, silence);
            coordinator.ObserveDuplexAudio(
                in duplex,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: false,
                acousticPathChangeGuardActive: false,
                out _,
                out _);
            var seg = new AudioSegment(2, start, start + hop);
            AudioWriteResult written = track.Write(silence, in seg);
            MainAudioObservation obs = coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
            coordinator.AdvanceFromRecognitionAudio(obs);
        }

        long endedTurnId = await nearEndEnded.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(2, endedTurnId);
        Assert.False(coordinator.HasActiveCapture);
        await mailbox.DrainAndCloseIngressAsync();
        mailbox.RequestStop();
    }

    [Fact]
    public async Task NearEndCoordinator_VadResetBeforeCommitAndSameEpochPendingDiscontinuity_NeverDeadlocksInListening()
    {
        const int hop = 320;
        var fakeClock = new SteppingTimeProvider();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        var stateStore = new TurnStateStore();
        var audioBuffer = new AudioBuffer(16000 * 35);
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(audioBuffer.Processed, 100, 0.01f, 16000, 1),
            new BargeInConfirmationSettings(100, 0.01f),
            null,
            stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        using var mailbox = new ControlMailbox();
        var messages = new ConcurrentQueue<ControlMessage>();
        var bargeInConfirmed = new TaskCompletionSource<long>(TaskCreationOptions.RunContinuationsAsynchronously);
        var nearEndEnded = new TaskCompletionSource<long>(TaskCreationOptions.RunContinuationsAsynchronously);
        mailbox.Bind(new RecordingMailboxHandler(messages, bargeInConfirmed, nearEndEnded));
        mailbox.EnsureStarted();

        using var lifecycle = new AssistantLifecycle();
        var recognition = new RecognitionPipeline(new FakeAsrService(), mailbox, audioBuffer.Processed, NullLogger.Instance);
        using var playback = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            frontend.Output,
            new PlaybackStartupGuard(fakeClock),
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.Zero },
            16000,
            1);
        using var detector = new StubPlaybackBargeInDetector();
        var bargeInOptions = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning
        {
            ActiveNearEndEndSilenceMs = 100,
            ActiveNearEndAudioDrainTimeoutMs = 100,
        };
        NearEndCoordinator coordinator = NearEndCoordinator.Create(
            bargeInOptions,
            audioBuffer.Processed,
            conversation,
            detector,
            audioFormat,
            mailbox,
            recognition,
            playback,
            lifecycle,
            NullLogger.Instance,
            timeProvider: fakeClock,
            tuning: bargeInTuning);

        // Part A: VAD resets (via CaptureConversationPipeline.ResetVad / ObserveEndpointVadReset) AFTER TryAcquire
        //         and BEFORE TryCommit — the committed lease must NOT inherit stale EndpointVadCandidate=true.
        stateStore.Publish(TurnState.Initial with
        {
            ConversationState = AssistantState.Speaking,
            TurnId = 1,
        });
        float[] voiced = Enumerable.Repeat(0.2f, hop).ToArray();
        var seg0 = new AudioSegment(2, 0, hop);
        AudioWriteResult w0 = audioBuffer.Processed.Write(voiced, in seg0);
        _ = coordinator.ObserveRecognitionAudio(in seg0, w0.TimelineGeneration, hasDiscontinuity: false);
        coordinator.ObserveEndpointSpeechStarted(seg0);
        coordinator.ObserveEndpointSpeechSegment(in seg0);

        var decision = new BargeInDecision(
            BargeInAction.Interrupt,
            1,
            1,
            0,
            0,
            20,
            20,
            180,
            180,
            180,
            0.2,
            0,
            0,
            0,
            "confirmed",
            StreamEpoch: 2,
            StartSample: 0,
            EndSampleExclusive: hop,
            HasDiscontinuity: false,
            LatestFrameAccepted: true);
        coordinator.QueueAcousticConfirmation(ownerTurnId: 1, in decision);
        long operationId = await bargeInConfirmed.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(coordinator.TryAcquire(operationId, out NearEndConfirmationLease lease));
        Assert.True(lease.EndpointVadCandidate);

        // Simulate CaptureConversationPipeline calling _vad.Reset() before control plane commits the leased confirmation.
        var vad = new FakeVadService();
        var gate = new InputGate();
        gate.Open();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, listeningMinDurationMs: 200, listeningMinRms: 0.02f, coordinator, speakerGate);
        var capturePipeline = new CaptureConversationPipeline(
            audioBuffer,
            wakeup: null,
            gate,
            vad,
            conversation,
            lifecycle,
            new PlaybackStartupGuard(fakeClock),
            mailbox,
            ingress,
            coordinator,
            NullLogger.Instance);
        capturePipeline.ResetVad();
        Assert.True(SpinWait.SpinUntil(() => vad.ResetCount > 0, TimeSpan.FromSeconds(5)));

        stateStore.Publish(TurnState.Initial with
        {
            ConversationState = AssistantState.Listening,
            TurnId = 2,
            IsPlaybackBargeIn = true,
        });
        Assert.True(coordinator.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));

        float[] silence = new float[hop];
        detector.Decision = decision with
        {
            Action = BargeInAction.Continue,
            AcceptedFrameCount = 0,
            LatestFrameAccepted = false,
        };
        for (int i = 1; i <= 15 && !nearEndEnded.Task.IsCompleted; i++)
        {
            long start = i * hop;
            var duplex = CreateSilentDuplexFrame(seq: i + 1, streamEpoch: 2, startSample: start, silence);
            coordinator.ObserveDuplexAudio(
                in duplex,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: false,
                acousticPathChangeGuardActive: false,
                out _,
                out _);
            var seg = new AudioSegment(2, start, start + hop);
            AudioWriteResult written = audioBuffer.Processed.Write(silence, in seg);
            MainAudioObservation obs = coordinator.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
            coordinator.AdvanceFromRecognitionAudio(obs);
        }

        Assert.Equal(2, await nearEndEnded.Task.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.False(coordinator.HasActiveCapture);

        // Part B: Same-epoch discontinuity during Pending capture must clear EndpointVadCandidate & PreferEndpointVadStart.
        var capture = new NearEndCaptureState();
        var pendingPlan = new NearEndCapturePlan(
            StreamEpoch: 2,
            StartSample: 1000,
            Source: "main-vad-timeline",
            EndpointVadCandidate: true,
            PreferEndpointVadStart: true,
            Ready: false);
        var pendingLease = lease with
        {
            CapturePlan = pendingPlan,
            EndpointVadCandidate = true,
        };
        var origin = new NearEndCaptureState.SpeechOrigin(StreamEpoch: 2, EarliestEndpointSample: 1000);
        capture.BeginPending(turnId: 3, in pendingPlan, in pendingLease, speechDurationMs: 20, in origin);
        capture.ClearPendingEndpointVad();
        Assert.False(capture.RebasePending(streamEpoch: 2, endSample: 2000));
        Assert.True(capture.TryGetPending(out NearEndCaptureState.PendingCapture updatedPending));
        Assert.False(updatedPending.Plan.EndpointVadCandidate);
        Assert.False(updatedPending.Plan.PreferEndpointVadStart);
        Assert.False(updatedPending.Lease.EndpointVadCandidate);

        await mailbox.DrainAndCloseIngressAsync();
        mailbox.RequestStop();
    }

    private static DuplexAudioFrame CreateSilentDuplexFrame(long seq, long streamEpoch, long startSample, float[] silence)
        => new(
            SequenceNumber: seq,
            TimestampTicks: seq * TimeSpan.TicksPerMillisecond * 20,
            SampleRate: 16000,
            Channels: 1,
            FrameCount: (uint)silence.Length,
            CaptureProcessed: true,
            RenderReference: silence,
            CaptureRaw: silence,
            CaptureBeforeAec: silence,
            CaptureAfterAec: silence,
            StreamEpoch: streamEpoch,
            StartSample: startSample,
            PlaybackGain: 1.0f);

    private sealed class RecordingMailboxHandler(
        ConcurrentQueue<ControlMessage> messages,
        TaskCompletionSource<long> bargeInConfirmed,
        TaskCompletionSource<long> nearEndEnded) : IControlMailboxHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message)
        {
            messages.Enqueue(message);
            if (message.Kind == ControlMessageKind.BargeInConfirmed)
                bargeInConfirmed.TrySetResult(message.OperationId);
            else if (message.Kind == ControlMessageKind.NearEndSpeechEnded)
                nearEndEnded.TrySetResult(message.TurnId);
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }

        public void HandleTerminalFault(AssistantFailure failure) { }
    }

    private static async IAsyncEnumerable<SpeakableTextDelta> HoldOpenAsync(TaskCompletionSource started, [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        started.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
        yield break;
    }

    private sealed class SteppingTimeProvider : TimeProvider
    {
        private long _timestampTicks = TimeSpan.TicksPerSecond;

        public override long TimestampFrequency => TimeSpan.TicksPerSecond;

        public override long GetTimestamp() => Volatile.Read(ref _timestampTicks);

        public void Advance(TimeSpan delta) => Interlocked.Add(ref _timestampTicks, delta.Ticks);
    }

    private sealed class StubPlaybackBargeInDetector : IPlaybackBargeInDetector
    {
        public BargeInDecision Decision { get; set; }

        public DtdProcessBatch Push(
            in DuplexAudioFrame frame,
            RenderDelayHint? primaryAecDelay,
            bool decisionEnabled,
            bool echoLearningEnabled,
            bool qualityObservationEnabled = false) => default;
        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => Decision;
        public RenderAwareBargeInSnapshot GetSnapshot() => default;
        public void ResetDecisionState() { }
        public void ResetStream() { }
        public void Dispose() { }
    }
}
