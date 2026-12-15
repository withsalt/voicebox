using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Tests.Fakes;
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
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBufferMs = 0, PlaybackPrerollMs = 0 },
            16000,
            1);
        using var runCts = new CancellationTokenSource();
        _ = playback.Start(runCts.Token);

        var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechEnqueueResult turn1 = await playback.EnqueueAsync(ownerTurnId: 1, HoldOpenAsync(started), CancellationToken.None);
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
        SpeechEnqueueResult turn2 = await playback.EnqueueAsync(ownerTurnId: 2, HoldOpenAsync(started2), CancellationToken.None);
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
        var candidates = new SpeechCandidateOwner(new BargeInDetector(100, 0.01f, 16000, 1), new BargeInConfirmationSettings(100, 0.01f), null, stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        using var mailbox = new ControlMailbox();
        using var lifecycle = new AssistantLifecycle();
        var recognition = new RecognitionPipeline(new FakeAsrService(), mailbox, NullLogger.Instance);
        using var playback = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            frontend.Output,
            new PlaybackStartupGuard(fakeClock),
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBufferMs = 0, PlaybackPrerollMs = 0 },
            16000,
            1);
        using var detector = new StubPlaybackBargeInDetector();

        var bargeInOptions = new VoiceAssistantBargeInOptions
        {
            Enable = true,
            ActiveNearEndCooldownMs = 300,
        };
        NearEndCoordinator coordinator = NearEndCoordinator.Create(
            bargeInOptions,
            conversation,
            detector,
            audioFormat,
            mailbox,
            recognition,
            playback,
            lifecycle,
            NullLogger.Instance,
            timeProvider: fakeClock);

        // 1. Ingest continuous epoch-1 frame and open an endpoint VAD candidate.
        float[] chunk1 = [0.11f, 0.22f, 0.33f, 0.44f];
        var frame1 = new ProcessedCaptureFrame(new CaptureRange(StreamEpoch: 1, 1, 1, 0, 4, fakeClock.GetTimestamp()), 16000, 1, chunk1, 0, HasDiscontinuity: false);
        MainAudioObservation obs1 = coordinator.ObserveRecognitionAudio(in frame1);
        coordinator.ObserveEndpointSpeechStarted();
        Assert.True(coordinator.GetProcessingState().HasPendingCandidate);
        Assert.True(coordinator.TryLocate(chunk1, out long locatedEpoch, out long start, out long end));
        Assert.Equal(1, locatedEpoch);
        Assert.Equal(0, start);
        Assert.Equal(4, end);

        // 2. Discontinuity + StreamEpoch change (1 -> 2) must advance Generation and clear endpoint candidate.
        float[] chunk2 = [0.55f, 0.66f, 0.77f, 0.88f];
        var frame2 = new ProcessedCaptureFrame(new CaptureRange(StreamEpoch: 2, 2, 2, 0, 4, fakeClock.GetTimestamp()), 16000, 1, chunk2, 0, HasDiscontinuity: true);
        MainAudioObservation obs2 = coordinator.ObserveRecognitionAudio(in frame2);

        Assert.True(obs2.HasDiscontinuity);
        Assert.Equal(2, obs2.StreamEpoch);
        Assert.True(obs2.Generation > obs1.Generation);
        Assert.False(coordinator.GetProcessingState().HasPendingCandidate);
        Assert.False(coordinator.TryLocate(chunk1, out _, out _, out _));
        Assert.True(coordinator.TryLocate(chunk2, out long epoch2, out long start2, out long end2));
        Assert.Equal(2, epoch2);
        Assert.Equal(0, start2);
        Assert.Equal(4, end2);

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

        var nextObs = new MainAudioObservation(Generation: 2, StreamEpoch: 2, StartSample: 320, EndSample: 640, HasDiscontinuity: false);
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
        var epoch2Obs = new MainAudioObservation(Generation: 2, StreamEpoch: 2, StartSample: 0, EndSample: 320, HasDiscontinuity: false);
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
        var obs = new MainAudioObservation(Generation: 2, StreamEpoch: 2, StartSample: 0, EndSample: 640, HasDiscontinuity: false);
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
            InitialAudio: [],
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
        public DtdProcessBatch Push(in DuplexAudioFrame frame, RenderDelayHint? primaryAecDelay, bool decisionEnabled, bool echoLearningEnabled) => default;
        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => default;
        public RenderAwareBargeInSnapshot GetSnapshot() => default;
        public void ResetDecisionState() { }
        public void ResetStream() { }
        public void Dispose() { }
    }
}
