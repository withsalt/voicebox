using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Core.Models.Buffering;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SerializedVadExecutorTests
{
    [Fact]
    public void SubmitLiveSegment_ColdStartGapAndResetStateRestart_ResetsOnlyOnActualDiscontinuity()
    {
        // Arrange
        var buffer = new AudioBuffer(16_000);
        var vad = new RecordingVadService();
        var observer = new RecordingVadExecutionObserver();
        using var stopSignal = new AssistantStopSignal();
        var context = CreateContext(stopSignal, new TrackingRuntimeTaskTracker());
        var executor = new SerializedVadExecutor(buffer, vad, context, observer);
        float[] pcm = Enumerable.Repeat(0.2f, 320).ToArray();

        // Act 1: Cold start frame [0..320) must NOT emit discontinuity reset.
        var seg0 = new AudioSegment(1, 0, 320);
        AudioWriteResult w0 = buffer.Processed.Write(pcm, in seg0);
        executor.SubmitLiveSegment(new VadLiveSegment(seg0, w0.TimelineGeneration, HasDiscontinuity: false), pcm);

        // Act 2: Contiguous frame [320..640) must NOT reset.
        var seg1 = new AudioSegment(1, 320, 640);
        AudioWriteResult w1 = buffer.Processed.Write(pcm, in seg1);
        executor.SubmitLiveSegment(new VadLiveSegment(seg1, w1.TimelineGeneration, HasDiscontinuity: false), pcm);

        // Act 3: Sample gap [960..1280) MUST emit discontinuity reset.
        var segGap = new AudioSegment(1, 960, 1280);
        AudioWriteResult wGap = buffer.Processed.Write(pcm, in segGap);
        executor.SubmitLiveSegment(new VadLiveSegment(segGap, wGap.TimelineGeneration, HasDiscontinuity: false), pcm);

        // Act 4: ResetState + new epoch [0..320) must NOT emit spurious discontinuity reset.
        executor.ResetState();
        buffer.Reset();
        var segRestart = new AudioSegment(2, 0, 320);
        AudioWriteResult wRestart = buffer.Processed.Write(pcm, in segRestart);
        executor.SubmitLiveSegment(new VadLiveSegment(segRestart, wRestart.TimelineGeneration, HasDiscontinuity: false), pcm);

        // Assert
        Assert.Equal(1, vad.ResetCount);
        Assert.Equal(1, observer.DiscontinuityResetCount);
        Assert.Equal(1, observer.StateClearedCount);
        Assert.Equal(4, vad.FeedCount);
        Assert.Equal(4, observer.BeforeLiveCount);
        Assert.Equal(4, observer.AfterLiveCount);
    }

    [Fact]
    public void SubmitLiveSegment_VadThrowsOnce_SelfHealsAndRecoversOnNextFrames()
    {
        // Arrange
        var buffer = new AudioBuffer(16_000);
        var vad = new RecordingVadService();
        vad.ThrowOnNextFeeds(1);
        var observer = new RecordingVadExecutionObserver();
        using var stopSignal = new AssistantStopSignal();
        var executor = new SerializedVadExecutor(buffer, vad, CreateContext(stopSignal, new TrackingRuntimeTaskTracker()), observer);
        float[] pcm = Enumerable.Repeat(0.25f, 320).ToArray();

        // Act 1: Frame 0 throws -> must self-heal reset without propagating exception.
        var s0 = new AudioSegment(1, 0, 320);
        AudioWriteResult w0 = buffer.Processed.Write(pcm, in s0);
        executor.SubmitLiveSegment(new VadLiveSegment(s0, w0.TimelineGeneration, HasDiscontinuity: false), pcm);

        // Act 2: Frame 1 succeeds without triggering an extra reset because timeline was cleared on self-heal.
        var s1 = new AudioSegment(1, 640, 960);
        AudioWriteResult w1 = buffer.Processed.Write(pcm, in s1);
        executor.SubmitLiveSegment(new VadLiveSegment(s1, w1.TimelineGeneration, HasDiscontinuity: false), pcm);

        // Act 3: Epoch switch triggers a clean discontinuity reset.
        var s2 = new AudioSegment(2, 0, 320);
        AudioWriteResult w2 = buffer.Processed.Write(pcm, in s2);
        executor.SubmitLiveSegment(new VadLiveSegment(s2, w2.TimelineGeneration, HasDiscontinuity: false), pcm);

        // Assert
        Assert.Equal(2, vad.ResetCount);
        Assert.Equal(2, observer.DiscontinuityResetCount);
        Assert.Equal(2, vad.FeedCount);
    }

    [Fact]
    public async Task SubmitReplayAndLive_UnderConcurrentResetBlock_PreservesExclusiveExecutionAndStrictOrder()
    {
        // Arrange
        var buffer = new AudioBuffer(32_000);
        using var insideReset = new ManualResetEventSlim(false);
        using var allowReset = new ManualResetEventSlim(false);
        var vad = new RecordingVadService
        {
            PauseOnResetIndex = 1,
            PauseInsideResetNumberReached = insideReset,
            AllowResetContinue = allowReset,
        };
        var observer = new RecordingVadExecutionObserver();
        var tasks = new TrackingRuntimeTaskTracker();
        using var stopSignal = new AssistantStopSignal();
        var executor = new SerializedVadExecutor(buffer, vad, CreateContext(stopSignal, tasks), observer);

        float[] replayPcm = Enumerable.Repeat(0.2f, 640).ToArray();
        float[] livePcm = Enumerable.Repeat(0.4f, 320).ToArray();
        float[] futurePcm = Enumerable.Repeat(0.9f, 320).ToArray();
        var replaySeg = new AudioSegment(1, 0, 640);
        var liveSeg = new AudioSegment(1, 640, 960);
        var futureSeg = new AudioSegment(1, 960, 1280);
        AudioWriteResult wReplay = buffer.Processed.Write(replayPcm, in replaySeg);
        AudioWriteResult wLive = buffer.Processed.Write(livePcm, in liveSeg);
        _ = buffer.Processed.Write(futurePcm, in futureSeg);

        // Act: Background Reset blocks inside VAD.Reset(); while blocked, queue Replay [0..640) + trailing Live [640..960).
        // Note: AudioTrack already contains [960..1280) to prove replay stops strictly at EndSampleExclusive=640.
        executor.SubmitReset(runInlineIfIdle: false);
        Assert.True(insideReset.Wait(TimeSpan.FromSeconds(5)));

        var req = new VadReplayRequest(replaySeg, WakeAnchor: new AudioSegment(1, 0, 0), ReplayToken: 77);
        executor.SubmitReplay(req, trailingSegments: [new VadLiveSegment(liveSeg, wLive.TimelineGeneration, HasDiscontinuity: false)]);
        allowReset.Set();
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.Equal(1, vad.MaxConcurrentCalls);
        Assert.Equal(2, vad.ResetCount);
        (AudioSegment Segment, float FirstSample)[] fed = vad.FedChunks.ToArray();
        Assert.Equal(2, fed.Length);
        Assert.Equal((replaySeg, 0.2f), fed[0]);
        Assert.Equal((liveSeg, 0.4f), fed[1]);
        Assert.Single(observer.EndedReplayTokens, 77L);
        Assert.Single(observer.CompletedReplays, replaySeg);
        Assert.True(wReplay.TimelineGeneration > 0);
    }

    [Fact]
    public void SubmitReplay_EmptyReplayWithValidWakeAnchor_AnchorsTimelineForSubsequentLiveSegments()
    {
        // Arrange
        var buffer = new AudioBuffer(16_000);
        var vad = new RecordingVadService();
        var observer = new RecordingVadExecutionObserver();
        using var stopSignal = new AssistantStopSignal();
        var executor = new SerializedVadExecutor(buffer, vad, CreateContext(stopSignal, new TrackingRuntimeTaskTracker()), observer);
        float[] pcm = Enumerable.Repeat(0.3f, 320).ToArray();

        // Act 1: Empty replay with valid wake anchor [320..1120).
        var req = new VadReplayRequest(AudioSegment.Empty, WakeAnchor: new AudioSegment(1, 320, 1120), ReplayToken: 5);
        executor.SubmitReplay(req, runInlineIfIdle: true);

        // Act 2: Contiguous live segment [1120..1440) must NOT trigger a discontinuity reset.
        var contiguous = new AudioSegment(1, 1120, 1440);
        AudioWriteResult wc = buffer.Processed.Write(pcm, in contiguous);
        executor.SubmitLiveSegment(new VadLiveSegment(contiguous, wc.TimelineGeneration, HasDiscontinuity: false), pcm);

        // Act 3: Gapped segment [1920..2240) MUST trigger a discontinuity reset.
        var gapped = new AudioSegment(1, 1920, 2240);
        AudioWriteResult wg = buffer.Processed.Write(pcm, in gapped);
        executor.SubmitLiveSegment(new VadLiveSegment(gapped, wg.TimelineGeneration, HasDiscontinuity: false), pcm);

        // Assert
        Assert.Equal(2, vad.ResetCount);
        Assert.Equal(1, observer.BeforeResetCount);
        Assert.Equal(1, observer.DiscontinuityResetCount);
        Assert.Equal(2, vad.FeedCount);
    }

    [Fact]
    public async Task SubmitLiveSegment_BacklogExceedsLimit_EvictsOldestLiveSegmentsWhileKeepingControlItems()
    {
        // Arrange: MaxQueuedLiveSamples = 640 (2 frames of 320).
        var buffer = new AudioBuffer(16_000);
        using var insideReset = new ManualResetEventSlim(false);
        using var allowReset = new ManualResetEventSlim(false);
        var vad = new RecordingVadService
        {
            PauseOnResetIndex = 1,
            PauseInsideResetNumberReached = insideReset,
            AllowResetContinue = allowReset,
        };
        var tasks = new TrackingRuntimeTaskTracker();
        using var stopSignal = new AssistantStopSignal();
        var executor = new SerializedVadExecutor(buffer, vad, CreateContext(stopSignal, tasks), observer: null, maxQueuedLiveSamples: 640);

        // Write 4 distinct contiguous frames (each 320 samples = 1280 total > 640 cap).
        var segments = new VadLiveSegment[4];
        for (int i = 0; i < 4; i++)
        {
            float[] frame = Enumerable.Repeat((i + 1) * 0.1f, 320).ToArray();
            var seg = new AudioSegment(1, i * 320L, (i + 1) * 320L);
            AudioWriteResult w = buffer.Processed.Write(frame, in seg);
            segments[i] = new VadLiveSegment(seg, w.TimelineGeneration, HasDiscontinuity: false);
        }

        // Act: Block on Reset #1, enqueue frame 0, Reset #2 (control item!), then frames 1, 2, 3.
        executor.SubmitReset(runInlineIfIdle: false);
        Assert.True(insideReset.Wait(TimeSpan.FromSeconds(5)));

        executor.SubmitLiveSegment(in segments[0], ReadOnlySpan<float>.Empty);
        executor.SubmitReset(runInlineIfIdle: false);
        executor.SubmitLiveSegment(in segments[1], ReadOnlySpan<float>.Empty);
        executor.SubmitLiveSegment(in segments[2], ReadOnlySpan<float>.Empty);
        executor.SubmitLiveSegment(in segments[3], ReadOnlySpan<float>.Empty);

        allowReset.Set();
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));

        // Assert: Control Reset #2 survived; oldest live segments 0 & 1 evicted, newest 2 & 3 executed.
        Assert.Equal(2, vad.ResetCount);
        (AudioSegment Segment, float FirstSample)[] fed = vad.FedChunks.ToArray();
        Assert.Equal(2, fed.Length);
        Assert.Equal(segments[2].Segment, fed[0].Segment);
        Assert.Equal(segments[3].Segment, fed[1].Segment);
    }

    [Fact]
    public async Task DropStaleQueuedWorkAndStopping_ReleasesPendingReplayTokensCleanly()
    {
        // Arrange
        var buffer = new AudioBuffer(16_000);
        using var insideReset = new ManualResetEventSlim(false);
        using var allowReset = new ManualResetEventSlim(false);
        var vad = new RecordingVadService
        {
            PauseOnResetIndex = 1,
            PauseInsideResetNumberReached = insideReset,
            AllowResetContinue = allowReset,
        };
        var observer = new RecordingVadExecutionObserver();
        var tasks = new TrackingRuntimeTaskTracker();
        using var stopSignal = new AssistantStopSignal();
        var executor = new SerializedVadExecutor(buffer, vad, CreateContext(stopSignal, tasks), observer);

        // Act 1: Queue Reset #1 (blocked), stale Replay token 11, Reset #2; drop stale work -> token 11 dropped, Reset #2 kept.
        executor.SubmitReset(runInlineIfIdle: false);
        Assert.True(insideReset.Wait(TimeSpan.FromSeconds(5)));

        executor.SubmitReplay(new VadReplayRequest(new AudioSegment(1, 0, 320), AudioSegment.Empty, ReplayToken: 11));
        executor.SubmitReset(runInlineIfIdle: false);
        executor.DropStaleQueuedWork();

        // Act 2: Queue Replay token 22, then signal stop -> token 22 dropped and OnStateCleared invoked.
        executor.SubmitReplay(new VadReplayRequest(new AudioSegment(1, 0, 320), AudioSegment.Empty, ReplayToken: 22));
        stopSignal.SignalStop();
        allowReset.Set();
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.Equal([11L, 22L], observer.DroppedTokens.ToArray());
        Assert.Equal(1, observer.StateClearedCount);
        Assert.Equal(1, vad.ResetCount);
    }

    [Fact]
    public async Task SubmitResetAndReplay_CoalescingAfterReplayIdleDedupAndWakeAnchorClipping_PreserveExactOrder()
    {
        // Arrange
        var buffer = new AudioBuffer(32_000);
        using var insideReset = new ManualResetEventSlim(false);
        using var allowReset = new ManualResetEventSlim(false);
        var vad = new RecordingVadService
        {
            PauseOnResetIndex = 1,
            PauseInsideResetNumberReached = insideReset,
            AllowResetContinue = allowReset,
        };
        var tasks = new TrackingRuntimeTaskTracker();
        using var stopSignal = new AssistantStopSignal();
        var executor = new SerializedVadExecutor(buffer, vad, CreateContext(stopSignal, tasks));

        float[] pcm = Enumerable.Repeat(0.25f, 960).ToArray();
        var fullSeg = new AudioSegment(1, 0, 960);
        AudioWriteResult w = buffer.Processed.Write(pcm, in fullSeg);

        // Act 1: Idle SubmitReset(runInlineIfIdle: false, coalesceDuplicate: true) x2 must deduplicate into 1 ResetOnly.
        executor.SubmitReset(runInlineIfIdle: false, coalesceDuplicate: true);
        executor.SubmitReset(runInlineIfIdle: false, coalesceDuplicate: true);
        Assert.True(insideReset.Wait(TimeSpan.FromSeconds(5)));

        // Act 2: Queue Reset(coalesce) -> Replay(wakeAnchor=[0..480)) with overlapping trailing [320..960) -> Reset(coalesce).
        // Trailing must be clipped to [480..960), and post-replay Reset(coalesce) must NOT be dropped!
        executor.SubmitReset(runInlineIfIdle: false, coalesceDuplicate: true);
        var replayReq = new VadReplayRequest(new AudioSegment(1, 0, 480), WakeAnchor: new AudioSegment(1, 0, 480), ReplayToken: 55);
        var overlappingTrailing = new VadLiveSegment(new AudioSegment(1, 320, 960), w.TimelineGeneration, HasDiscontinuity: false);
        executor.SubmitReplay(replayReq, trailingSegments: [overlappingTrailing]);
        executor.SubmitReset(runInlineIfIdle: false, coalesceDuplicate: true);
        executor.SubmitReset(runInlineIfIdle: false, coalesceDuplicate: true);

        allowReset.Set();
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));

        // Assert: Resets = initial(1) + pre-replay(1) + replay internal(1) + post-replay(1) = 4; trailing clipped to [480..960).
        Assert.Equal(4, vad.ResetCount);
        (AudioSegment Segment, float FirstSample)[] fed = vad.FedChunks.ToArray();
        Assert.Equal(2, fed.Length);
        Assert.Equal(new AudioSegment(1, 0, 480), fed[0].Segment);
        Assert.Equal(new AudioSegment(1, 480, 960), fed[1].Segment);
    }

    [Fact]
    public async Task ResetState_WhileOwnerActive_DefersTimelineResetAndStateClearedUntilOwnerQuiescent()
    {
        // Arrange
        var buffer = new AudioBuffer(16_000);
        using var insideReset = new ManualResetEventSlim(false);
        using var allowReset = new ManualResetEventSlim(false);
        var vad = new RecordingVadService
        {
            PauseOnResetIndex = 1,
            PauseInsideResetNumberReached = insideReset,
            AllowResetContinue = allowReset,
        };
        var observer = new RecordingVadExecutionObserver();
        var tasks = new TrackingRuntimeTaskTracker();
        using var stopSignal = new AssistantStopSignal();
        var executor = new SerializedVadExecutor(buffer, vad, CreateContext(stopSignal, tasks), observer);

        // Act: Block owner inside Reset #1, call ResetState() concurrently -> OnStateCleared must NOT fire while owner is blocked!
        executor.SubmitReset(runInlineIfIdle: false);
        Assert.True(insideReset.Wait(TimeSpan.FromSeconds(5)));

        executor.ResetState();
        Assert.Equal(0, observer.StateClearedCount);

        allowReset.Set();
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));

        // Assert: Deferred clear executed on serialized owner thread after Reset #1 finished (reset #2 + StateCleared).
        Assert.Equal(1, observer.StateClearedCount);
        Assert.Equal(2, vad.ResetCount);
    }

    [Fact]
    public async Task ObserverCallbackThrows_AndDirectAudioLengthMismatch_NeverStrandExecutorAndFailFastOnBadSpan()
    {
        // Arrange
        var buffer = new AudioBuffer(16_000);
        var vad = new RecordingVadService();
        var observer = new RecordingVadExecutionObserver
        {
            ThrowOnReplayDropped = true,
            ThrowOnAfterLiveFeed = true,
            ThrowOnReplayFeedEnded = true,
        };
        var tasks = new TrackingRuntimeTaskTracker();
        using var stopSignal = new AssistantStopSignal();
        var executor = new SerializedVadExecutor(buffer, vad, CreateContext(stopSignal, tasks), observer);

        float[] pcm = Enumerable.Repeat(0.2f, 320).ToArray();
        var s0 = new AudioSegment(1, 0, 320);
        var s1 = new AudioSegment(1, 320, 640);
        AudioWriteResult w0 = buffer.Processed.Write(pcm, in s0);
        AudioWriteResult w1 = buffer.Processed.Write(pcm, in s1);

        // Act 1: Mismatched directAudio length fails fast.
        Assert.Throws<ArgumentException>(() =>
            executor.SubmitLiveSegment(new VadLiveSegment(s0, w0.TimelineGeneration, HasDiscontinuity: false), pcm.AsSpan(0, 160)));

        // Act 2: Throwing OnAfterLiveFeed must NOT skip updating _hasVadTimeline, so contiguous s1 does NOT reset!
        executor.SubmitLiveSegment(new VadLiveSegment(s0, w0.TimelineGeneration, HasDiscontinuity: false), pcm);
        executor.SubmitLiveSegment(new VadLiveSegment(s1, w1.TimelineGeneration, HasDiscontinuity: false), pcm);
        Assert.Equal(0, vad.ResetCount);
        Assert.Equal(2, vad.FeedCount);

        // Act 3: Throwing OnReplayDropped during dropStaleQueuedWork with an actual queued stale replay must NOT strand SubmitReplay!
        using var insideReset = new ManualResetEventSlim(false);
        using var allowReset = new ManualResetEventSlim(false);
        var blockingVad = new RecordingVadService
        {
            PauseOnResetIndex = 1,
            PauseInsideResetNumberReached = insideReset,
            AllowResetContinue = allowReset,
        };
        var blockingExecutor = new SerializedVadExecutor(buffer, blockingVad, CreateContext(stopSignal, tasks), observer);
        blockingExecutor.SubmitReset(runInlineIfIdle: false);
        Assert.True(insideReset.Wait(TimeSpan.FromSeconds(5)));

        blockingExecutor.SubmitReplay(new VadReplayRequest(s0, WakeAnchor: s0, ReplayToken: 77));
        blockingExecutor.SubmitReplay(new VadReplayRequest(s1, WakeAnchor: s1, ReplayToken: 88), runInlineIfIdle: false, dropStaleQueuedWork: true);
        allowReset.Set();
        await tasks.DrainAllAsync(TimeSpan.FromSeconds(5));

        Assert.Contains(77L, observer.DroppedTokens);
        Assert.Single(observer.CompletedReplays, s1);

        // Act 4: Throwing IRuntimeTaskTracker.Track after Task.Run succeeds MUST NOT clear _ownerActive or allow concurrent VAD calls!
        using var trackResetEntered = new ManualResetEventSlim(false);
        using var trackResetAllow = new ManualResetEventSlim(false);
        var exclusiveVad = new RecordingVadService
        {
            PauseOnResetIndex = 1,
            PauseInsideResetNumberReached = trackResetEntered,
            AllowResetContinue = trackResetAllow,
        };
        var throwingTasks = new TrackingRuntimeTaskTracker { ThrowOnTrack = true };
        var exclusiveExecutor = new SerializedVadExecutor(buffer, exclusiveVad, CreateContext(stopSignal, throwingTasks));
        exclusiveExecutor.SubmitReset(runInlineIfIdle: false);
        Assert.True(trackResetEntered.Wait(TimeSpan.FromSeconds(5)));

        // Submit live segment while background drain owns VAD — must enqueue rather than execute concurrently!
        exclusiveExecutor.SubmitLiveSegment(new VadLiveSegment(s0, w0.TimelineGeneration, HasDiscontinuity: false), pcm);
        Assert.Equal(0, exclusiveVad.FeedCount);

        trackResetAllow.Set();
        await throwingTasks.DrainAllAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(1, exclusiveVad.MaxConcurrentCalls);
        Assert.Equal(1, exclusiveVad.FeedCount);
    }

    private static AssistantContext CreateContext(AssistantStopSignal stopSignal, TrackingRuntimeTaskTracker tasks)
        => new(new PcmFormat(16_000, 1), new ManualTimeProvider(), NullLoggerFactory.Instance, tasks, stopSignal);
}
