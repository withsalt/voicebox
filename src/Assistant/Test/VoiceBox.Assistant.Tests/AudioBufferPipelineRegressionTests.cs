using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Realtime.Buffering;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Pipelines;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class AudioBufferPipelineRegressionTests
{
    [Theory]
    [InlineData(16000, 1, 0, 0, 0, 560_000)]       // 30s baseline + 5s safety margin = 35s
    [InlineData(48000, 2, 0, 0, 0, 3_360_000)]     // 35s * 48kHz * 2ch
    [InlineData(16000, 1, 40_000, 0, 0, 720_000)]  // 40s wakeup pre-roll + 5s margin = 45s
    [InlineData(16000, 1, 0, 36_000, 0, 656_000)]  // 36s listening min + 5s margin = 41s
    [InlineData(16000, 1, 0, 0, 42_000, 752_000)]  // 42s barge-in min + 5s margin = 47s
    public void AudioBufferCapacityCalculator_ConfiguredWindows_IncludesSafetyMarginAboveBaseline(
        int sampleRate,
        int channels,
        int wakeupPreRollMs,
        int listeningMinMs,
        int bargeInMinMs,
        int expectedSamples)
    {
        // Arrange
        var record = new FakeAudioRecordService();
        record.Options.SampleRate = (uint)sampleRate;
        record.Options.ChannelCount = (uint)channels;
        var audioFormat = new AssistantAudioFormat(new AudioRecordInputAdapter(record), sampleRate, channels);
        var options = new VoiceAssistantOptions
        {
            Wakeup = new VoiceAssistantWakeupOptions { PreRoll = TimeSpan.FromMilliseconds(wakeupPreRollMs) },
            ListeningMinDuration = TimeSpan.FromMilliseconds(listeningMinMs),
            BargeIn = new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.FromMilliseconds(bargeInMinMs) },
        };

        // Act
        int actual = AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(audioFormat, options, bargeInOptions: null, singleTalkEffective: false);

        // Assert
        Assert.Equal(expectedSamples, actual);
    }

    [Fact]
    public void AudioBufferCapacityCalculator_WithBargeInOptionsAndSingleTalk_ExpandsCapacityAboveBaseline()
    {
        // Arrange
        var record = new FakeAudioRecordService();
        var audioFormat = new AssistantAudioFormat(new AudioRecordInputAdapter(record), 16000, 1);
        var bargeInTuning = new BargeInTuning { ActiveNearEndWindowMs = 40_000 };
        var bargeInRuntime = BargeInRuntimeOptions.From(new VoiceAssistantBargeInOptions(), audioFormat, identityRequired: false, tuning: bargeInTuning);
        var options = new VoiceAssistantOptions
        {
            Speaker = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(45_000) },
        };

        // Act
        int withBargeIn = AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(
            audioFormat,
            new VoiceAssistantOptions(),
            bargeInRuntime,
            singleTalkEffective: false);
        int withSingleTalk = AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(
            audioFormat,
            options,
            bargeInOptions: null,
            singleTalkEffective: true);

        // Assert
        int expectedBargeIn = checked(bargeInRuntime.ReservoirSamples + bargeInRuntime.DrainTimeoutSamples + 5_000 * 16);
        int expectedSingleTalk = checked((Math.Max(SpeakerDecisionPolicy.AudioRetentionMs, 45_000) + 5_000) * 16);
        Assert.Equal(expectedBargeIn, withBargeIn);
        Assert.Equal(expectedSingleTalk, withSingleTalk);
        Assert.True(withBargeIn > 560_000);
        Assert.True(withSingleTalk > 560_000);
    }

    [Fact]
    public void AudioBufferCapacityCalculator_OverflowingWindow_ThrowsFailFast()
    {
        // Arrange
        var record = new FakeAudioRecordService();
        record.Options.SampleRate = 192_000;
        record.Options.ChannelCount = 8;
        var audioFormat = new AssistantAudioFormat(new AudioRecordInputAdapter(record), 192_000, 8);
        var options = new VoiceAssistantOptions { Wakeup = new VoiceAssistantWakeupOptions { PreRoll = TimeSpan.FromMilliseconds(2_000_000) } };

        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(audioFormat, options, bargeInOptions: null, singleTalkEffective: false));
    }

    [Fact]
    public void BargeInDetector_BackwardGapAndGenerationShift_ResetsConfirmationCleanly()
    {
        // Arrange
        var track = new AudioTrack(16_000);
        var detector = new BargeInDetector(track, minDurationMs: 100, minRms: 0.05f, sampleRate: 16_000, channels: 1, maxPendingSamples: 2000);
        detector.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(100, 0.05f));
        float[] loud = Enumerable.Repeat(0.2f, 2000).ToArray();
        var fullSeg = new AudioSegment(1, 0, 2000);
        track.Write(loud, in fullSeg);

        // Act & Assert 1: Initial confirmation on [100..2000).
        var segA = new AudioSegment(1, 100, 2000);
        Assert.True(detector.AddSegment(in segA));
        Assert.True(detector.IsConfirmationMet);

        // Act & Assert 2: Out-of-order backward gap [0..50) has hole [50..100): must cleanly reset instead of bridging.
        var backwardGap = new AudioSegment(1, 0, 50);
        Assert.False(detector.AddSegment(in backwardGap));
        Assert.False(detector.IsConfirmationMet);
        Assert.Equal(50, detector.CandidateSamples);

        // Act & Assert 3: Re-confirm on [50..1700), then same-epoch discontinuity (new generation) on [1700..1750).
        var contiguous = new AudioSegment(1, 50, 1700);
        Assert.True(detector.AddSegment(in contiguous));
        Assert.True(detector.IsConfirmationMet);

        var discSeg = new AudioSegment(1, 1700, 1750);
        track.Write(Enumerable.Repeat(0.3f, 50).ToArray(), in discSeg, hasDiscontinuity: true);
        Assert.False(detector.AddSegment(in discSeg));
        Assert.False(detector.IsConfirmationMet);
        Assert.Equal(50, detector.CandidateSamples);

        // Act & Assert 4: Track reset invalidates candidate coordinates.
        track.Reset();
        Assert.Equal(AudioSegment.Empty, detector.TakePendingSegmentAndClear());
    }

    [Fact]
    public void BargeInDetector_PeriodicHeadTrimOver300Frames_MaintainsExactRmsWithoutDrift()
    {
        // Arrange: Track capacity (16000) > maxPendingSamples (1000) + frame (100) so O(1) head trim stays on fast path
        // and triggers periodic exact drift refresh (>256 trims).
        var track = new AudioTrack(16_000);
        var detector = new BargeInDetector(track, minDurationMs: 50, minRms: 0.05f, sampleRate: 16_000, channels: 1, maxPendingSamples: 1000);
        detector.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(50, 0.05f));

        // Act
        long cursor = 0;
        for (int i = 0; i < 320; i++)
        {
            float amp = i < 280 ? 0.01f : 0.2f;
            float[] frame = Enumerable.Repeat(amp, 100).ToArray();
            var seg = new AudioSegment(1, cursor, cursor + 100);
            cursor += 100;
            track.Write(frame, in seg);
            _ = detector.AddSegment(in seg);
        }

        // Assert
        Assert.True(detector.IsConfirmationMet);
        Assert.Equal(1000, detector.CandidateSamples);
        Assert.InRange(detector.ComputeRms(), 0.1999, 0.2001);
        Assert.Equal(new AudioSegment(1, cursor - 1000, cursor), detector.TakePendingSegmentAndClear());
    }

    [Fact]
    public async Task RecognitionSession_SlowFinishAfterRingWraparound_PreservesHotCachedConversationAudio()
    {
        // Arrange: Small 1000-sample track; gate FinishSessionAsync so the ring wraps around twice WHILE Finish is in flight.
        var track = new AudioTrack(1000);
        var finishEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var allowFinish = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var provider = new RecordingControlledAsr { FinishEntered = finishEntered, AllowFinish = allowFinish };
        var session = new RecognitionSession(turnId: 1, operationId: 1, track, captureAudio: true);
        Assert.True(session.TryAttach("snap-1"));
        Assert.True(session.TryStartFeeding(provider));

        float[] utterance = Enumerable.Range(1, 800).Select(static i => i * 0.001f).ToArray();
        var seg = new AudioSegment(1, 0, 800);
        track.Write(utterance, in seg);
        Assert.True(session.TryAdvanceAudio(in seg));
        await provider.WaitForSamplesAsync("snap-1", 800, TimeSpan.FromSeconds(5));

        // Act: Drain feed loop, start slow FinishSessionAsync, overwrite the entire 1000-sample ring twice while Finish is blocked, then finish.
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        Task<AsrResult?> slowFinish = provider.FinishSessionAsync("snap-1", CancellationToken.None);
        await finishEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        var overwrite1 = new AudioSegment(1, 800, 1800);
        var overwrite2 = new AudioSegment(1, 1800, 2800);
        track.Write(Enumerable.Repeat(-9f, 1000).ToArray(), in overwrite1);
        track.Write(Enumerable.Repeat(-8f, 1000).ToArray(), in overwrite2);
        Assert.True(track.GetBounds().RetainedStartSample >= 1800);

        allowFinish.TrySetResult();
        AsrResult? finishResult = await slowFinish.WaitAsync(TimeSpan.FromSeconds(5));
        ReadOnlyMemory<float> snapshot = session.TakeAudioSnapshot();
        session.MarkTerminal();

        // Assert: Hot-cache snapshot captured on FeedAudio remains bit-exact despite ring eviction during slow Finish.
        Assert.Equal("ok", finishResult?.Text);
        Assert.Equal(utterance, snapshot.ToArray());
    }

    [Fact]
    public async Task RecognitionSession_DiscontinuitySkippedFrames_NeverFeedsGapSamplesToAsr()
    {
        // Arrange
        var track = new AudioTrack(4096);
        var provider = new RecordingControlledAsr();
        var session = new RecognitionSession(turnId: 1, operationId: 1, track);
        Assert.True(session.TryAttach("gap-1"));
        Assert.True(session.TryStartFeeding(provider));

        var seg1 = new AudioSegment(1, 0, 320);
        var skipped = new AudioSegment(1, 320, 640);
        var seg2 = new AudioSegment(1, 640, 960);
        AudioWriteResult w1 = track.Write(Enumerable.Repeat(0.25f, 320).ToArray(), in seg1);

        // Act: Feed seg1 on generation 1, then a same-epoch discontinuity frame [320..640) is skipped, then feed seg2 on generation 2.
        Assert.True(session.TryAdvanceAudio(in seg1, w1.TimelineGeneration));
        await provider.WaitForSamplesAsync("gap-1", 320, TimeSpan.FromSeconds(5));

        _ = track.Write(Enumerable.Repeat(9.99f, 320).ToArray(), in skipped, hasDiscontinuity: true);
        AudioWriteResult w2 = track.Write(Enumerable.Repeat(0.75f, 320).ToArray(), in seg2);
        Assert.True(w2.TimelineGeneration > w1.TimelineGeneration);
        Assert.True(session.TryAdvanceAudio(in seg2, w2.TimelineGeneration));
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();

        // Assert
        Assert.Null(session.AudioFeedFailure);
        float[] fed = provider.GetAllSamples("gap-1");
        Assert.Equal(640, fed.Length);
        Assert.All(fed.Take(320), static s => Assert.Equal(0.25f, s));
        Assert.All(fed.Skip(320), static s => Assert.Equal(0.75f, s));
    }

    [Theory]
    [InlineData(AudioReadStatus.Overrun)]
    [InlineData(AudioReadStatus.EpochChanged)]
    [InlineData(AudioReadStatus.Discontinuity)]
    public async Task RecognitionSession_TrackReadFailure_SetsAudioFeedFailureFailFast(AudioReadStatus expectedFailure)
    {
        // Arrange: Small 1024-sample track; pause feed on chunk 1 so chunk 2 fails with Overrun, EpochChanged, or Discontinuity.
        var track = new AudioTrack(1024);
        var provider = new RecordingControlledAsr();
        using var pauseChunk1 = new ManualResetEventSlim(false);
        var enteredChunk1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int calls = 0;
        provider.OnFeedAudio = _ =>
        {
            if (Interlocked.Increment(ref calls) == 1)
            {
                enteredChunk1.TrySetResult();
                pauseChunk1.Wait(TimeSpan.FromSeconds(5));
            }
        };

        var session = new RecognitionSession(turnId: 1, operationId: 1, track);
        var seg1 = new AudioSegment(1, 0, 256);
        var seg2 = new AudioSegment(1, 256, 512);
        AudioWriteResult w1 = track.Write(Enumerable.Repeat(0.1f, 256).ToArray(), in seg1);
        AudioWriteResult w2 = track.Write(Enumerable.Repeat(0.2f, 256).ToArray(), in seg2);

        Assert.True(session.TryAttach("fail-1"));
        Assert.True(session.TryStartFeeding(provider));
        Assert.True(session.TryAdvanceAudio(in seg1, w1.TimelineGeneration));
        Assert.True(session.TryAdvanceAudio(in seg2, w2.TimelineGeneration));
        await enteredChunk1.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Act: Invalidate seg2 in AudioTrack without ClearPendingAudio before releasing feed loop.
        if (expectedFailure == AudioReadStatus.Overrun)
        {
            var evict1 = new AudioSegment(1, 512, 1536);
            var evict2 = new AudioSegment(1, 1536, 2560);
            track.Write(Enumerable.Repeat(0.9f, 1024).ToArray(), in evict1);
            track.Write(Enumerable.Repeat(0.9f, 1024).ToArray(), in evict2);
        }
        else if (expectedFailure == AudioReadStatus.EpochChanged)
        {
            var newEpoch = new AudioSegment(2, 0, 256);
            track.Write(Enumerable.Repeat(0.9f, 256).ToArray(), in newEpoch);
        }
        else
        {
            var disc = new AudioSegment(1, 512, 768);
            track.Write(Enumerable.Repeat(0.9f, 256).ToArray(), in disc, hasDiscontinuity: true);
        }

        pauseChunk1.Set();
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();

        // Assert: Feed loop must fail-fast with InvalidOperationException describing the exact AudioReadStatus.
        InvalidOperationException failure = Assert.IsType<InvalidOperationException>(session.AudioFeedFailure);
        Assert.Contains(expectedFailure.ToString(), failure.Message, StringComparison.Ordinal);
    }

    [Fact]
    public async Task RecognitionSession_ClearPendingAudioDuringConcurrentTrackReset_DoesNotFaultAndDeliversSubsequentAudio()
    {
        // Arrange
        var track = new AudioTrack(16_000);
        var provider = new RecordingControlledAsr();
        using var pauseChunk1 = new ManualResetEventSlim(false);
        var enteredChunk1 = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int feedCalls = 0;
        provider.OnFeedAudio = _ =>
        {
            if (Interlocked.Increment(ref feedCalls) == 1)
            {
                enteredChunk1.TrySetResult();
                pauseChunk1.Wait(TimeSpan.FromSeconds(5));
            }
        };

        var session = new RecognitionSession(turnId: 1, operationId: 1, track);
        var initialSeg = new AudioSegment(1, 0, 8192);
        track.Write(Enumerable.Repeat(0.1f, 8192).ToArray(), in initialSeg);
        Assert.True(session.TryAttachInitialSegment(in initialSeg));
        Assert.True(session.TryAttach("clear-reset-1"));
        Assert.True(session.TryStartFeeding(provider));
        await enteredChunk1.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Act: Clear pending audio AND reset track simultaneously while chunk 1 is finishing.
        session.ClearPendingAudio();
        track.Reset();
        var postClearSeg = new AudioSegment(2, 0, 64);
        AudioWriteResult postWrite = track.Write(Enumerable.Repeat(0.9f, 64).ToArray(), in postClearSeg);
        Assert.True(session.TryAdvanceAudio(in postClearSeg, postWrite.TimelineGeneration));

        pauseChunk1.Set();
        await session.BeginFinishAndDrainAsync(provider, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();

        // Assert
        Assert.Null(session.AudioFeedFailure);
        float[] fed = provider.GetAllSamples("clear-reset-1");
        Assert.Equal(4096 + 64, fed.Length);
        Assert.All(fed.Skip(4096), static s => Assert.Equal(0.9f, s));
    }

    [Fact]
    public void CaptureConversationPipeline_FirstNormalFrameAndRestart_DoesNotEmitSpuriousDiscontinuity()
    {
        // Arrange
        var audioBuffer = new AudioBuffer(16_000);
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var gate = new InputGate();
        gate.Open();
        var startupGuard = new PlaybackStartupGuard();
        var speakerGate = new VadSpeakerGate(null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, 0, 0f, nearEnd: null, speakerGate);
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(audioBuffer.Processed, 100, 0.01f, 16000, 1),
            new BargeInConfirmationSettings(100, 0.01f),
            null,
            stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        var vad = new FakeVadService();
        var pipeline = new CaptureConversationPipeline(
            audioBuffer,
            wakeup: null,
            gate,
            vad,
            conversation,
            lifecycle,
            startupGuard,
            mailbox,
            ingress,
            nearEnd: null,
            NullLogger.Instance);

        float[] pcm = Enumerable.Repeat(0.2f, 320).ToArray();

        // Act & Assert 1: Cold start frame 0 (TimelineReset=true on empty track) must NOT trigger discontinuity reset.
        var range0 = new CaptureRange(1, 1, 1, 0, 320, 1);
        var seg0 = AudioSegment.From(in range0);
        AudioWriteResult w0 = audioBuffer.Processed.Write(pcm, in seg0);
        Assert.True(w0.TimelineReset);
        var frame0 = new ProcessedCaptureFrame(range0, 16000, 1, pcm, 0, HasDiscontinuity: false);
        pipeline.OnProcessedCapture(in frame0, in w0);
        Assert.Equal(0, vad.ResetCount);
        Assert.Equal(1, vad.PredictCount);

        // Act & Assert 2: Mid-run gap MUST trigger Reset().
        var rangeGap = new CaptureRange(1, 2, 2, 640, 960, 2);
        var segGap = AudioSegment.From(in rangeGap);
        AudioWriteResult wGap = audioBuffer.Processed.Write(pcm, in segGap);
        Assert.True(wGap.TimelineReset);
        var frameGap = new ProcessedCaptureFrame(rangeGap, 16000, 1, pcm, 0, HasDiscontinuity: false);
        pipeline.OnProcessedCapture(in frameGap, in wGap);
        Assert.Equal(1, vad.ResetCount);

        // Act & Assert 3: Lifecycle stop + restart first normal frame must NOT trigger spurious reset.
        pipeline.ResetState();
        audioBuffer.Reset();
        var rangeRestart = new CaptureRange(2, 1, 1, 0, 320, 3);
        var segRestart = AudioSegment.From(in rangeRestart);
        AudioWriteResult wRestart = audioBuffer.Processed.Write(pcm, in segRestart);
        Assert.True(wRestart.TimelineReset);
        Assert.True(wRestart.TimelineGeneration > 1);
        var frameRestart = new ProcessedCaptureFrame(rangeRestart, 16000, 1, pcm, 0, HasDiscontinuity: false);
        pipeline.OnProcessedCapture(in frameRestart, in wRestart);
        Assert.Equal(1, vad.ResetCount);
        Assert.Equal(3, vad.PredictCount);
    }

    [Fact]
    public void CaptureConversationPipeline_PredictThrows_ResetsVadAndRecoversOnNextContiguousAndNewEpochFrames()
    {
        // Arrange
        var audioBuffer = new AudioBuffer(16_000);
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var gate = new InputGate();
        gate.Open();
        var startupGuard = new PlaybackStartupGuard();
        var speakerGate = new VadSpeakerGate(null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, 0, 0f, nearEnd: null, speakerGate);
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(audioBuffer.Processed, 100, 0.01f, 16000, 1),
            new BargeInConfirmationSettings(100, 0.01f),
            null,
            stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        var vad = new StrictContiguityThrowingOnceVad();
        var pipeline = new CaptureConversationPipeline(
            audioBuffer,
            wakeup: null,
            gate,
            vad,
            conversation,
            lifecycle,
            startupGuard,
            mailbox,
            ingress,
            nearEnd: null,
            NullLogger.Instance);

        float[] pcm = Enumerable.Repeat(0.2f, 320).ToArray();

        // Act & Assert 1: Frame 0 throws AFTER anchoring internal VAD timeline; pipeline must call Reset().
        var r0 = new CaptureRange(1, 1, 1, 0, 320, 1);
        var s0 = AudioSegment.From(in r0);
        AudioWriteResult w0 = audioBuffer.Processed.Write(pcm, in s0);
        pipeline.OnProcessedCapture(new ProcessedCaptureFrame(r0, 16000, 1, pcm, 0, false), in w0);
        Assert.Equal(1, vad.ResetCount);

        // Act & Assert 2: Frame 1 recovers cleanly without an extra spurious reset (ResetCount remains 1).
        var r1 = new CaptureRange(1, 2, 2, 640, 960, 2);
        var s1 = AudioSegment.From(in r1);
        AudioWriteResult w1 = audioBuffer.Processed.Write(pcm, in s1);
        pipeline.OnProcessedCapture(new ProcessedCaptureFrame(r1, 16000, 1, pcm, 0, false), in w1);
        Assert.Equal(1, vad.SuccessfulPredicts);
        Assert.Equal(1, vad.ResetCount);

        // Act & Assert 3: Frame 2 switches stream epoch -> triggers ResetCount == 2 and succeeds cleanly.
        var r2 = new CaptureRange(2, 3, 3, 0, 320, 3);
        var s2 = AudioSegment.From(in r2);
        AudioWriteResult w2 = audioBuffer.Processed.Write(pcm, in s2);
        pipeline.OnProcessedCapture(new ProcessedCaptureFrame(r2, 16000, 1, pcm, 0, false), in w2);
        Assert.Equal(2, vad.ResetCount);
        Assert.Equal(2, vad.SuccessfulPredicts);
    }

    [Fact]
    public async Task CaptureConversationPipeline_EmptyReplayWithValidWakeAnchor_ReleasesMuteClipsDeferredAndTracksTimeline()
    {
        // Arrange: Use a real WakeupSessionGate with FakeWakeupService to enter in-session wakeup deferral,
        // then complete the wakeup with AudioSegment.Empty replay + valid wakeAnchor [0..640).
        var audioBuffer = new AudioBuffer(16_000);
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        stateStore.Publish(TurnState.Initial with
        {
            ConversationState = AssistantState.Listening,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            TurnId = 1,
        });
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var gate = new InputGate();
        gate.Open();
        var startupGuard = new PlaybackStartupGuard();
        var speakerGate = new VadSpeakerGate(null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, 0, 0f, nearEnd: null, speakerGate);
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(audioBuffer.Processed, 100, 0.01f, 16000, 1),
            new BargeInConfirmationSettings(100, 0.01f),
            null,
            stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        var vad = new RecordingSegmentsVad();
        var wakeupService = new FakeWakeupService();
        var record = new FakeAudioRecordService();
        var audioFormat = new AssistantAudioFormat(new AudioRecordInputAdapter(record), 16000, 1);
        using var wakeupGate = WakeupSessionGate.Create(
            wakeupService,
            audioFormat,
            new VoiceAssistantOptions { Wakeup = new VoiceAssistantWakeupOptions { PreRoll = TimeSpan.FromMilliseconds(500) } },
            speakerEvidence: null,
            TimeProvider.System,
            NullLogger.Instance);
        wakeupGate.Start();
        var pipeline = new CaptureConversationPipeline(
            audioBuffer,
            wakeupGate,
            gate,
            vad,
            conversation,
            lifecycle,
            startupGuard,
            mailbox,
            ingress,
            nearEnd: null,
            NullLogger.Instance,
            tasks);

        // Act 1: Initial wakeup enters continuous conversation mode on [0..320), then in-session wakeup on [320..960).
        wakeupService.EmitOnNextFeed = true;
        float[] initPcm = Enumerable.Repeat(0.05f, 320).ToArray();
        var rInit = new CaptureRange(1, 1, 1, 0, 320, 1);
        var sInit = AudioSegment.From(in rInit);
        AudioWriteResult wInit = audioBuffer.Processed.Write(initPcm, in sInit);
        pipeline.OnProcessedCapture(new ProcessedCaptureFrame(rInit, 16000, 1, initPcm, 0, false), in wInit);

        int resetsAfterInitial = vad.ResetCount;
        int predictedAfterInitial = vad.PredictedSegments.Count;

        // Trigger in-session wakeup on [320..960) -> enters deferred queue.
        wakeupService.EmitOnNextFeed = true;
        float[] wakePcm = Enumerable.Repeat(0.1f, 640).ToArray();
        var r0 = new CaptureRange(1, 2, 2, 320, 960, 2);
        var s0 = AudioSegment.From(in r0);
        AudioWriteResult w0 = audioBuffer.Processed.Write(wakePcm, in s0);
        pipeline.OnProcessedCapture(new ProcessedCaptureFrame(r0, 16000, 1, wakePcm, 0, false), in w0);

        // Queue a contiguous deferred frame [960..1280); wakeAnchor [320..1120) overlaps its prefix so it clips to [1120..1280).
        float[] deferredPcm = Enumerable.Repeat(0.2f, 320).ToArray();
        var r1 = new CaptureRange(1, 3, 3, 960, 1280, 3);
        var s1 = AudioSegment.From(in r1);
        AudioWriteResult w1 = audioBuffer.Processed.Write(deferredPcm, in s1);
        Assert.False(w1.TimelineReset);
        pipeline.OnProcessedCapture(new ProcessedCaptureFrame(r1, 16000, 1, deferredPcm, 0, false), in w1);

        // Complete wakeup with empty replaySegment + valid wakeAnchor [320..1120) and active mute token.
        var wakeAnchor = new AudioSegment(1, 320, 1120);
        long muteToken = ingress.ResetAfterWakeupInterrupt(muteUntilWakeupReplay: true);
        Assert.True(ingress.IsWakeupReplayTokenCurrent(muteToken));
        pipeline.CompleteInSessionWakeup(wakeupSequence: 1, replaySegment: AudioSegment.Empty, wakeAnchor: wakeAnchor, replayToken: muteToken);

        await WaitUntilAsync(() => vad.PredictedSegments.Count > predictedAfterInitial, TimeSpan.FromSeconds(5));
        await tasks.WaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));

        // Assert 1: Mute released, exactly 1 reset for empty replay, deferred frame clipped to [1120..1280) with no extra reset.
        Assert.False(ingress.IsWakeupReplayTokenCurrent(muteToken));
        Assert.Equal(resetsAfterInitial + 1, vad.ResetCount);
        Assert.Equal(new AudioSegment(1, 1120, 1280), vad.PredictedSegments[^1]);

        // Act 2: Contiguous frame [1280..1600) must NOT trigger a reset, while gapped frame [1920..2240) MUST trigger a reset.
        float[] nextPcm = Enumerable.Repeat(0.3f, 320).ToArray();
        var r2 = new CaptureRange(1, 4, 4, 1280, 1600, 4);
        var s2 = AudioSegment.From(in r2);
        AudioWriteResult w2 = audioBuffer.Processed.Write(nextPcm, in s2);
        pipeline.OnProcessedCapture(new ProcessedCaptureFrame(r2, 16000, 1, nextPcm, 0, false), in w2);
        Assert.Equal(resetsAfterInitial + 1, vad.ResetCount);
        Assert.Equal(new AudioSegment(1, 1280, 1600), vad.PredictedSegments[^1]);

        var r3 = new CaptureRange(1, 5, 5, 1920, 2240, 5);
        var s3 = AudioSegment.From(in r3);
        AudioWriteResult w3 = audioBuffer.Processed.Write(nextPcm, in s3);
        pipeline.OnProcessedCapture(new ProcessedCaptureFrame(r3, 16000, 1, nextPcm, 0, false), in w3);
        Assert.Equal(resetsAfterInitial + 2, vad.ResetCount);
        Assert.Equal(new AudioSegment(1, 1920, 2240), vad.PredictedSegments[^1]);
    }

    [Fact]
    public void NearEndCaptureState_SuppressedSameEpochDiscontinuity_AdvancesWatermarkPastSkippedFrame()
    {
        // Arrange
        var capture = new NearEndCaptureState();
        var origin = new NearEndCaptureState.SpeechOrigin(StreamEpoch: 1, EarliestEndpointSample: 0);
        capture.Start(turnId: 4, streamEpoch: 1, firstFeedSample: 320, speechDurationMs: 100, preRollSource: "main", preRollSamples: 320, in origin);

        // Act: Same-epoch discontinuity frame [320, 640) observed while AdvanceFromRecognitionAudio is suppressed.
        capture.RebaseDirectFeedOnDiscontinuity(streamEpoch: 1, endSample: 640);
        long watermarkAfterRebase = capture.DirectFeedNextSample;
        var nextObs = new MainAudioObservation(Generation: 2, TrackGeneration: 2, StreamEpoch: 1, StartSample: 640, EndSample: 960, HasDiscontinuity: false);
        NearEndCaptureState.FeedDecision decision = capture.ReserveFeed(in nextObs, currentGeneration: 2, currentStreamEpoch: 1);

        // Assert
        Assert.Equal(640, watermarkAfterRebase);
        Assert.Equal(960, capture.DirectFeedNextSample);
        Assert.True(decision.Handled);
        Assert.True(decision.Reservation.IsValid);
        Assert.Equal(640, decision.Reservation.StartSample);
        Assert.Equal(960, decision.Reservation.EndSampleExclusive);
    }

    [Fact]
    public void NearEndCaptureState_PlanCommitWithStep6DowngradedInitialSegment_RebasesToTimelineEnd()
    {
        // Arrange
        var plan = new NearEndCapturePlan(
            StreamEpoch: 1,
            StartSample: 0,
            Source: "main-timeline",
            EndpointVadCandidate: false,
            PreferEndpointVadStart: false,
            Ready: true);
        var selection = new ActiveNearEndPreRollSelection("main-timeline", 320, 1, 0, 320, 0, 320);
        var lease = new NearEndConfirmationLease(
            OperationId: 10,
            CandidateId: default,
            OwnerTurnId: 1,
            CapturePlan: plan,
            Selection: selection,
            InitialSegment: new AudioSegment(1, 0, 320),
            InitialTrackGeneration: 1,
            Decision: default,
            EndpointVadCandidate: false,
            IdentityRequired: false,
            IdentityAuthorized: false,
            SpeakerResult: default);

        // Act: Even when _timeline.TrackGeneration hasn't caught up yet (still 1), Step 6 initialSegmentDowngraded=true forces rebase.
        NearEndCaptureState.CommitIntent intent = NearEndCaptureState.PlanCommit(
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

        // Assert
        Assert.False(intent.IsPending);
        Assert.True(intent.RebasedAfterStreamEpochChange);
        Assert.Equal(640, intent.FirstFeedSample);
    }

    [Fact]
    public async Task NearEndCoordinator_DtdBeforeVad_PendingCaptureActivatesOnEndpointSpeechAndFeedsPreRollToAsr()
    {
        // Arrange: Wire real AudioTrack + NearEndCoordinator + RecognitionPipeline + RecordingControlledAsr with active playback.
        var track = new AudioTrack(48_000);
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService { AutoCompletePlayback = false };
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        var stateStore = new TurnStateStore();
        stateStore.Publish(TurnState.Initial with { ConversationState = AssistantState.Speaking, TurnId = 1 });
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(track, 100, 0.01f, 16000, 1),
            new BargeInConfirmationSettings(100, 0.01f),
            null,
            stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var asr = new RecordingControlledAsr();
        var recognition = new RecognitionPipeline(asr, mailbox, track, NullLogger.Instance);
        var tts = new FakeTtsService();
        using var playback = new SpeechPlaybackCoordinator(
            tts,
            frontend.Output,
            new PlaybackStartupGuard(),
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackPreRoll = TimeSpan.Zero, PlaybackTailBuffer = TimeSpan.Zero },
            16000,
            1);
        using var playCts = new CancellationTokenSource();
        Task playbackLoop = playback.Start(playCts.Token);
        _ = await playback.EnqueueSpeechAsync("播报中", SpeechQueuePosition.Tail, CancellationToken.None);
        await WaitUntilAsync(() => play.IsPlaying, TimeSpan.FromSeconds(5));

        var dtdDecision = new BargeInDecision(
            BargeInAction.Interrupt,
            FrameCount: 8,
            AcceptedFrameCount: 8,
            RejectedFrameCount: 0,
            EchoLikeFrameCount: 0,
            TotalDurationMs: 160,
            AcceptedDurationMs: 160,
            RequiredDurationMs: 100,
            ScoreDurationMs: 160,
            PeakScoreDurationMs: 160,
            LastFrameRms: 0.3,
            LastRequiredRms: 0.01,
            MinRequiredRms: 0.01,
            MaxRequiredRms: 0.01,
            Reason: "test-interrupt",
            StreamEpoch: 1,
            StartSample: 29_600,
            EndSampleExclusive: 32_000,
            LatestFrameAccepted: true);
        using var detector = new FixedDecisionBargeInDetector(dtdDecision);
        // Decision history window = 500ms (8000 samples) + 25ms pre-roll (400 samples) -> plan.StartSample = 23_600.
        // Endpoint VAD arrives after TryCommit with [26_000..32_000) (age 6000 <= 8000) and activates pending capture.
        var bargeInTuning = new BargeInTuning
        {
            PlaybackMaxCandidateMs = 500,
            ActiveNearEndWindowMs = 150,
            ActiveNearEndPreRollMs = 25,
            PlaybackRecognitionAudioLimitMs = 1000,
        };
        NearEndCoordinator nearEnd = NearEndCoordinator.Create(
            new VoiceAssistantBargeInOptions { MinDuration = TimeSpan.FromMilliseconds(100), MinRms = 0.01f, StartupGuard = TimeSpan.Zero },
            track,
            conversation,
            detector,
            audioFormat,
            mailbox,
            recognition,
            playback,
            lifecycle,
            NullLogger.Instance,
            tuning: bargeInTuning);

        // Write 32000 samples: [0..23600)=0.11f, [23600..26000)=0.44f (pre-roll history), [26000..32000)=0.77f (endpoint speech).
        float[] pcm = new float[32_000];
        Array.Fill(pcm, 0.11f, 0, 23_600);
        Array.Fill(pcm, 0.44f, 23_600, 2_400);
        Array.Fill(pcm, 0.77f, 26_000, 6_000);
        var fullSeg = new AudioSegment(1, 0, 32_000);
        AudioWriteResult written = track.Write(pcm, in fullSeg);
        _ = nearEnd.ObserveRecognitionAudio(in fullSeg, written.TimelineGeneration, hasDiscontinuity: false);

        // Act 1: Endpoint VAD announces SpeechStarted without sample location yet -> PreferEndpointVadStart=true when DTD confirms.
        nearEnd.ObserveEndpointSpeechStarted();
        var duplexRange = new CaptureRange(1, 1, 1, 31_680, 32_000, 1);
        var tl = CaptureSignalTimeline.FromWholeBuffer(in duplexRange, 320);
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
        nearEnd.ObserveDuplexAudio(
            in duplexFrame,
            playbackStartupGuardActive: false,
            latestNearEndSpeech: true,
            acousticPathChangeGuardActive: false,
            out _,
            out _);

        Assert.True(nearEnd.TryAcquire(operationId: 1, out NearEndConfirmationLease lease));
        Assert.True(lease.CapturePlan.PreferEndpointVadStart);
        Assert.Equal(23_600, lease.CapturePlan.StartSample);

        // Control plane transitions to Listening(turnId: 2), opens ASR session, and commits lease -> enters PendingCapture.
        stateStore.Publish(TurnState.Initial with { ConversationState = AssistantState.Listening, TurnId = 2 });
        RecognitionSession session = recognition.OpenSession(
            turnId: 2,
            operationId: 2,
            CancellationToken.None,
            AudioSegment.Empty,
            expectedTrackGeneration: 0,
            out bool capacityOverflow)!;
        Assert.False(capacityOverflow);
        Assert.True(session.TryAttach("rec-1"));
        Assert.True(session.TryStartFeeding(asr));
        Assert.True(nearEnd.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));
        Assert.True(nearEnd.HasActiveCapture);
        Assert.Equal(2, nearEnd.GetDiagnosticSnapshot().ActiveTurnId);
        // Capture is still Pending waiting for endpoint VAD start location: zero samples have been fed to ASR yet.
        Assert.Empty(asr.GetAllSamples("rec-1"));

        // Act 2: Endpoint VAD locates speech at [26000..32000) -> activates pending capture and feeds [23600..32000) (2400 pre-roll + 6000 speech).
        var endpointSpeechSeg = new AudioSegment(1, 26_000, 32_000);
        nearEnd.ObserveEndpointSpeechSegment(in endpointSpeechSeg);
        await asr.WaitForSamplesAsync("rec-1", 8_400, TimeSpan.FromSeconds(5));

        // Assert
        Assert.True(nearEnd.HasActiveCapture);
        Assert.Equal(2, nearEnd.GetDiagnosticSnapshot().ActiveTurnId);
        float[] fed = asr.GetAllSamples("rec-1");
        Assert.Equal(8_400, fed.Length);
        Assert.All(fed.Take(2_400), static s => Assert.Equal(0.44f, s));
        Assert.All(fed.Skip(2_400), static s => Assert.Equal(0.77f, s));

        play.CompletePlayback();
        await playback.StopAsync();
        playCts.Cancel();
        await playbackLoop.WaitAsync(TimeSpan.FromSeconds(5));
        await session.BeginFinishAndDrainAsync(asr, TimeSpan.FromSeconds(5), CancellationToken.None);
        session.MarkTerminal();
    }

    [Fact]
    public async Task AssistantLifecycle_StopWhileAsrFeedLoopActive_QuiescesBeforeAudioBufferResetWithoutFault()
    {
        // Arrange: Block inside ASR.FeedAudio and signal CancelSessionAsync deterministically so we prove
        // StopRuntimeAsync waits for RecognitionSession._feedTask BEFORE AudioBuffer.Reset() without any sleep.
        var enteredFeed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var cancelCalled = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        using var allowFeedReturn = new ManualResetEventSlim(false);
        var asr = new BlockingFeedAsrService(enteredFeed, cancelCalled, allowFeedReturn);
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var faults = new List<AssistantFaultedEventArgs>();

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseOptions(o =>
            {
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0;
            })
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .Build();
        assistant.Faulted += (_, e) => faults.Add(e);

        await assistant.StartAsync();

        // Feed two 4096-sample chunks so feed loop pauses on chunk 1 with chunk 2 still pending in channel.
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(Enumerable.Repeat(0.2f, 4096).ToArray());
        vad.EmitSpeaking(Enumerable.Repeat(0.3f, 4096).ToArray());
        await enteredFeed.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Act: Start StopAsync and deterministically wait until StopModulesAsync has stopped capture;
        // StopAsync is now blocked waiting for RecognitionSession._feedTask BEFORE AudioBuffer.Reset().
        Task stopTask = assistant.StopAsync();
        await WaitUntilAsync(() => record.StopCount >= 1, TimeSpan.FromSeconds(5));
        Assert.False(stopTask.IsCompleted);

        allowFeedReturn.Set();
        await stopTask.WaitAsync(TimeSpan.FromSeconds(5));
        await cancelCalled.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: Zero spurious AudioBuffer-empty faults and clean Stopped terminal state.
        Assert.Empty(faults);
        Assert.Equal(AssistantState.Stopped, assistant.State);
    }

    [Fact]
    public void SpeechBoundaryIngress_MutedDuringWakeupReplay_BlocksNearEndUntilReleased()
    {
        // Arrange
        var track = new AudioTrack(16_000);
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        var stateStore = new TurnStateStore();
        stateStore.Publish(TurnState.Initial with { ConversationState = AssistantState.Speaking, TurnId = 1 });
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(track, 100, 0.01f, 16000, 1),
            new BargeInConfirmationSettings(100, 0.01f),
            null,
            stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var recognition = new RecognitionPipeline(new FakeAsrService(), mailbox, track, NullLogger.Instance);
        using var playback = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            frontend.Output,
            new PlaybackStartupGuard(),
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackPreRoll = TimeSpan.Zero, PlaybackTailBuffer = TimeSpan.Zero },
            16000,
            1);
        using var detector = new NoOpPlaybackBargeInDetector();
        NearEndCoordinator nearEnd = NearEndCoordinator.Create(
            new VoiceAssistantBargeInOptions(),
            track,
            conversation,
            detector,
            audioFormat,
            mailbox,
            recognition,
            playback,
            lifecycle,
            NullLogger.Instance);

        var seg = new AudioSegment(1, 0, 320);
        AudioWriteResult written = track.Write(Enumerable.Repeat(0.2f, 320).ToArray(), in seg);
        _ = nearEnd.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);

        var speakerGate = new VadSpeakerGate(null, mailbox, tasks, lifecycle, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, 0, 0f, nearEnd, speakerGate);
        var speakingArgs = new VadSpeechEventArgs(VadSpeechEventKind.Speaking, seg, seg, TimeSpan.Zero);

        // Act & Assert 1: While muted for wakeup replay, OnSpeaking must NOT notify NearEndCoordinator.
        long muteToken = ingress.ResetAfterWakeupInterrupt(muteUntilWakeupReplay: true);
        ingress.OnSpeaking(this, speakingArgs);
        Assert.False(nearEnd.GetProcessingState().HasPendingCandidate);

        // Act & Assert 2 (positive control): Once mute is released, the exact same OnSpeaking MUST create a NearEnd candidate.
        ingress.ReleaseWakeupReplayMute(muteToken);
        ingress.OnSpeaking(this, speakingArgs);
        Assert.True(nearEnd.GetProcessingState().HasPendingCandidate);
    }

    [Fact]
    public async Task FakeAudioRecordService_EmitBeforeStartAndAfterStop_KeepsTimelineAlignedWithFrontend()
    {
        // Arrange
        using var harness = new TestAssistantHarness(configureOptions: o =>
        {
            o.ListeningMinDuration = TimeSpan.Zero;
            o.ListeningMinRms = 0;
        });
        harness.Asr.ResultText = "对齐成功";
        var spoke = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.UserSpoke += (_, e) => spoke.TrySetResult(e.Text);

        // Act 1: Emit data BEFORE StartAsync -> must not advance record cursor ahead of SplitAssistantAudioFrontend.
        Assert.Equal(AudioSegment.Empty, harness.Record.EmitData(Enumerable.Repeat(0.99f, 640).ToArray()));

        await harness.Assistant.StartAsync();

        // Act 2: Emit real utterance while running -> coordinates must align exactly with AudioTrack.
        float[] speech = Enumerable.Repeat(0.35f, 1600).ToArray();
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(speech);
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(100));

        string text = await spoke.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync();

        // Act 3: Emit data AFTER StopAsync -> must return empty without throwing.
        Assert.Equal(AudioSegment.Empty, harness.Record.EmitData(Enumerable.Repeat(0.88f, 320).ToArray()));

        // Assert
        Assert.Equal("对齐成功", text);
        Assert.Empty(harness.Faults);
        float[] fed = harness.Asr.FedChunks.SelectMany(static c => c).ToArray();
        Assert.Equal(1600, fed.Length);
        Assert.All(fed, static s => Assert.Equal(0.35f, s));
    }

    private static async Task WaitUntilAsync(Func<bool> condition, TimeSpan timeout)
    {
        DateTime deadline = DateTime.UtcNow + timeout;
        while (DateTime.UtcNow < deadline)
        {
            if (condition())
                return;
            await Task.Delay(5);
        }
        throw new TimeoutException($"Timed out after {timeout.TotalMilliseconds:F0}ms waiting for condition.");
    }

    private sealed class RecordingControlledAsr : IStreamingAsrService
    {
        private readonly object _lock = new();
        private readonly Dictionary<string, List<float>> _samplesBySession = new(StringComparer.Ordinal);
        private int _nextId;

        public Action<string>? OnFeedAudio { get; set; }
        public TaskCompletionSource? FinishEntered { get; set; }
        public TaskCompletionSource? AllowFinish { get; set; }

        public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default)
            => Task.FromResult(new SessionInfo($"rec-{Interlocked.Increment(ref _nextId)}"));

        public void FeedAudio(ReadOnlySpan<float> samples, string sessionId)
        {
            OnFeedAudio?.Invoke(sessionId);
            lock (_lock)
            {
                if (!_samplesBySession.TryGetValue(sessionId, out List<float>? list))
                {
                    list = [];
                    _samplesBySession[sessionId] = list;
                }
                for (int i = 0; i < samples.Length; i++)
                    list.Add(samples[i]);
            }
        }

        public float[] GetAllSamples(string sessionId)
        {
            lock (_lock)
                return _samplesBySession.TryGetValue(sessionId, out List<float>? list) ? list.ToArray() : [];
        }

        public async Task WaitForSamplesAsync(string sessionId, int minCount, TimeSpan timeout)
        {
            DateTime deadline = DateTime.UtcNow + timeout;
            while (DateTime.UtcNow < deadline)
            {
                lock (_lock)
                {
                    if (_samplesBySession.TryGetValue(sessionId, out List<float>? list) && list.Count >= minCount)
                        return;
                }
                await Task.Delay(5);
            }
            throw new TimeoutException($"Timed out waiting for {minCount} samples on session '{sessionId}'.");
        }

        public IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, CancellationToken ct = default) => AsyncEnumerable.Empty<AsrResult>();

        public async Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default)
        {
            FinishEntered?.TrySetResult();
            if (AllowFinish is { } gate)
                await gate.Task.WaitAsync(ct).ConfigureAwait(false);
            return new AsrResult { Text = "ok" };
        }

        public Task CancelSessionAsync(string sessionId, CancellationToken ct = default) => Task.CompletedTask;

        public void Dispose() { }
    }

    private sealed class BlockingFeedAsrService(TaskCompletionSource enteredFeed, TaskCompletionSource cancelCalled, ManualResetEventSlim allowReturn)
        : IStreamingAsrService
    {
        private int _calls;

        public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default) => Task.FromResult(new SessionInfo("block-1"));

        public void FeedAudio(ReadOnlySpan<float> samples, string sessionId)
        {
            if (Interlocked.Increment(ref _calls) == 1)
            {
                enteredFeed.TrySetResult();
                allowReturn.Wait(TimeSpan.FromSeconds(5));
            }
        }

        public IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, CancellationToken ct = default) => AsyncEnumerable.Empty<AsrResult>();

        public Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default)
            => Task.FromResult<AsrResult?>(new AsrResult { Text = "ok" });

        public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
        {
            cancelCalled.TrySetResult();
            return Task.CompletedTask;
        }

        public void Dispose() { }
    }

    private sealed class StrictContiguityThrowingOnceVad : IVoiceActivityDetectionService
    {
        private bool _hasTimeline;
        private long _streamEpoch;
        private long _expectedNextSample;
        private bool _threwOnce;

        public int ResetCount { get; private set; }
        public int SuccessfulPredicts { get; private set; }

        public event EventHandler<VadSpeechEventArgs>? SpeechStarted { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? Speaking { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? SpeechEnded { add { } remove { } }
        public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated { add { } remove { } }

        public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
        {
            if (_hasTimeline && (segment.StreamEpoch != _streamEpoch || segment.StartSample != _expectedNextSample))
                throw new InvalidOperationException("Non-contiguous FeedAudio.");

            _hasTimeline = true;
            _streamEpoch = segment.StreamEpoch;
            _expectedNextSample = segment.EndSampleExclusive;

            if (!_threwOnce)
            {
                _threwOnce = true;
                throw new InvalidOperationException("Simulated ONNX inference failure after anchoring timeline.");
            }

            SuccessfulPredicts++;
        }

        public void Reset()
        {
            ResetCount++;
            _hasTimeline = false;
            _streamEpoch = 0;
            _expectedNextSample = 0;
        }

        public void Dispose() { }
    }

    private sealed class RecordingSegmentsVad : IVoiceActivityDetectionService
    {
        private readonly object _sync = new();
        private readonly List<AudioSegment> _segments = [];
        private int _resetCount;

        public int ResetCount => Volatile.Read(ref _resetCount);
        public IReadOnlyList<AudioSegment> PredictedSegments
        {
            get { lock (_sync) return _segments.ToArray(); }
        }

        public event EventHandler<VadSpeechEventArgs>? SpeechStarted { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? Speaking { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? SpeechEnded { add { } remove { } }
        public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated { add { } remove { } }

        public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
        {
            lock (_sync)
                _segments.Add(segment);
        }

        public void Reset() => Interlocked.Increment(ref _resetCount);

        public void Dispose() { }
    }

    private sealed class FixedDecisionBargeInDetector(BargeInDecision decision) : IPlaybackBargeInDetector
    {
        public DtdProcessBatch Push(
            in DuplexAudioFrame frame,
            RenderDelayHint? primaryAecDelay,
            bool decisionEnabled,
            bool echoLearningEnabled,
            bool qualityObservationEnabled = false) => default;

        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => decision;

        public RenderAwareBargeInSnapshot GetSnapshot() => default;

        public void ResetDecisionState() { }

        public void ResetStream() { }

        public void Dispose() { }
    }

    private sealed class NoOpPlaybackBargeInDetector : IPlaybackBargeInDetector
    {
        public DtdProcessBatch Push(
            in DuplexAudioFrame frame,
            RenderDelayHint? primaryAecDelay,
            bool decisionEnabled,
            bool echoLearningEnabled,
            bool qualityObservationEnabled = false) => default;

        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => default;

        public RenderAwareBargeInSnapshot GetSnapshot() => default;

        public void ResetDecisionState() { }

        public void ResetStream() { }

        public void Dispose() { }
    }
}
