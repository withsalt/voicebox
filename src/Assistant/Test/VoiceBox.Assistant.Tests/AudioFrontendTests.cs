using System.Diagnostics;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class AudioFrontendTests(ITestOutputHelper output)
{
    [Fact]
    public async Task Bug10_SplitAssistantAudioFrontend_RestartAndStoppedFrames_IncrementsEpochResetsSamplesAndDropsStopped()
    {
        // Arrange (BUG-10 flipped green: strict lifecycle guard + monotonic StreamEpoch + reset seq/sample on restart)
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var time = new ManualTimeProvider();
        using var frontend = new SplitAssistantAudioFrontend(record, play, time);

        var observed = new List<(long Epoch, long Seq, long StartSample, long EndSample, long TimestampTicks)>();
        frontend.OnProcessedCaptureFrame += (in ProcessedCaptureHeader header, ReadOnlySpan<float> audio) =>
            observed.Add((
                header.SourceRange.StreamEpoch,
                header.SourceRange.StartSequenceNumber,
                header.SourceRange.StartSample,
                header.SourceRange.EndSampleExclusive,
                header.SourceRange.TimestampTicks));

        float[] frame = Enumerable.Repeat(0.2f, 320).ToArray();

        // Act 1: Frame emitted BEFORE StartAsync must be dropped.
        record.EmitData(frame);

        // Act 2: Start #1 -> emit 2 frames -> double StartAsync rejected -> Stop #1.
        time.Advance(TimeSpan.FromMilliseconds(10));
        await frontend.StartAsync();
        record.EmitData(frame);
        time.Advance(TimeSpan.FromMilliseconds(20));
        record.EmitData(frame);
        await Assert.ThrowsAsync<InvalidOperationException>(() => frontend.StartAsync());
        await frontend.StopAsync();

        // Act 3: Frame emitted WHILE stopped must be dropped.
        record.EmitData(frame);

        // Act 4: Restart #2 -> epoch increments to 2 and seq/sample reset to 1/[0..320).
        time.Advance(TimeSpan.FromMilliseconds(50));
        await frontend.StartAsync();
        record.EmitData(frame);
        await frontend.StopAsync();

        // Act 5: Dispose unsubscribes and blocks future StartAsync.
        frontend.Dispose();
        Assert.False(record.HasSubscribers);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => frontend.StartAsync());

        // Assert
        Assert.Equal(3, observed.Count);
        Assert.Equal((1L, 1L, 0L, 320L, TimeSpan.FromMilliseconds(10).Ticks), observed[0]);
        Assert.Equal((1L, 2L, 320L, 640L, TimeSpan.FromMilliseconds(30).Ticks), observed[1]);
        Assert.Equal((2L, 1L, 0L, 320L, TimeSpan.FromMilliseconds(80).Ticks), observed[2]);
    }

    [Fact]
    public async Task SplitAssistantAudioFrontend_StartRecordingThrows_RollsBackPlaybackAndLeavesStopped()
    {
        // Arrange
        var record = new FakeAudioRecordService { ThrowOnStart = true };
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play, new ManualTimeProvider());
        int received = 0;
        frontend.OnProcessedCaptureFrame += (in ProcessedCaptureHeader _, ReadOnlySpan<float> _) => received++;

        // Act & Assert
        await Assert.ThrowsAsync<InvalidOperationException>(() => frontend.StartAsync());
        Assert.Equal(1, play.StartCount);
        Assert.Equal(1, play.StopCount);
        record.EmitData([0.1f, 0.2f]);
        Assert.Equal(0, received);

        // Subsequent StartAsync after failure succeeds with fresh epoch.
        record.ThrowOnStart = false;
        await frontend.StartAsync();
        record.EmitData([0.1f, 0.2f]);
        Assert.Equal(1, received);
        await frontend.StopAsync();
    }

    [Fact]
    public async Task SplitAssistantAudioFrontend_SteadyStateFrameForwarding_IsZeroAllocation()
    {
        // Arrange (BUG-10 zero-copy proof: eliminates per-callback ArrayPool rent/copy)
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var time = new ManualTimeProvider();
        using var frontend = new SplitAssistantAudioFrontend(record, play, time);

        float sum = 0f;
        long lastEnd = 0;
        frontend.OnProcessedCaptureFrame += (in ProcessedCaptureHeader header, ReadOnlySpan<float> audio) =>
        {
            sum += audio[0];
            lastEnd = header.SourceRange.EndSampleExclusive;
        };

        await frontend.StartAsync();
        float[] frame = Enumerable.Repeat(0.25f, 256).ToArray();
        for (int i = 0; i < 2_000; i++)
            record.EmitData(frame);

        // Act
        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10_000; i++)
            record.EmitData(frame);
        long allocated = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        await frontend.StopAsync();

        // Assert
        Assert.Equal(0, allocated);
        Assert.Equal(12_000L * 256, lastEnd);
        Assert.True(sum > 0f);
    }

    [Fact]
    public async Task SplitAssistantAudioFrontend_ConcurrentCallbackRestartCancelledStopAndDisposeDuringStart_MaintainEpochAndHardwareSafety()
    {
        // Arrange 1: In-flight callback from Epoch 1 racing StopAsync + StartAsync must never corrupt Epoch 2 counters.
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var time = new ManualTimeProvider();
        using var frontend = new SplitAssistantAudioFrontend(record, play, time);

        using var enteredEpoch1Callback = new ManualResetEventSlim(false);
        using var releaseEpoch1Callback = new ManualResetEventSlim(false);
        var observed = new List<(long Epoch, long Seq, long StartSample)>();
        frontend.OnProcessedCaptureFrame += (in ProcessedCaptureHeader header, ReadOnlySpan<float> _) =>
        {
            if (header.SourceRange.StreamEpoch == 1 && header.SourceRange.StartSequenceNumber == 1)
            {
                enteredEpoch1Callback.Set();
                releaseEpoch1Callback.Wait(TimeSpan.FromSeconds(5));
            }

            lock (observed)
                observed.Add((header.SourceRange.StreamEpoch, header.SourceRange.StartSequenceNumber, header.SourceRange.StartSample));
        };

        await frontend.StartAsync();
        float[] pcm = new float[160];
        Task inflight = Task.Run(() => record.EmitData(pcm));
        Assert.True(enteredEpoch1Callback.Wait(TimeSpan.FromSeconds(5)));

        // Stop + Restart to Epoch 2 while Epoch 1 callback is still paused, then release Epoch 1 and emit Epoch 2 frame.
        await frontend.StopAsync();
        await frontend.StartAsync();
        releaseEpoch1Callback.Set();
        await inflight.WaitAsync(TimeSpan.FromSeconds(5));
        record.EmitData(pcm);

        lock (observed)
        {
            Assert.Contains((2L, 1L, 0L), observed);
        }

        // Arrange 2: Cancelled StopAsync while gate is busy must NOT wipe _activeSession or corrupt running state.
        await frontend.StopAsync();
        record.StartEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        record.StartGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Task starting = frontend.StartAsync();
        await record.StartEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Emit frame while StartRecordingAsync is still in-flight -> must be dropped because StartAsync has not completed.
        record.EmitData(pcm);

        using var cancelStop = new CancellationTokenSource();
        cancelStop.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => frontend.StopAsync(cancelStop.Token));
        record.StartGate.SetResult();
        await starting.WaitAsync(TimeSpan.FromSeconds(5));
        record.EmitData(pcm);

        lock (observed)
        {
            Assert.Contains((3L, 1L, 0L), observed);
        }

        // Arrange 3: Concurrent Dispose during StartAsync must roll back both play & record hardware and throw ObjectDisposedException.
        await frontend.StopAsync();
        record.StartEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        record.StartGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        int playStopsBefore = play.StopCount;
        int recordStopsBefore = record.StopCount;
        Task startDuringDispose = frontend.StartAsync();
        await record.StartEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        frontend.Dispose();
        record.StartGate.SetResult();

        await Assert.ThrowsAsync<ObjectDisposedException>(() => startDuringDispose.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(playStopsBefore + 1, play.StopCount);
        Assert.Equal(recordStopsBefore + 1, record.StopCount);
    }

    [Fact]
    public async Task Bug10_SplitAssistantAudioFrontend_StopWhenNeverStartedOrDisposed_IsIdempotentNoOp()
    {
        var clock = new ManualTimeProvider();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play, clock);

        // Never started -> StopAsync must NOT invoke hardware StopRecordingAsync/StopPlayingAsync.
        await frontend.StopAsync();
        Assert.Equal(0, record.StopCount);
        Assert.Equal(0, play.StopCount);

        await frontend.StartAsync();
        await frontend.StopAsync();
        Assert.Equal(1, record.StopCount);
        Assert.Equal(1, play.StopCount);

        // Second StopAsync and StopAsync after Dispose are no-ops.
        await frontend.StopAsync();
        frontend.Dispose();
        await frontend.StopAsync();
        Assert.Equal(1, record.StopCount);
        Assert.Equal(1, play.StopCount);
    }

    [Fact]
    public void DuplexAssistantAudioFrontend_ThrowingUnderlyingSubscribe_DoesNotPoisonHandlerState()
    {
        // Arrange
        var duplex = new FakeAudioDuplexService { ThrowOnProcessedSubscribe = true };
        var frontend = new DuplexAssistantAudioFrontend(duplex);
        int count = 0;
        ProcessedCaptureSpanHandler handler = (in ProcessedCaptureHeader _, ReadOnlySpan<float> _) => count++;

        // Act & Assert 1: Failed subscribe does not retain handler.
        Assert.Throws<InvalidOperationException>(() => frontend.OnProcessedCaptureFrame += handler);
        Assert.False(duplex.HasProcessedSubscribers);

        // Act & Assert 2: Subsequent retry succeeds cleanly and invokes handler once.
        duplex.ThrowOnProcessedSubscribe = false;
        frontend.OnProcessedCaptureFrame += handler;
        Assert.True(duplex.HasProcessedSubscribers);
        duplex.EmitProcessedCapture([0.1f, 0.2f]);
        Assert.Equal(1, count);
    }

    [Fact]
    public void DuplexAssistantAudioFrontend_OnProcessedCaptureFrame_LazySubscribesAndForwardsZeroCopy()
    {
        // Arrange
        var duplex = new FakeAudioDuplexService { EnableAec = true, EnableHpf = true };
        var frontend = new DuplexAssistantAudioFrontend(duplex);
        Assert.False(duplex.HasProcessedSubscribers);
        Assert.True(frontend.SupportsSimultaneousCapturePlayback);
        Assert.True(frontend.SupportsRenderReference);
        Assert.True(frontend.SupportsProcessedCaptureTimeline);
        Assert.True(frontend.SupportsIdentityCaptureTimeline);

        float[]? copied = null;
        ProcessedCaptureHeader receivedHeader = default;
        ProcessedCaptureSpanHandler handler = (in ProcessedCaptureHeader header, ReadOnlySpan<float> audio) =>
        {
            receivedHeader = header;
            copied = audio.ToArray();
        };

        // Act
        frontend.OnProcessedCaptureFrame += handler;
        Assert.True(duplex.HasProcessedSubscribers);
        float[] samples = [0.1f, -0.2f, 0.3f, -0.4f];
        duplex.EmitProcessedCapture(samples, hasDiscontinuity: true);
        frontend.OnProcessedCaptureFrame -= handler;

        // Assert
        Assert.False(duplex.HasProcessedSubscribers);
        Assert.Equal(samples, copied);
        Assert.True(receivedHeader.HasDiscontinuity);
        Assert.Equal(1L, receivedHeader.SourceRange.StreamEpoch);
        Assert.Equal(4L, receivedHeader.SourceRange.Length);
        Assert.Contains("hpf=on|aec=unknown", frontend.IdentityCapture!.FrontendFingerprint, StringComparison.Ordinal);
    }

    [Fact]
    public void IdentityCaptureFrameFactory_ComputeRms_MatchesScalarForFiniteAndNonFiniteAndZeroAlloc()
    {
        // Arrange (migrated from CaptureTimelineAndPipelineTests.IdentityCaptureFrameFactory_ComputeRms_*)
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, true, true, "test");
        var factory = new IdentityCaptureFrameFactory(descriptor);
        var rng = new Random(123);

        // Act & Assert 1: Finite lengths covering scalar tail and SIMD vector widths.
        int[] lengths = [0, 1, 3, 7, 8, 15, 16, 17, 255, 256, 257, 1024];
        foreach (int len in lengths)
        {
            var render = new float[len];
            for (int i = 0; i < len; i++)
                render[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            float expected = ReferenceRms(render);
            DuplexAudioFrame frame = BuildDuplexFrame(render);
            Assert.True(factory.TryCreate(in frame, out IdentityCaptureFrame identity));
            Assert.Equal(expected, identity.RenderRms, tolerance: 1e-6f);
            Assert.Same(descriptor.FrontendFingerprint, identity.FrontendFingerprint);
        }

        // Act & Assert 2: Non-finite edge cases (NaN, +Inf, -Inf, all non-finite).
        float[][] edgeCases =
        [
            [0.5f, float.NaN, -0.5f, 0.25f, 0.1f, -0.1f, 0.2f, 0.3f, 0.4f],
            [0.5f, float.PositiveInfinity, -0.5f, 0.25f, 0.1f, -0.1f, 0.2f, 0.3f, 0.4f],
            [0.5f, float.NegativeInfinity, -0.5f, 0.25f, 0.1f, -0.1f, 0.2f, 0.3f, 0.4f],
            [float.NaN, float.PositiveInfinity, float.NegativeInfinity],
        ];
        foreach (float[] edge in edgeCases)
        {
            DuplexAudioFrame frame = BuildDuplexFrame(edge);
            Assert.True(factory.TryCreate(in frame, out IdentityCaptureFrame identity));
            Assert.Equal(ReferenceRms(edge), identity.RenderRms, tolerance: 1e-6f);
        }

        // Act & Assert 3: Invalid timeline rejected cleanly.
        float[] single = [0.1f];
        var invalidFrame = new DuplexAudioFrame(1, 100, 16000, 1, 4, true, ReadOnlyMemory<float>.Empty, single, single, single, 1, 0);
        Assert.False(factory.TryCreate(in invalidFrame, out IdentityCaptureFrame rejected));
        Assert.Equal(default, rejected);

        // Act & Assert 4: Benchmark & 0 B steady-state allocation check (Wave 0 baseline: 44.651 ms / 0 B).
        var benchRender = new float[256];
        for (int i = 0; i < benchRender.Length; i++)
            benchRender[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        DuplexAudioFrame benchFrame = BuildDuplexFrame(benchRender);
        Assert.True(factory.TryCreate(in benchFrame, out _));

        long startTs = Stopwatch.GetTimestamp();
        float sink = 0;
        for (int i = 0; i < 50_000; i++)
        {
            factory.TryCreate(in benchFrame, out IdentityCaptureFrame created);
            sink += created.RenderRms;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
            factory.TryCreate(in benchFrame, out _);
        long allocAfter = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        output.WriteLine($"IdentityCaptureFrameFactory.TryCreate (50k x 256): {elapsedMs:F3} ms, steadyAlloc={allocAfter} B, sink={sink:F2}");
        Assert.Equal(0, allocAfter);
        Assert.True(elapsedMs < 2_000d, $"Expected 50k TryCreate under 2000ms, got {elapsedMs:F3} ms.");
    }

    private static DuplexAudioFrame BuildDuplexFrame(float[] render)
    {
        float[] capture = [0.1f, 0.2f, 0.3f, 0.4f];
        var range = new CaptureRange(1, 0, capture.Length, 0, capture.Length, capture.Length * 10);
        CaptureSignalTimeline afterAecTimeline = CaptureSignalTimeline.FromWholeBuffer(in range, capture.Length);
        return new DuplexAudioFrame(
            SequenceNumber: 1,
            TimestampTicks: 100,
            SampleRate: 16000,
            Channels: 1,
            FrameCount: (uint)capture.Length,
            CaptureProcessed: true,
            RenderReference: render,
            CaptureRaw: capture,
            CaptureBeforeAec: capture,
            CaptureAfterAec: capture,
            StreamEpoch: 1,
            StartSample: 0,
            HasDiscontinuity: false,
            Timeline: new DuplexCaptureTimeline(afterAecTimeline, afterAecTimeline, afterAecTimeline));
    }

    private static float ReferenceRms(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty)
            return 0f;

        double energy = 0;
        int count = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            float value = samples[i];
            if (float.IsFinite(value))
            {
                energy += (double)value * value;
                count++;
            }
        }
        return count > 0 ? (float)Math.Sqrt(energy / count) : 0f;
    }
}
