using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Diagnostics.Metrics;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Realtime.Timeline;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class CaptureTimelineAndPipelineTests(ITestOutputHelper output)
{
    [Fact]
    public void CaptureTimelineReservoir_TryLocate_CoversUnwrappedWrappedCrossBoundaryAndBitExactEdges()
    {
        var reservoir = new CaptureTimelineReservoir(capacitySamples: 16);

        // 1. Unwrapped: add [0..10), duplicate pattern [1, 2, 3] at offsets 1 and 6 -> newest (6) must win.
        float[] first = [0f, 1f, 2f, 3f, 4f, 5f, 1f, 2f, 3f, 9f];
        Assert.False(reservoir.Add(first, Range(1, 0, first.Length)));
        Assert.True(reservoir.TryLocate([1f, 2f, 3f], out long epoch, out long start, out long end));
        Assert.Equal(1, epoch);
        Assert.Equal(6, start);
        Assert.Equal(9, end);

        // Miss in unwrapped buffer.
        Assert.False(reservoir.TryLocate([1f, 2f, 4f], out _, out _, out _));

        // 2. Wrap around: add 10 more samples -> total 20, retained [4..20), oldestIndex = 4, writeIndex = 4.
        // Retained sequence: [4, 5, 1, 2, 3, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19]
        // Physical layout: indices [4..15] = [4, 5, 1, 2, 3, 9, 10, 11, 12, 13, 14, 15], indices [0..3] = [16, 17, 18, 19].
        float[] second = [10f, 11f, 12f, 13f, 14f, 15f, 16f, 17f, 18f, 19f];
        Assert.False(reservoir.Add(second, Range(1, 10, 20)));

        // Match strictly in tail segment [0..3].
        Assert.True(reservoir.TryLocate([17f, 18f, 19f], out _, out start, out end));
        Assert.Equal(17, start);
        Assert.Equal(20, end);

        // Match crossing physical wrap boundary (physical 14,15 -> 0,1 = logical 14,15,16,17).
        Assert.True(reservoir.TryLocate([14f, 15f, 16f, 17f], out _, out start, out end));
        Assert.Equal(14, start);
        Assert.Equal(18, end);

        // Match strictly in head segment [4..15].
        Assert.True(reservoir.TryLocate([1f, 2f, 3f], out _, out start, out end));
        Assert.Equal(6, start);
        Assert.Equal(9, end);

        // Single-sample match in tail, boundary, head.
        Assert.True(reservoir.TryLocate([19f], out _, out start, out end));
        Assert.Equal(19, start);
        Assert.Equal(20, end);
        Assert.True(reservoir.TryLocate([15f], out _, out start, out end));
        Assert.Equal(15, start);
        Assert.Equal(16, end);
        Assert.True(reservoir.TryLocate([4f], out _, out start, out end));
        Assert.Equal(4, start);
        Assert.Equal(5, end);

        // Exact full-capacity match across wrap boundary.
        float[] fullRetained = [4f, 5f, 1f, 2f, 3f, 9f, 10f, 11f, 12f, 13f, 14f, 15f, 16f, 17f, 18f, 19f];
        Assert.True(reservoir.TryLocate(fullRetained, out _, out start, out end));
        Assert.Equal(4, start);
        Assert.Equal(20, end);

        // Duplicate across head, cross-boundary, and tail -> newest wins.
        var dupReservoir = new CaptureTimelineReservoir(capacitySamples: 12);
        // Add 16 samples -> retained [4..16), oldestIndex = 4, physical [4..11] + [0..3].
        // Retained logical: [7, 8, 9, 0, 7, 8, 9, 7, 8, 9, 7, 8] -> [7,8] appears at logical 4, 8, 11(boundary), 14(tail).
        float[] dupData = [0f, 0f, 0f, 0f, 7f, 8f, 9f, 0f, 7f, 8f, 9f, 7f, 8f, 9f, 7f, 8f];
        dupReservoir.Add(dupData[..10], Range(1, 0, 10));
        dupReservoir.Add(dupData[10..], Range(1, 10, 16));
        Assert.True(dupReservoir.TryLocate([7f, 8f], out _, out start, out end));
        Assert.Equal(14, start);
        Assert.Equal(16, end);
        // [7, 8, 9] appears at logical 4 (head), 8 (head), and 11 (crosses physical boundary 11->0->1): newest is 11!
        Assert.True(dupReservoir.TryLocate([7f, 8f, 9f], out _, out start, out end));
        Assert.Equal(11, start);
        Assert.Equal(14, end);

        // Bit-exactness: -0.0f != +0.0f, and identical NaN bit pattern matches while distinct NaN payload does not.
        float negZero = -0.0f;
        float posZero = 0.0f;
        float nanA = BitConverter.Int32BitsToSingle(unchecked((int)0x7FC00001));
        float nanB = BitConverter.Int32BitsToSingle(unchecked((int)0x7FC00002));
        var bitReservoir = new CaptureTimelineReservoir(capacitySamples: 8);
        bitReservoir.Add([posZero, negZero, nanA, 1f], Range(1, 0, 4));
        Assert.True(bitReservoir.TryLocate([negZero], out _, out start, out end));
        Assert.Equal(1, start);
        Assert.True(bitReservoir.TryLocate([posZero], out _, out start, out end));
        Assert.Equal(0, start);
        Assert.True(bitReservoir.TryLocate([nanA], out _, out start, out end));
        Assert.Equal(2, start);
        Assert.False(bitReservoir.TryLocate([nanB], out _, out _, out _));
    }

    [Fact]
    public void CaptureTimelineReservoir_TryLocate_BenchmarkAndZeroAlloc()
    {
        // Realistic 5s @ 16kHz ring buffer wrapped around, locating a 512-sample VAD chunk 500ms behind tail and a miss.
        const int capacity = 80_000;
        const int chunkLen = 512;
        var reservoir = new CaptureTimelineReservoir(capacity);
        var rng = new Random(42);
        var stream = new float[capacity + 25_000];
        for (int i = 0; i < stream.Length; i++)
            stream[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

        for (int pos = 0; pos < stream.Length; pos += 256)
        {
            int len = Math.Min(256, stream.Length - pos);
            reservoir.Add(stream.AsSpan(pos, len), Range(1, pos, pos + len));
        }

        // Chunk 8,000 samples (500ms) behind tail.
        int targetStart = stream.Length - 8_000 - chunkLen;
        float[] hitChunk = stream.AsSpan(targetStart, chunkLen).ToArray();
        // Miss chunk (triggers full scan across wrapped 80k buffer).
        float[] missChunk = new float[chunkLen];
        Array.Fill(missChunk, 99.0f);

        // Warmup.
        Assert.True(reservoir.TryLocate(hitChunk, out _, out long foundStart, out _));
        Assert.Equal(targetStart, foundStart);
        Assert.False(reservoir.TryLocate(missChunk, out _, out _, out _));

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        long startTs = Stopwatch.GetTimestamp();
        for (int i = 0; i < 200; i++)
        {
            Assert.True(reservoir.TryLocate(hitChunk, out _, out _, out _));
            Assert.False(reservoir.TryLocate(missChunk, out _, out _, out _));
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;
        long allocAfter = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        output.WriteLine($"TryLocate (200 hit + 200 miss on 80k wrapped buffer): {elapsedMs:F3} ms, alloc={allocAfter} B");
        Assert.Equal(0, allocAfter);
    }

    [Fact]
    public void SpeakerCaptureFrameFactory_ComputeRms_MatchesScalarForFiniteAndNonFiniteInputs()
    {
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, true, true, "test");
        var factory = new SpeakerCaptureFrameFactory(descriptor);
        var rng = new Random(123);

        int[] lengths = [0, 1, 3, 7, 8, 15, 16, 17, 255, 256, 257, 1024];
        foreach (int len in lengths)
        {
            var render = new float[len];
            for (int i = 0; i < len; i++)
                render[i] = (float)(rng.NextDouble() * 2.0 - 1.0);

            float expected = ReferenceRms(render);
            DuplexAudioFrame frame = BuildDuplexFrame(render);
            Assert.True(factory.TryCreate(in frame, out SpeakerCaptureFrame identity));
            Assert.Equal(expected, identity.RenderRms, tolerance: 1e-6f);
        }

        // Non-finite cases (NaN, +Inf, -Inf, all-NaN).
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
            Assert.True(factory.TryCreate(in frame, out SpeakerCaptureFrame identity));
            Assert.Equal(ReferenceRms(edge), identity.RenderRms, tolerance: 1e-6f);
        }

        // Benchmark & zero-alloc check.
        var benchRender = new float[256];
        for (int i = 0; i < benchRender.Length; i++)
            benchRender[i] = (float)(rng.NextDouble() * 2.0 - 1.0);
        DuplexAudioFrame benchFrame = BuildDuplexFrame(benchRender);
        Assert.True(factory.TryCreate(in benchFrame, out _));

        long startTs = Stopwatch.GetTimestamp();
        float sink = 0;
        for (int i = 0; i < 50_000; i++)
        {
            factory.TryCreate(in benchFrame, out SpeakerCaptureFrame created);
            sink += created.RenderRms;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
            factory.TryCreate(in benchFrame, out _);
        long allocAfter = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        output.WriteLine($"SpeakerCaptureFrameFactory.TryCreate (50k x 256 samples): {elapsedMs:F3} ms, steadyAlloc={allocAfter} B, sink={sink:F2}");
        Assert.Equal(0, allocAfter);
    }

    [Fact]
    public void AecMetricsSampler_NullSource_IsZeroAllocAndLockFreeFastPath()
    {
        var sampler = new AecMetricsSampler(source: null, NullLogger.Instance);
        sampler.SampleIfDue(100);
        Assert.False(sampler.TryGetLatest(out _));

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 10_000; i++)
        {
            sampler.SampleIfDue(i + 1);
            Assert.False(sampler.TryGetLatest(out _));
        }
        long allocAfter = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        Assert.Equal(0, allocAfter);
    }

    private static CaptureRange Range(long epoch, long start, long end)
        => new(epoch, start, end, start, end, end * 10);

    private static DuplexAudioFrame BuildDuplexFrame(float[] render)
    {
        float[] capture = [0.1f, 0.2f, 0.3f, 0.4f];
        CaptureRange range = Range(1, 0, capture.Length);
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
