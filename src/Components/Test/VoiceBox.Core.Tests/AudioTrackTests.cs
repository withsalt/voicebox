using VoiceBox.Core.Services.AudioService.Buffering;
using Xunit;

namespace VoiceBox.Core.Tests;

public sealed class AudioTrackTests
{
    [Fact]
    public void WriteAndTryReadRange_WraparoundNonPowerOfTwoCapacityWithNonZeroStart_ReadsExactSamples()
    {
        const int capacity = 1000;
        var track = new AudioTrack(capacity);
        long pos = 377;

        for (int chunk = 0; chunk < 10; chunk++)
        {
            const int len = 250;
            float[] input = CreateRamp(pos, len);
            var seg = new AudioSegment(1, pos, pos + len);

            AudioWriteResult write = track.Write(input, in seg);

            Assert.Equal(seg, write.WrittenSegment);
            Assert.Equal(seg, write.RetainedSegment);
            Assert.Equal(1, write.TimelineGeneration);
            Assert.Equal(chunk == 0, write.TimelineReset);
            Assert.False(write.TruncatedToCapacity);
            pos += len;
        }

        AudioTrackBounds bounds = track.GetBounds();
        Assert.True(bounds.HasData);
        Assert.Equal(1, bounds.StreamEpoch);
        Assert.Equal(1, bounds.TimelineGeneration);
        Assert.Equal(pos - capacity, bounds.RetainedStartSample);
        Assert.Equal(pos, bounds.EndSampleExclusive);
        Assert.Equal(capacity, bounds.RetainedLength);

        var retainedSeg = bounds.RetainedSegment;
        float[] output = new float[capacity];
        bool ok = track.TryReadRange(in retainedSeg, expectedGeneration: 1, output, out int read, out AudioReadStatus status);

        Assert.True(ok);
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(capacity, read);
        Assert.Equal(CreateRamp(pos - capacity, capacity), output);

        var overwrittenSeg = new AudioSegment(1, 377, 400);
        bool overrunOk = track.TryReadRange(in overwrittenSeg, expectedGeneration: 1, output, out int overrunRead, out AudioReadStatus overrunStatus);

        Assert.False(overrunOk);
        Assert.Equal(AudioReadStatus.Overrun, overrunStatus);
        Assert.Equal(0, overrunRead);
    }

    [Fact]
    public void Write_ExactCapacityAndOversizedNonZeroStart_RetainsExactTailAndPreservesGenerationOnContiguousWrite()
    {
        const int capacity = 300;
        var track = new AudioTrack(capacity);

        float[] exact = CreateRamp(73, capacity);
        var exactSeg = new AudioSegment(1, 73, 73 + capacity);
        AudioWriteResult exactResult = track.Write(exact, in exactSeg);

        Assert.False(exactResult.TruncatedToCapacity);
        Assert.True(exactResult.TimelineReset);
        Assert.Equal(1, exactResult.TimelineGeneration);
        Assert.Equal(exactSeg, exactResult.RetainedSegment);

        // Continuous oversized write (550 > 300) starting at exact previous end: must NOT increment TimelineGeneration.
        float[] oversized = CreateRamp(373, 550);
        var oversizedSeg = new AudioSegment(1, 373, 373 + 550);
        AudioWriteResult oversizedResult = track.Write(oversized, in oversizedSeg);

        Assert.True(oversizedResult.TruncatedToCapacity);
        Assert.False(oversizedResult.TimelineReset);
        Assert.Equal(1, oversizedResult.TimelineGeneration);
        Assert.Equal(new AudioSegment(1, 623, 923), oversizedResult.RetainedSegment);

        AudioTrackBounds bounds = track.GetBounds();
        Assert.Equal(623, bounds.RetainedStartSample);
        Assert.Equal(923, bounds.EndSampleExclusive);
        Assert.Equal(1, bounds.TimelineGeneration);

        float[] tail = new float[capacity];
        bool ok = track.TryReadRange(bounds.RetainedSegment, expectedGeneration: 1, tail, out int read, out AudioReadStatus status);
        Assert.True(ok);
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(capacity, read);
        Assert.Equal(CreateRamp(623, capacity), tail);

        bool staleOk = track.TryReadRange(new AudioSegment(1, 600, 650), expectedGeneration: 1, tail, out int staleRead, out AudioReadStatus staleStatus);
        Assert.False(staleOk);
        Assert.Equal(AudioReadStatus.Overrun, staleStatus);
        Assert.Equal(0, staleRead);
    }

    [Fact]
    public void Write_DiscontinuityGapBackwardJumpEpochChangeAndReset_AdvanceGenerationAndSignalExactStatus()
    {
        var track = new AudioTrack(1024);

        AudioWriteResult w1 = track.Write(CreateRamp(0, 100), new AudioSegment(1, 0, 100));
        Assert.Equal(1, w1.TimelineGeneration);
        Assert.True(w1.TimelineReset);

        // Discontinuity flag on contiguous range still resets timeline.
        AudioWriteResult w2 = track.Write(CreateRamp(100, 100), new AudioSegment(1, 100, 200), hasDiscontinuity: true);
        Assert.Equal(2, w2.TimelineGeneration);
        Assert.True(w2.TimelineReset);
        Assert.Equal(100, track.GetBounds().RetainedStartSample);

        float[] buf = new float[100];
        Assert.False(track.TryReadRange(new AudioSegment(1, 100, 200), expectedGeneration: 1, buf, out int rDis, out AudioReadStatus sDis));
        Assert.Equal(0, rDis);
        Assert.Equal(AudioReadStatus.Discontinuity, sDis);

        // Gap in sample coordinates.
        AudioWriteResult w3 = track.Write(CreateRamp(300, 100), new AudioSegment(1, 300, 400));
        Assert.Equal(3, w3.TimelineGeneration);
        Assert.True(w3.TimelineReset);

        // Backward sample jump on same epoch.
        AudioWriteResult w4 = track.Write(CreateRamp(50, 100), new AudioSegment(1, 50, 150));
        Assert.Equal(4, w4.TimelineGeneration);
        Assert.True(w4.TimelineReset);

        // Epoch change.
        AudioWriteResult w5 = track.Write(CreateRamp(0, 100), new AudioSegment(2, 0, 100));
        Assert.Equal(5, w5.TimelineGeneration);
        Assert.True(w5.TimelineReset);

        Assert.False(track.TryReadRange(new AudioSegment(1, 50, 100), expectedGeneration: 4, buf, out int rEpoch, out AudioReadStatus sEpoch));
        Assert.Equal(0, rEpoch);
        Assert.Equal(AudioReadStatus.EpochChanged, sEpoch);

        // Reset clears data and advances generation.
        track.Reset();
        AudioTrackBounds afterReset = track.GetBounds();
        Assert.False(afterReset.HasData);
        Assert.Equal(6, afterReset.TimelineGeneration);

        Assert.False(track.TryReadRange(new AudioSegment(2, 0, 100), expectedGeneration: 5, buf, out int rEmpty, out AudioReadStatus sEmpty));
        Assert.Equal(0, rEmpty);
        Assert.Equal(AudioReadStatus.Empty, sEmpty);
    }

    [Fact]
    public void Write_InvalidArguments_ThrowWithoutLeavingSeqlockOdd()
    {
        var track = new AudioTrack(256);
        track.Write(CreateRamp(0, 64), new AudioSegment(1, 0, 64));

        Assert.Throws<ArgumentException>(() => track.Write(new float[10], new AudioSegment(1, 64, 80)));
        Assert.Throws<ArgumentException>(() => track.Write(new float[10], AudioSegment.Empty));
        Assert.Throws<ArgumentException>(() => track.Write(ReadOnlySpan<float>.Empty, new AudioSegment(1, 0, 10)));

        // Track must remain completely readable and uncorrupted.
        AudioTrackBounds bounds = track.GetBounds();
        Assert.True(bounds.HasData);
        Assert.Equal(64, bounds.EndSampleExclusive);
        float[] dst = new float[64];
        Assert.True(track.TryReadRange(new AudioSegment(1, 0, 64), 1, dst, out int read, out AudioReadStatus status));
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(64, read);
    }

    [Fact]
    public void Write_EmptyAudioWithDiscontinuity_ResetsPopulatedTrack()
    {
        var track = new AudioTrack(256);
        AudioWriteResult w1 = track.Write(CreateRamp(0, 64), new AudioSegment(1, 0, 64));
        Assert.Equal(1, w1.TimelineGeneration);

        AudioWriteResult marker = track.Write(ReadOnlySpan<float>.Empty, AudioSegment.Empty, hasDiscontinuity: true);
        Assert.True(marker.InputDiscontinuity);
        Assert.True(marker.TimelineReset);
        Assert.Equal(2, marker.TimelineGeneration);
        Assert.Equal(AudioSegment.Empty, marker.RetainedSegment);
        Assert.False(track.GetBounds().HasData);
    }

    [Fact]
    public void Write_EmptyAudioWithoutDiscontinuity_ReturnsEmptyRetainedSegmentAndKeepsTrackIntact()
    {
        var track = new AudioTrack(256);
        track.Write(CreateRamp(0, 64), new AudioSegment(1, 0, 64));

        AudioWriteResult result = track.Write(ReadOnlySpan<float>.Empty, AudioSegment.AnchorAt(1, 64), hasDiscontinuity: false);

        Assert.Equal(AudioSegment.Empty, result.RetainedSegment);
        Assert.False(result.TimelineReset);
        Assert.Equal(1, result.TimelineGeneration);
        Assert.Equal(new AudioSegment(1, 0, 64), track.GetBounds().RetainedSegment);
    }

    [Fact]
    public void TryReadRange_ValidationBoundaries_ThrowOrReturnExactStatus()
    {
        var track = new AudioTrack(128);
        track.Write(CreateRamp(0, 64), new AudioSegment(1, 0, 64));

        Assert.Throws<ArgumentOutOfRangeException>(() => track.TryReadRange(new AudioSegment(1, 0, 10), -1, new float[10], out _, out _));
        Assert.Throws<ArgumentException>(() => track.TryReadRange(new AudioSegment(1, 0, 10), 1, new float[5], out _, out _));
        Assert.False(track.TryReadRange(AudioSegment.Empty, 1, new float[10], out int read, out AudioReadStatus status));
        Assert.Equal(0, read);
        Assert.Equal(AudioReadStatus.OutOfRange, status);
    }

    [Theory]
    [InlineData(1)]
    [InlineData(7)]
    [InlineData(15)]
    [InlineData(16)]
    [InlineData(513)]
    [InlineData(4500)]
    public void TryComputeEnergy_MatchesDoublePrecisionScalarReferenceAcrossWrappedChunks(int length)
    {
        const int capacity = 5000;
        var track = new AudioTrack(capacity);
        // Advance first so the target range wraps around the ring boundary.
        track.Write(new float[3500], new AudioSegment(1, 0, 3500));

        float[] samples = new float[length];
        double expected = 0.0;
        for (int i = 0; i < length; i++)
        {
            float v = (float)Math.Sin(i * 0.037) * 0.75f + (i % 13) * 0.01f;
            samples[i] = v;
            expected += (double)v * v;
        }

        var seg = new AudioSegment(1, 3500, 3500 + length);
        track.Write(samples, in seg);

        bool ok = track.TryComputeEnergy(in seg, expectedGeneration: 1, out double actual, out AudioReadStatus status);

        Assert.True(ok);
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.True(Math.Abs(actual - expected) < 1e-10, $"Expected {expected:R}, got {actual:R}, diff={Math.Abs(actual - expected):E}.");
    }

    [Fact]
    public void TryComputeEnergy_SanitizesNonFiniteSamplesAcrossSimdLanesAndScalarTail()
    {
        // Length 70 exceeds AVX-512 Vector<float>.Count (16) plus scalar tail, exercising both SIMD and scalar paths.
        const int length = 70;
        var track = new AudioTrack(128);
        float[] data = new float[length];
        Array.Fill(data, 0.5f);
        data[2] = float.NaN;
        data[19] = float.PositiveInfinity;
        data[67] = float.NegativeInfinity;

        var seg = new AudioSegment(1, 0, length);
        track.Write(data, in seg);

        bool ok = track.TryComputeEnergy(in seg, expectedGeneration: 1, out double energy, out AudioReadStatus status);

        Assert.True(ok);
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal((length - 3) * 0.25, energy, precision: 12);
    }

    [Fact]
    public async Task ConcurrencyStress_OneWriterFourReaders_NeverProducesTornSamplesOrCrossGenerationSplices()
    {
        // Capacity large enough for >4096 multi-chunk reads while still wrapping aggressively.
        const int capacity = 16_384;
        const int writerChunk = 320;
        const int totalWrites = 12_000;
        var track = new AudioTrack(capacity);
        using var cts = new CancellationTokenSource();
        long verifiedSamples = 0;
        long verifiedEnergyChecks = 0;
        long crossChunkReads = 0;

        static float EncodeSample(long epoch, long sampleIndex)
        {
            // Exact integer in float (< 2^18) whose sum of 600 squares (< 4.2e13) stays strictly below 2^53,
            // guaranteeing exact integer arithmetic in double regardless of SIMD lane reduction order.
            int value = (int)(((sampleIndex & 0x1FFF) << 5) | (epoch & 0x1F));
            return value;
        }

        Task[] readers =
        [
            // Reader 1: sequential AudioTrackReader.TryReadNext
            Task.Run(() =>
            {
                var reader = new AudioTrackReader(track);
                float[] buf = new float[640];
                while (!cts.IsCancellationRequested)
                {
                    if (!reader.IsPositioned)
                    {
                        AudioTrackBounds b = track.GetBounds();
                        if (b.HasData)
                            reader.Seek(b.StreamEpoch, b.RetainedStartSample, out _);
                        continue;
                    }

                    AudioReadStatus status = reader.TryReadNext(buf, out AudioSegment seg, out int read);
                    if (status == AudioReadStatus.Ok)
                    {
                        Assert.Equal(seg.Length, read);
                        for (int i = 0; i < read; i++)
                        {
                            float expected = EncodeSample(seg.StreamEpoch, seg.StartSample + i);
                            Assert.Equal(expected, buf[i]);
                        }
                        Interlocked.Add(ref verifiedSamples, read);
                    }
                    else if (status is AudioReadStatus.Overrun or AudioReadStatus.Discontinuity or AudioReadStatus.EpochChanged or AudioReadStatus.OutOfRange)
                    {
                        reader.Reset();
                    }
                }
            }),
            // Reader 2: multi-chunk (>4096 samples) TryReadRange verifying cross-chunk generation lock
            Task.Run(() =>
            {
                float[] buf = new float[6000];
                while (!cts.IsCancellationRequested)
                {
                    AudioTrackBounds b = track.GetBounds();
                    if (!b.HasData || b.RetainedLength < 5000)
                        continue;

                    var seg = new AudioSegment(b.StreamEpoch, b.EndSampleExclusive - 5000, b.EndSampleExclusive);
                    bool ok = track.TryReadRange(in seg, expectedGeneration: 0, buf, out int read, out AudioReadStatus status);
                    if (ok)
                    {
                        Assert.Equal(AudioReadStatus.Ok, status);
                        Assert.Equal(5000, read);
                        for (int i = 0; i < read; i++)
                        {
                            float expected = EncodeSample(seg.StreamEpoch, seg.StartSample + i);
                            Assert.Equal(expected, buf[i]);
                        }
                        Interlocked.Increment(ref crossChunkReads);
                        Interlocked.Add(ref verifiedSamples, read);
                    }
                    else
                    {
                        Assert.Equal(0, read);
                    }
                }
            }),
            // Reader 3: random-offset TryReadRange
            Task.Run(() =>
            {
                var rng = new Random(42);
                float[] buf = new float[1024];
                while (!cts.IsCancellationRequested)
                {
                    AudioTrackBounds b = track.GetBounds();
                    if (!b.HasData || b.RetainedLength < 128)
                        continue;

                    int len = rng.Next(1, (int)Math.Min(1024, b.RetainedLength));
                    long maxStart = b.EndSampleExclusive - len;
                    long start = b.RetainedStartSample + rng.NextInt64(0, Math.Max(1, maxStart - b.RetainedStartSample + 1));
                    var seg = new AudioSegment(b.StreamEpoch, start, start + len);
                    if (track.TryReadRange(in seg, b.TimelineGeneration, buf, out int read, out AudioReadStatus status))
                    {
                        Assert.Equal(AudioReadStatus.Ok, status);
                        Assert.Equal(len, read);
                        for (int i = 0; i < read; i++)
                            Assert.Equal(EncodeSample(seg.StreamEpoch, seg.StartSample + i), buf[i]);
                        Interlocked.Add(ref verifiedSamples, read);
                    }
                    else
                    {
                        Assert.Equal(0, read);
                    }
                }
            }),
            // Reader 4: TryComputeEnergy concurrent verification
            Task.Run(() =>
            {
                while (!cts.IsCancellationRequested)
                {
                    AudioTrackBounds b = track.GetBounds();
                    if (!b.HasData || b.RetainedLength < 600)
                        continue;

                    var seg = new AudioSegment(b.StreamEpoch, b.EndSampleExclusive - 600, b.EndSampleExclusive);
                    if (track.TryComputeEnergy(in seg, b.TimelineGeneration, out double actual, out AudioReadStatus status))
                    {
                        Assert.Equal(AudioReadStatus.Ok, status);
                        double expected = 0.0;
                        for (int i = 0; i < 600; i++)
                        {
                            double v = EncodeSample(seg.StreamEpoch, seg.StartSample + i);
                            expected += v * v;
                        }
                        Assert.Equal(expected, actual);
                        Interlocked.Increment(ref verifiedEnergyChecks);
                    }
                }
            }),
        ];

        // Writer: pushes high-frequency frames with periodic same-epoch discontinuities and epoch switches.
        float[] writeBuf = new float[writerChunk];
        long epoch = 1;
        long samplePos = 0;
        for (int w = 0; w < totalWrites; w++)
        {
            bool discontinuity = false;
            if (w > 0 && w % 1500 == 0)
            {
                epoch = (epoch % 25) + 1;
                samplePos = 0;
            }
            else if (w > 0 && w % 700 == 0)
            {
                // Same-epoch discontinuity jump to stress cross-chunk generation checks.
                samplePos += 500;
                discontinuity = true;
            }

            for (int i = 0; i < writerChunk; i++)
                writeBuf[i] = EncodeSample(epoch, samplePos + i);

            track.Write(writeBuf, new AudioSegment(epoch, samplePos, samplePos + writerChunk), discontinuity);
            samplePos += writerChunk;
        }

        cts.Cancel();
        await Task.WhenAll(readers);

        Assert.True(Volatile.Read(ref verifiedSamples) > 0, "Readers must complete verified reads.");
        Assert.True(Volatile.Read(ref verifiedEnergyChecks) > 0, "Energy reader must complete verified checks.");
        Assert.True(Volatile.Read(ref crossChunkReads) > 0, "Cross-chunk reader must complete >4096-sample reads.");
    }

    private static float[] CreateRamp(long startSample, int length)
    {
        float[] data = new float[length];
        for (int i = 0; i < length; i++)
            data[i] = startSample + i;
        return data;
    }
}
