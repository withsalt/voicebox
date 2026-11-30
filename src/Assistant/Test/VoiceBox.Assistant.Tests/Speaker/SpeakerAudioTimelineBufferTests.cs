using VoiceBox.Assistant.Modules.Speaker;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerAudioTimelineBufferTests
{
    [Fact]
    public void ContinuousAppend_SnapshotsExactSourceRange()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 4000, sampleRate: 16000);
        ring.Append(SpeakerTestProfiles.Frame(1, 0, Ramp(0, 320)));
        ring.Append(SpeakerTestProfiles.Frame(1, 320, Ramp(320, 320), sequence: 1));

        var destination = new float[100];
        Assert.True(ring.TrySnapshot(1, 300, 400, destination, out SpeakerTimelineFailure failure));
        Assert.Equal(SpeakerTimelineFailure.None, failure);
        Assert.Equal(300f, destination[0]);
        Assert.Equal(399f, destination[99]);
    }

    [Fact]
    public void WrapAround_KeepsNewestSuffixAndExpiresOlderAudio()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 1000, sampleRate: 16000);
        for (int i = 0; i < 5; i++)
            ring.Append(SpeakerTestProfiles.Frame(1, i * 400, Ramp(i * 400, 400), sequence: i));

        Assert.True(ring.TryGetBounds(out long epoch, out long segmentStart, out long retainedStart, out long end));
        Assert.Equal(1, epoch);
        Assert.Equal(2000, end);
        Assert.Equal(1000, retainedStart);
        Assert.Equal(0, segmentStart); // Retention does not move the hop-grid origin.

        var destination = new float[200];
        Assert.False(ring.TrySnapshot(1, 900, 1100, destination, out SpeakerTimelineFailure expired));
        Assert.Equal(SpeakerTimelineFailure.AudioExpired, expired);
        Assert.True(ring.TrySnapshot(1, 1800, 2000, destination, out _));
        Assert.Equal(1800f, destination[0]);
        Assert.Equal(1999f, destination[199]);
    }

    [Fact]
    public void Gap_FailsQueriesThatCrossItButServesTheNewSuffix()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8000, sampleRate: 16000);
        ring.Append(SpeakerTestProfiles.Frame(1, 0, Ramp(0, 800)));
        int generationBefore = ring.GapGeneration;
        // Missing [800, 1200): the producer dropped a frame.
        ring.Append(SpeakerTestProfiles.Frame(1, 1200, Ramp(1200, 800), sequence: 3));
        ring.Append(SpeakerTestProfiles.Frame(1, 2000, Ramp(2000, 800), sequence: 4));

        Assert.NotEqual(generationBefore, ring.GapGeneration);
        var destination = new float[1200];
        Assert.False(ring.TrySnapshot(1, 600, 1600, destination, out SpeakerTimelineFailure crossing));
        Assert.Equal(SpeakerTimelineFailure.TimelineGap, crossing);
        Assert.True(ring.TrySnapshot(1, 1200, 2400, destination, out _));
        Assert.Equal(1200f, destination[0]);
        Assert.Equal(2399f, destination[1199]);
    }

    [Fact]
    public void EpochChange_ResetsCoordinatesAndRejectsOldEpoch()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8000, sampleRate: 16000);
        ring.Append(SpeakerTestProfiles.Frame(1, 0, Ramp(0, 800)));
        ring.Append(SpeakerTestProfiles.Frame(2, 0, Ramp(5000, 800)));

        var destination = new float[800];
        Assert.False(ring.TrySnapshot(1, 0, 800, destination, out SpeakerTimelineFailure failure));
        Assert.Equal(SpeakerTimelineFailure.StreamEpochMismatch, failure);
        Assert.True(ring.TrySnapshot(2, 0, 800, destination, out _));
        Assert.Equal(5000f, destination[0]);
    }

    [Fact]
    public void NotYetAvailable_AndFormatMismatch_AreReported()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8000, sampleRate: 16000);
        ring.Append(SpeakerTestProfiles.Frame(1, 0, Ramp(0, 800)));
        var destination = new float[400];
        Assert.False(ring.TrySnapshot(1, 600, 1000, destination, out SpeakerTimelineFailure failure));
        Assert.Equal(SpeakerTimelineFailure.NotYetAvailable, failure);

        var stereo = SpeakerTestProfiles.Frame(1, 800, Ramp(800, 400), sequence: 1) with { Channels = 2 };
        Assert.False(ring.Append(stereo));
        Assert.True(ring.TryGetBounds(out _, out long segmentStart, out _, out long end));
        Assert.Equal(800, end);
        Assert.Equal(800, segmentStart);
    }

    [Fact]
    public void SpeechCount_UsesEnergyMaskOverTenMillisecondFrames()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8000, sampleRate: 16000);
        float[] audio = new float[1600];
        for (int i = 800; i < 1600; i++)
            audio[i] = (i & 1) == 0 ? 0.2f : -0.2f;
        ring.Append(SpeakerTestProfiles.Frame(1, 0, audio));

        Assert.True(ring.TryCountSpeechSamples(1, 0, 1600, 0.01f, out int speech, out _));
        Assert.Equal(800, speech);
    }

    [Fact]
    public void SpeechCount_HandlesRingWrapAndPartialFrame()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 13, sampleRate: 1000);
        float[] audio = new float[30];
        Array.Fill(audio, 0.1f, 18, 10);
        Array.Fill(audio, 0.5f, 28, 2);
        ring.Append(SpeakerTestProfiles.Frame(1, 0, audio) with { SampleRate = 1000 });

        Assert.True(ring.TryCountSpeechSamples(1, 18, 30, 0.2f, out int speech, out _));
        Assert.Equal(2, speech);
    }

    [Fact]
    public void SpeechCount_IgnoresNonFiniteSamplesAcrossRingWrap()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8, sampleRate: 1000);
        float[] audio = [0.5f, float.NaN, float.PositiveInfinity, 0.5f, float.NegativeInfinity];
        ring.Append(SpeakerTestProfiles.Frame(1, 6, audio) with { SampleRate = 1000 });

        Assert.True(ring.TryCountSpeechSamples(1, 6, 11, 0.2f, out int speech, out _));
        Assert.Equal(2, speech);
    }

    [Fact]
    public void SpeechCount_HandlesTheEndOfTheSampleTimeline()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8, sampleRate: 1000);
        float[] audio = [0.5f, 0.5f];
        ring.Append(SpeakerTestProfiles.Frame(1, long.MaxValue - 2, audio) with { SampleRate = 1000 });

        Assert.True(ring.TryCountSpeechSamples(1, long.MaxValue - 2, long.MaxValue, 0.2f, out int speech, out _));
        Assert.Equal(2, speech);
    }

    [Fact]
    public async Task ConcurrentAppendAndSnapshot_NeverThrowOrReadOutOfBounds()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 4000, sampleRate: 16000);
        using var stop = new CancellationTokenSource(TimeSpan.FromMilliseconds(300));
        Task producer = Task.Run(() =>
        {
            long position = 0;
            long sequence = 0;
            while (!stop.IsCancellationRequested)
            {
                ring.Append(SpeakerTestProfiles.Frame(1, position, Ramp(position, 160), sequence++));
                position += 160;
            }
        });
        Task consumer = Task.Run(() =>
        {
            var destination = new float[1000];
            while (!stop.IsCancellationRequested)
            {
                if (ring.TryGetBounds(out long epoch, out _, out long retained, out long end) && end - retained >= 1000)
                {
                    if (ring.TrySnapshot(epoch, end - 1000, end, destination, out _))
                        Assert.Equal(RampValue(end - 1000), destination[0]);
                }
            }
        });
        await Task.WhenAll(producer, consumer);
    }

    [Fact]
    public void CompactedSpeech_StripsSilenceAndRetainsSingleBridgeFrame()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 16000, sampleRate: 16000);
        // 100ms silence + 100ms speech + 10ms single-frame silence bridge + 100ms speech + 200ms silence = 510ms (8160 samples).
        float[] audio = new float[8160];
        FillAlternating(audio, 1600, 1600, 0.25f);
        FillAlternating(audio, 3360, 1600, 0.30f);
        ring.Append(SpeakerTestProfiles.Frame(1, 0, audio));

        Assert.True(ring.TryMeasureCompactedSpeech(1, 0, 8160, 0.01f, false, 0.35f, 0.01f, out SpeakerCompactedSpeechMetrics metrics, out SpeakerTimelineFailure failure));
        Assert.Equal(SpeakerTimelineFailure.None, failure);
        Assert.Equal(3200, metrics.RawSpeechSamples);
        Assert.Equal(3360, metrics.CompactedSpeechSamples); // 1600 + 160 bridge + 1600.
        Assert.Equal(0, metrics.EchoMaskedSamples);
        Assert.Equal(8160 - 3360, metrics.SilenceSamples);

        var compacted = new float[8160];
        Assert.True(ring.TryCompactSpeech(1, 0, 8160, 0.01f, false, 0.35f, 0.01f, 8160, compacted, out SpeakerCompactedAudioStats stats, out _));
        Assert.Equal(metrics.CompactedSpeechSamples, stats.CompactedSamples);
        Assert.Equal(3200, stats.TotalActiveSpeechSamples);
        Assert.Equal(0.25f, MathF.Abs(compacted[0]), 4);
        Assert.Equal(0f, compacted[1600]); // Preserved 10ms bridge frame.
        Assert.Equal(0.30f, MathF.Abs(compacted[1760]), 4);
    }

    [Fact]
    public void CompactedSpeech_NearEndMaskStripsEchoLikeAndLowNearEndFrames()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 16000, sampleRate: 16000);
        // 300ms (4800 samples) energetic audio:
        // [0, 1600): echo-like (IsEchoLike=true)
        // [1600, 3200): low near-end prob (0.15) with active render
        // [3200, 4800): strong near-end glimpse (0.90) with active render
        float[] audio = new float[4800];
        FillAlternating(audio, 0, 1600, 0.20f);
        FillAlternating(audio, 1600, 1600, 0.25f);
        FillAlternating(audio, 3200, 1600, 0.35f);
        ring.Append(SpeakerTestProfiles.Frame(1, 0, audio) with { RenderRms = 0.08f });

        ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, 1600, 0.10f, IsNearEndSpeech: false, IsEchoLike: true, 0.85f));
        ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 1600, 3200, 0.15f, IsNearEndSpeech: false, IsEchoLike: false, 0.60f));
        ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 3200, 4800, 0.90f, IsNearEndSpeech: true, IsEchoLike: false, 0.10f));

        // Clean mode ignores near-end DTD mask and keeps all 4800 energetic samples.
        Assert.True(ring.TryMeasureCompactedSpeech(1, 0, 4800, 0.01f, useNearEndMask: false, 0.35f, 0.01f, out SpeakerCompactedSpeechMetrics clean, out _));
        Assert.Equal(4800, clean.CompactedSpeechSamples);
        Assert.Equal(0, clean.EchoMaskedSamples);

        // Near-end mode strips both [0, 1600) echo-like and [1600, 3200) low-prob frames.
        Assert.True(ring.TryMeasureCompactedSpeech(1, 0, 4800, 0.01f, useNearEndMask: true, 0.35f, 0.01f, out SpeakerCompactedSpeechMetrics nearEnd, out _));
        Assert.Equal(1600, nearEnd.CompactedSpeechSamples);
        Assert.Equal(3200, nearEnd.EchoMaskedSamples);

        var output = new float[4800];
        Assert.True(ring.TryCompactSpeech(1, 0, 4800, 0.01f, useNearEndMask: true, 0.35f, 0.01f, 4800, output, out SpeakerCompactedAudioStats stats, out _));
        Assert.Equal(1600, stats.CompactedSamples);
        Assert.Equal(3200, stats.EchoMaskedSamples);
        Assert.Equal(0.90f, stats.MeanNearEndProbability, 3);
        Assert.Equal(1.0f, stats.RenderActiveRatio, 3);
        Assert.Equal(0.35f, MathF.Abs(output[0]), 4);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(160)]
    [InlineData(640)]
    public void NearEndQuality_BeforeDelayedAudio_RetainsSourceAlignedMask(int aecDelaySamples)
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8000, sampleRate: 16000);
        var audio = new float[1600];
        FillAlternating(audio, 0, 960, 0.20f);
        FillAlternating(audio, 960, 640, 0.35f);

        // Identity audio arrives before DTD in each callback, but its source interval lags by the AEC delay.
        for (int callbackEnd = 160; callbackEnd <= audio.Length + aecDelaySamples; callbackEnd += 160)
        {
            int audioStart = callbackEnd - 160 - aecDelaySamples;
            if (audioStart >= 0)
            {
                ring.Append(SpeakerTestProfiles.Frame(1, audioStart, audio.AsSpan(audioStart, 160).ToArray()));
            }

            if (callbackEnd <= audio.Length && callbackEnd % 320 == 0)
            {
                bool isEcho = callbackEnd <= 960;
                ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, callbackEnd - 320, callbackEnd, isEcho ? 0.10f : 0.90f, !isEcho, isEcho, 0f));
            }
        }

        Assert.True(ring.TryMeasureCompactedSpeech(1, 0, audio.Length, 0.01f, true, 0.30f, 0.01f, out SpeakerCompactedSpeechMetrics metrics, out _));
        Assert.True(metrics.HasDtdMask);
        Assert.Equal(960, metrics.EchoMaskedSamples);
        Assert.Equal(640, metrics.CompactedSpeechSamples);

        var output = new float[audio.Length];
        Assert.True(ring.TryCompactSpeech(1, 0, audio.Length, 0.01f, true, 0.30f, 0.01f, audio.Length, output, out SpeakerCompactedAudioStats stats, out _));
        Assert.Equal(960, stats.EchoMaskedSamples);
        Assert.Equal(640, stats.CompactedSamples);
        Assert.Equal(0.90f, stats.MeanNearEndProbability, 3);
        Assert.Equal(audio.AsSpan(960).ToArray(), output.AsSpan(0, stats.CompactedSamples).ToArray());
    }

    [Fact]
    public void NearEndQuality_BeforeAudio_PreservesRenderMetadataWhenAudioArrives()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8000, sampleRate: 16000);
        ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, 320, 0.10f, false, false, 0f));
        Assert.False(ring.TryGetBounds(out _, out _, out _, out _));

        var audio = new float[320];
        FillAlternating(audio, 0, audio.Length, 0.20f);
        var frame = SpeakerTestProfiles.Frame(1, 0, audio) with
        {
            RenderRms = 0.08f,
        };
        ring.Append(in frame);

        Assert.True(ring.TryMeasureCompactedSpeech(1, 0, audio.Length, 0.01f, true, 0.30f, 0.01f, out SpeakerCompactedSpeechMetrics metrics, out _));
        Assert.Equal(320, metrics.EchoMaskedSamples);
        Assert.Equal(0, metrics.CompactedSpeechSamples);
    }

    [Fact]
    public void NearEndQuality_EpochChange_DiscardsStaleQualityAndRetainsNewEpochQualityBeforeAudio()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8000, sampleRate: 16000);
        var audio = new float[320];
        FillAlternating(audio, 0, audio.Length, 0.20f);
        ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, 320, 0.10f, false, true, 0f));
        ring.Append(SpeakerTestProfiles.Frame(2, 0, audio));
        ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 320, 640, 0.10f, false, true, 0f));
        ring.Append(SpeakerTestProfiles.Frame(2, 320, audio));

        Assert.True(ring.TryMeasureCompactedSpeech(2, 0, 640, 0.01f, true, 0.30f, 0.01f, out SpeakerCompactedSpeechMetrics clean, out _));
        Assert.False(clean.HasDtdMask);
        Assert.Equal(640, clean.CompactedSpeechSamples);

        ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(3, 0, 320, 0.10f, false, true, 0f));
        ring.Append(SpeakerTestProfiles.Frame(3, 0, audio));

        Assert.True(ring.TryMeasureCompactedSpeech(3, 0, 320, 0.01f, true, 0.30f, 0.01f, out SpeakerCompactedSpeechMetrics echo, out _));
        Assert.Equal(320, echo.EchoMaskedSamples);
    }

    [Fact]
    public void NearEndQuality_Clear_DiscardsPendingQuality()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8000, sampleRate: 16000);
        var audio = new float[320];
        FillAlternating(audio, 0, audio.Length, 0.20f);
        ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, 320, 0.10f, false, true, 0f));
        ring.Clear();
        ring.Append(SpeakerTestProfiles.Frame(1, 0, audio));

        Assert.True(ring.TryMeasureCompactedSpeech(1, 0, audio.Length, 0.01f, true, 0.30f, 0.01f, out SpeakerCompactedSpeechMetrics metrics, out _));
        Assert.False(metrics.HasDtdMask);
        Assert.Equal(audio.Length, metrics.CompactedSpeechSamples);
    }

    [Fact]
    public void NearEndQuality_TimelineRewind_DiscardsPendingQuality()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 8000, sampleRate: 16000);
        var audio = new float[960];
        FillAlternating(audio, 0, audio.Length, 0.20f);
        ring.Append(SpeakerTestProfiles.Frame(1, 320, audio.AsSpan(0, 320).ToArray()));
        ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 640, 960, 0.10f, false, true, 0f));
        ring.Append(SpeakerTestProfiles.Frame(1, 0, audio, discontinuity: true));

        Assert.True(ring.TryMeasureCompactedSpeech(1, 0, audio.Length, 0.01f, true, 0.30f, 0.01f, out SpeakerCompactedSpeechMetrics metrics, out _));
        Assert.False(metrics.HasDtdMask);
        Assert.Equal(audio.Length, metrics.CompactedSpeechSamples);
    }

    [Fact]
    public void NearEndQuality_PendingCapacityExceeded_KeepsNewestQualityThroughRingWrap()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 640, sampleRate: 16000);
        for (int i = 0; i < 100; i++)
        {
            bool isEcho = (i & 1) == 0;
            ring.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, i * 320, (i + 1) * 320, isEcho ? 0.10f : 0.90f, !isEcho, isEcho, 0f));
        }

        var audio = new float[640];
        FillAlternating(audio, 0, audio.Length, 0.20f);
        ring.Append(SpeakerTestProfiles.Frame(1, 31360, audio));

        Assert.True(ring.TryMeasureCompactedSpeech(1, 31360, 32000, 0.01f, true, 0.30f, 0.01f, out SpeakerCompactedSpeechMetrics metrics, out _));
        Assert.Equal(320, metrics.EchoMaskedSamples);
        Assert.Equal(320, metrics.CompactedSpeechSamples);
    }

    [Fact]
    public void CompactedSpeech_CapsToMaxOutputSamplesKeepingNewestFramesInChronologicalOrder()
    {
        var ring = new SpeakerAudioTimelineBuffer(capacitySamples: 16000, sampleRate: 16000);
        // 5 frames of 10ms each (800 samples) with distinct amplitudes 0.1..0.5.
        float[] audio = new float[800];
        for (int f = 0; f < 5; f++)
            FillAlternating(audio, f * 160, 160, 0.1f * (f + 1));
        ring.Append(SpeakerTestProfiles.Frame(1, 0, audio));

        var output = new float[320];
        Assert.True(ring.TryCompactSpeech(1, 0, 800, 0.01f, false, 0.35f, 0.01f, maxOutputSamples: 320, output, out SpeakerCompactedAudioStats stats, out _));
        Assert.Equal(320, stats.CompactedSamples);
        // Newest two 10ms frames are frame 3 (0.4f) then frame 4 (0.5f) in chronological order.
        Assert.Equal(0.4f, MathF.Abs(output[0]), 4);
        Assert.Equal(0.5f, MathF.Abs(output[160]), 4);
    }

    private static void FillAlternating(float[] buffer, int offset, int count, float amplitude)
    {
        for (int i = 0; i < count; i++)
            buffer[offset + i] = (i & 1) == 0 ? amplitude : -amplitude;
    }

    /// <summary>Sample value encoding its position; wrapped so it stays exactly representable as a float.</summary>
    private static float RampValue(long position) => position & 0xFFFFF;

    private static float[] Ramp(long start, int length)
    {
        var audio = new float[length];
        for (int i = 0; i < length; i++)
            audio[i] = RampValue(start + i);
        return audio;
    }
}
