using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerTimelineCompactionTests
{
    private const int SampleRate = 16000;
    private const int FrameSamples = 160; // 10ms at 16kHz

    [Fact]
    public void TryCompactSpeech_BridgesSingleFrameSilenceAndDropsMultiFrameSilence()
    {
        var buffer = new SpeakerAudioTimelineBuffer(capacitySamples: SampleRate * 2, SampleRate);
        // Layout (9 frames = 90ms): [S, S, 0, S, S, 0, 0, 0, S]
        // Expected kept: frames 0, 1, 2 (1-frame bridge!), 3, 4, 8 => 6 frames = 960 samples.
        var pcm = new float[9 * FrameSamples];
        FillSpeechFrame(pcm, 0);
        FillSpeechFrame(pcm, 1);
        FillSpeechFrame(pcm, 3);
        FillSpeechFrame(pcm, 4);
        FillSpeechFrame(pcm, 8);

        Assert.True(buffer.Append(CreateFrame(epoch: 1, start: 0, pcm)));

        bool measured = buffer.TryMeasureCompactedSpeech(
            streamEpoch: 1,
            start: 0,
            end: pcm.Length,
            minFrameRms: 0.05f,
            useNearEndMask: false,
            minNearEndProbability: 0.25f,
            renderActiveRms: 0.02f,
            out SpeakerCompactedSpeechMetrics metrics,
            out SpeakerTimelineFailure measureFailure);

        Assert.True(measured);
        Assert.Equal(SpeakerTimelineFailure.None, measureFailure);
        Assert.Equal(6 * FrameSamples, metrics.CompactedSpeechSamples);
        Assert.Equal(5 * FrameSamples, metrics.RawSpeechSamples);
        Assert.Equal(3 * FrameSamples, metrics.SilenceSamples);

        var destination = new float[pcm.Length];
        bool compacted = buffer.TryCompactSpeech(
            streamEpoch: 1,
            start: 0,
            end: pcm.Length,
            minFrameRms: 0.05f,
            useNearEndMask: false,
            minNearEndProbability: 0.25f,
            renderActiveRms: 0.02f,
            maxOutputSamples: destination.Length,
            destination,
            out SpeakerCompactedAudioStats stats,
            out SpeakerTimelineFailure compactFailure);

        Assert.True(compacted);
        Assert.Equal(SpeakerTimelineFailure.None, compactFailure);
        Assert.Equal(metrics.CompactedSpeechSamples, stats.CompactedSamples);
        Assert.Equal(5 * FrameSamples, stats.TotalActiveSpeechSamples);
    }

    [Fact]
    public void TryCompactSpeech_AppliesOutOfOrderNearEndQualityAndSuppressesEchoMaskedFrames()
    {
        var buffer = new SpeakerAudioTimelineBuffer(capacitySamples: SampleRate * 2, SampleRate);
        // 6 frames of speech (960 samples). Mark frames 2 & 3 as echo-like BEFORE PCM arrives!
        buffer.RecordNearEndQuality(new SpeakerNearEndFrameQuality(
            StreamEpoch: 1,
            StartSample: 2 * FrameSamples,
            EndSampleExclusive: 4 * FrameSamples,
            NearEndProbability: 0.05f,
            IsNearEndSpeech: false,
            IsEchoLike: true));
        buffer.RecordNearEndQuality(new SpeakerNearEndFrameQuality(
            StreamEpoch: 1,
            StartSample: 0,
            EndSampleExclusive: 2 * FrameSamples,
            NearEndProbability: 0.90f,
            IsNearEndSpeech: true,
            IsEchoLike: false));

        var pcm = new float[6 * FrameSamples];
        for (int f = 0; f < 6; f++)
            FillSpeechFrame(pcm, f);

        Assert.True(buffer.Append(CreateFrame(epoch: 1, start: 0, pcm, renderRms: 0.10f)));

        var destination = new float[pcm.Length];
        bool masked = buffer.TryCompactSpeech(
            streamEpoch: 1,
            start: 0,
            end: pcm.Length,
            minFrameRms: 0.05f,
            useNearEndMask: true,
            minNearEndProbability: 0.25f,
            renderActiveRms: 0.02f,
            maxOutputSamples: destination.Length,
            destination,
            out SpeakerCompactedAudioStats maskedStats,
            out SpeakerTimelineFailure failure);

        Assert.True(masked);
        Assert.Equal(SpeakerTimelineFailure.None, failure);
        Assert.Equal(2 * FrameSamples, maskedStats.EchoMaskedSamples);
        Assert.Equal(4 * FrameSamples, maskedStats.CompactedSamples);

        bool unmasked = buffer.TryCompactSpeech(
            streamEpoch: 1,
            start: 0,
            end: pcm.Length,
            minFrameRms: 0.05f,
            useNearEndMask: false,
            minNearEndProbability: 0.25f,
            renderActiveRms: 0.02f,
            maxOutputSamples: destination.Length,
            destination,
            out SpeakerCompactedAudioStats unmaskedStats,
            out _);

        Assert.True(unmasked);
        Assert.Equal(0, unmaskedStats.EchoMaskedSamples);
        Assert.Equal(6 * FrameSamples, unmaskedStats.CompactedSamples);
    }

    [Fact]
    public void TrySnapshot_ReportsTimelineGapAndStreamEpochMismatch()
    {
        var buffer = new SpeakerAudioTimelineBuffer(capacitySamples: SampleRate, SampleRate);
        var frameA = new float[2 * FrameSamples];
        var frameB = new float[2 * FrameSamples];
        FillSpeechFrame(frameA, 0);
        FillSpeechFrame(frameB, 0);

        Assert.True(buffer.Append(CreateFrame(epoch: 1, start: 0, frameA)));
        Assert.True(buffer.Append(CreateFrame(epoch: 1, start: 4 * FrameSamples, frameB)));

        var scratch = new float[2 * FrameSamples];
        Assert.False(buffer.TrySnapshot(1, 0, 2 * FrameSamples, scratch, out SpeakerTimelineFailure gapFailure));
        Assert.Equal(SpeakerTimelineFailure.TimelineGap, gapFailure);

        Assert.False(buffer.TrySnapshot(2, 4 * FrameSamples, 6 * FrameSamples, scratch, out SpeakerTimelineFailure epochFailure));
        Assert.Equal(SpeakerTimelineFailure.StreamEpochMismatch, epochFailure);

        Assert.True(buffer.TrySnapshot(1, 4 * FrameSamples, 6 * FrameSamples, scratch, out SpeakerTimelineFailure okFailure));
        Assert.Equal(SpeakerTimelineFailure.None, okFailure);
    }

    [Fact]
    public void TryCompactSpeech_DoesNotBridgeSilenceBetweenEchoMaskedFrames()
    {
        var buffer = new SpeakerAudioTimelineBuffer(capacitySamples: SampleRate * 2, SampleRate);
        // Layout: [EchoActive, Silence, EchoActive] -> neighbors are dropped as echo, so middle silence must NOT be bridged.
        var pcm = new float[3 * FrameSamples];
        FillSpeechFrame(pcm, 0);
        FillSpeechFrame(pcm, 2);

        Assert.True(buffer.Append(CreateFrame(epoch: 1, start: 0, pcm, renderRms: 0.10f)));
        buffer.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, FrameSamples, 0.05f, IsNearEndSpeech: false, IsEchoLike: true));
        buffer.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 2 * FrameSamples, 3 * FrameSamples, 0.05f, IsNearEndSpeech: false, IsEchoLike: true));

        var destination = new float[pcm.Length];
        Assert.True(buffer.TryCompactSpeech(1, 0, pcm.Length, 0.05f, true, 0.25f, 0.02f, destination.Length, destination, out SpeakerCompactedAudioStats stats, out _));
        Assert.Equal(0, stats.CompactedSamples);
        Assert.Equal(2 * FrameSamples, stats.EchoMaskedSamples);
    }

    [Fact]
    public void RecordNearEndQuality_IgnoresStaleEpoch_WithoutWipingCurrentEpochPendingQueue()
    {
        var buffer = new SpeakerAudioTimelineBuffer(capacitySamples: SampleRate * 2, SampleRate);
        var first = new float[2 * FrameSamples];
        var second = new float[2 * FrameSamples];
        FillSpeechFrame(first, 0);
        FillSpeechFrame(first, 1);
        FillSpeechFrame(second, 0);
        FillSpeechFrame(second, 1);

        Assert.True(buffer.Append(CreateFrame(epoch: 2, start: 0, first, renderRms: 0.10f)));
        // Pending epoch-2 DTD for future audio [320, 640).
        buffer.RecordNearEndQuality(new SpeakerNearEndFrameQuality(2, 2 * FrameSamples, 4 * FrameSamples, 0.05f, IsNearEndSpeech: false, IsEchoLike: true));
        // Late stale epoch-1 DTD must NOT wipe epoch-2 pending queue.
        buffer.RecordNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, 2 * FrameSamples, 0.90f, IsNearEndSpeech: true, IsEchoLike: false));
        Assert.True(buffer.Append(CreateFrame(epoch: 2, start: 2 * FrameSamples, second, renderRms: 0.10f)));

        var destination = new float[4 * FrameSamples];
        Assert.True(buffer.TryCompactSpeech(2, 0, 4 * FrameSamples, 0.05f, true, 0.25f, 0.02f, destination.Length, destination, out SpeakerCompactedAudioStats stats, out _));
        Assert.Equal(2 * FrameSamples, stats.EchoMaskedSamples);
        Assert.Equal(2 * FrameSamples, stats.CompactedSamples);
    }

    private static void FillSpeechFrame(float[] pcm, int frameIndex)
    {
        int offset = frameIndex * FrameSamples;
        for (int i = 0; i < FrameSamples; i++)
            pcm[offset + i] = 0.30f * MathF.Sin(2f * MathF.PI * 400f * i / SampleRate);
    }

    private static SpeakerCaptureFrame CreateFrame(long epoch, long start, float[] audio, float renderRms = 0f)
        => new(
            new CaptureRange(epoch, 1, 1, start, start + audio.Length, TimestampTicks: 1),
            SampleRate,
            1,
            audio,
            HasDiscontinuity: false,
            FrontendFingerprint: "test-fp",
            RenderRms: renderRms);
}
