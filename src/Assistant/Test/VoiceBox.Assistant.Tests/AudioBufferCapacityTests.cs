using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Core.Models.Buffering;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class AudioBufferCapacityTests
{
    [Theory]
    [InlineData(16000, 1, 0, 0, 180, 560_000)]       // 30s baseline + 5s safety margin = 35s
    [InlineData(48000, 2, 0, 0, 180, 3_360_000)]     // 35s * 48kHz * 2ch
    [InlineData(16000, 1, 40_000, 0, 180, 720_000)]  // 40s wakeup pre-roll + 5s margin = 45s
    [InlineData(16000, 1, 0, 36_000, 180, 656_000)]  // 36s listening min + 5s margin = 41s
    [InlineData(16000, 1, 0, 0, 42_000, 752_000)]    // 42s barge-in min + 5s margin = 47s
    public void CalculateProcessedCapacitySamples_ConfiguredWindows_IncludesSafetyMarginAboveBaseline(
        int sampleRate,
        int channels,
        int wakeupPreRollMs,
        int listeningMinMs,
        int bargeInMinMs,
        int expectedSamples)
    {
        // Arrange
        var format = new PcmFormat(sampleRate, channels);
        var options = new VoiceAssistantOptions { ListeningMinDuration = TimeSpan.FromMilliseconds(listeningMinMs) };
        options.Wakeup.PreRoll = TimeSpan.FromMilliseconds(wakeupPreRollMs);
        options.BargeIn.MinDuration = TimeSpan.FromMilliseconds(bargeInMinMs);

        // Act
        int actual = AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(format, options);

        // Assert
        Assert.Equal(expectedSamples, actual);
    }

    [Fact]
    public void CalculateProcessedCapacitySamples_WithDynamicCapabilityRequirements_ExpandsCapacityAboveBaseline()
    {
        // Arrange
        var format = new PcmFormat(16000, 1);
        var options = new VoiceAssistantOptions();
        AudioRetentionRequirement[] bargeInReqs = [new AudioRetentionRequirement(DurationMs: 0, MinSamples: 680_000)];
        AudioRetentionRequirement[] speakerReqs = [new AudioRetentionRequirement(DurationMs: 45_000)];

        // Act
        int withBargeIn = AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(format, options, bargeInReqs);
        int withSpeaker = AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(format, options, speakerReqs);

        // Assert: Each requirement adds 5s (80,000 samples) safety margin.
        Assert.Equal(760_000, withBargeIn);
        Assert.Equal(800_000, withSpeaker);
        Assert.True(withBargeIn > 560_000);
        Assert.True(withSpeaker > 560_000);
    }

    [Fact]
    public void CalculateProcessedCapacitySamples_OverflowingWindowOrInvalidInputs_ThrowsFailFast()
    {
        // Arrange
        var hugeFormat = new PcmFormat(192_000, 8);
        var options = new VoiceAssistantOptions();
        options.Wakeup.PreRoll = TimeSpan.FromMilliseconds(2_000_000);

        // Act & Assert
        var validFormat = new PcmFormat(16000, 1);
        var defaultOptions = new VoiceAssistantOptions();
        Assert.Throws<ArgumentOutOfRangeException>(() => AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(hugeFormat, options));
        Assert.Throws<ArgumentOutOfRangeException>(() => AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(new PcmFormat(0, 1), defaultOptions));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(validFormat, defaultOptions, [new AudioRetentionRequirement(-1)]));
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(validFormat, defaultOptions, [new AudioRetentionRequirement(0, -1)]));
    }

    [Fact]
    public void AudioBuffer_WriteReadAndReset_TracksProcessedSamplesCleanly()
    {
        // Arrange
        var buffer = new AudioBuffer(1024);
        float[] samples = [0.1f, 0.2f, 0.3f, 0.4f];
        var seg = new AudioSegment(1, 0, 4);

        // Act
        AudioWriteResult written = buffer.Processed.Write(samples, in seg);
        float[] readBack = new float[4];
        bool ok = buffer.Processed.TryReadRange(in seg, written.TimelineGeneration, readBack, out int samplesRead, out AudioReadStatus status);
        buffer.Reset();

        // Assert
        Assert.True(written.TimelineGeneration > 0);
        Assert.True(ok);
        Assert.Equal(4, samplesRead);
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(samples, readBack);
        Assert.False(buffer.Processed.GetBounds().HasData);
        Assert.Throws<ArgumentOutOfRangeException>(() => new AudioBuffer(0));
    }
}
