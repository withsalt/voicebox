using Xunit;

namespace VoiceBox.Wakeup.OpenWakeWord.Tests;

public sealed class OpenWakeWordTimingTests
{
    [Theory]
    [InlineData(1280L, 0, 16000, 1, 0L, 80L)]
    [InlineData(16000L, 0, 16000, 1, 920L, 80L)]
    [InlineData(16320L, 320, 16000, 1, 920L, 80L)]
    [InlineData(17120L, 1120, 16000, 1, 920L, 80L)]
    [InlineData(16000L, 0, 16000, 0, 920L, 80L)]
    [InlineData(16000L, 0, 16000, 3, 760L, 240L)]
    [InlineData(1280L, 0, 16000, 3, 0L, 80L)]
    [InlineData(640L, 1280, 16000, 1, 0L, 0L)]
    [InlineData(-320L, 0, 16000, 1, 0L, 0L)]
    [InlineData(16000L, -320, 16000, -2, 920L, 80L)]
    [InlineData(16000L, 0, 0, 1, 0L, 0L)]
    public void ComputeEventTiming_BoundaryInputs_EnforcesCausalEndAndDurationContract(
        long processedSampleIndex,
        int bufferedSamples,
        int sampleRate,
        int patience,
        long expectedStartMs,
        long expectedDurationMs)
    {
        // Arrange & Act
        OpenWakeWordService.ComputeEventTiming(processedSampleIndex, bufferedSamples, sampleRate, patience, out long startTimeMs, out long durationMs);

        // Assert
        Assert.Equal(expectedStartMs, startTimeMs);
        Assert.Equal(expectedDurationMs, durationMs);
        long expectedEndMs = sampleRate > 0 ? Math.Max(0L, processedSampleIndex - Math.Max(0, bufferedSamples)) * 1000L / sampleRate : 0L;
        Assert.Equal(expectedEndMs, startTimeMs + durationMs);
    }
}
