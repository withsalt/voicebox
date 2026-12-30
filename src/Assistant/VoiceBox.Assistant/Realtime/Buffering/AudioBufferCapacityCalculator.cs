using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Realtime.Buffering;

/// <summary>
/// Pure capacity calculator for <see cref="AudioBuffer.Processed"/> in interleaved samples.
/// </summary>
internal static class AudioBufferCapacityCalculator
{
    private const int MinimumRetentionMs = 30_000;
    private const int SafetyMarginMs = 5_000;

    public static int CalculateProcessedCapacitySamples(
        AssistantAudioFormat audioFormat,
        VoiceAssistantOptions options,
        BargeInRuntimeOptions? bargeInOptions,
        bool singleTalkEffective)
    {
        ArgumentNullException.ThrowIfNull(audioFormat);
        ArgumentNullException.ThrowIfNull(options);

        int sampleRate = audioFormat.AudioSampleRate;
        int channels = audioFormat.AudioChannels;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(channels);

        long marginSamples = SamplesFromMillisecondsChecked(SafetyMarginMs, sampleRate, channels);
        // Include safety margin above the 30s baseline so 30s BargeInDetector head trimming stays O(1)
        // and ASR SessionStart handshake always has headroom before ring wraparound.
        long requiredSamples = checked(SamplesFromMillisecondsChecked(MinimumRetentionMs, sampleRate, channels) + marginSamples);

        int wakeupPreRollMs = checked((int)Math.Round(options.Wakeup.PreRoll.TotalMilliseconds));
        if (wakeupPreRollMs > 0)
        {
            long wakeupSamples = checked(SamplesFromMillisecondsChecked(wakeupPreRollMs, sampleRate, channels) + marginSamples);
            requiredSamples = Math.Max(requiredSamples, wakeupSamples);
        }

        if (bargeInOptions is not null)
        {
            long bargeInSamples = checked((long)bargeInOptions.ReservoirSamples + bargeInOptions.DrainTimeoutSamples + marginSamples);
            requiredSamples = Math.Max(requiredSamples, bargeInSamples);
        }

        if (singleTalkEffective)
        {
            int minSpeechMs = checked((int)Math.Round(options.Speaker.MinSpeechDuration.TotalMilliseconds));
            int singleTalkMs = Math.Max(SpeakerDecisionPolicy.AudioRetentionMs, minSpeechMs);
            long singleTalkSamples = checked(SamplesFromMillisecondsChecked(singleTalkMs, sampleRate, channels) + marginSamples);
            requiredSamples = Math.Max(requiredSamples, singleTalkSamples);
        }

        int listeningMinDurationMs = checked((int)Math.Round(options.ListeningMinDuration.TotalMilliseconds));
        int bargeInMinDurationMs = checked((int)Math.Round(options.BargeIn.MinDuration.TotalMilliseconds));
        int gateMs = Math.Max(listeningMinDurationMs, bargeInMinDurationMs);
        if (gateMs > 0)
        {
            long gateSamples = checked(SamplesFromMillisecondsChecked(gateMs, sampleRate, channels) + marginSamples);
            requiredSamples = Math.Max(requiredSamples, gateSamples);
        }

        if (requiredSamples <= 0 || requiredSamples > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(options), $"Calculated AudioBuffer capacity ({requiredSamples} samples) exceeds supported range.");

        return (int)requiredSamples;
    }

    private static long SamplesFromMillisecondsChecked(int durationMs, int sampleRate, int channels)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(durationMs);
        long samplesPerSecond = checked((long)sampleRate * channels);
        return checked(durationMs * samplesPerSecond / 1000L);
    }
}
