using VoiceBox.Assistant.Api.Configuration;

namespace VoiceBox.Assistant.CoreDomain.Audio;

/// <summary>
/// 纯函数式 <see cref="AudioBuffer.Processed"/> 容量计算器（单位：交错样本数）。
/// 通过 <see cref="AudioRetentionRequirement"/> 聚合各能力模块的保留需求，不硬引用任何具体能力模块。
/// </summary>
internal static class AudioBufferCapacityCalculator
{
    public const int MinimumRetentionMs = 30_000;
    public const int SafetyMarginMs = 5_000;

    public static int CalculateProcessedCapacitySamples(
        PcmFormat format,
        VoiceAssistantOptions options,
        ReadOnlySpan<AudioRetentionRequirement> capabilityRequirements = default,
        bool wakeupEnabled = true,
        bool bargeInEnabled = true)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (!format.IsValid)
            throw new ArgumentOutOfRangeException(nameof(format), "Audio format must have positive sample rate and channel count.");

        Int128 marginSamples = SamplesFromMilliseconds(SafetyMarginMs, format);
        Int128 requiredSamples = SamplesFromMilliseconds(MinimumRetentionMs, format) + marginSamples;

        if (wakeupEnabled)
            requiredSamples = MaxWithDuration(requiredSamples, options.Wakeup.PreRoll, format, marginSamples);

        TimeSpan gateDuration = bargeInEnabled && options.BargeIn.MinDuration > options.ListeningMinDuration
            ? options.BargeIn.MinDuration
            : options.ListeningMinDuration;
        requiredSamples = MaxWithDuration(requiredSamples, gateDuration, format, marginSamples);

        for (int i = 0; i < capabilityRequirements.Length; i++)
        {
            AudioRetentionRequirement req = capabilityRequirements[i];
            ArgumentOutOfRangeException.ThrowIfNegative(req.DurationMs, nameof(capabilityRequirements));
            ArgumentOutOfRangeException.ThrowIfNegative(req.MinSamples, nameof(capabilityRequirements));

            Int128 durationSamples = SamplesFromMilliseconds(req.DurationMs, format);
            Int128 reqSamples = durationSamples > req.MinSamples ? durationSamples : req.MinSamples;
            Int128 totalWithMargin = reqSamples + marginSamples;
            if (totalWithMargin > requiredSamples)
                requiredSamples = totalWithMargin;
        }

        if (requiredSamples <= 0 || requiredSamples > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(options), $"Calculated AudioBuffer capacity ({requiredSamples} samples) exceeds supported range.");

        return (int)requiredSamples;
    }

    private static Int128 MaxWithDuration(Int128 currentMax, TimeSpan duration, PcmFormat format, Int128 marginSamples)
    {
        if (duration <= TimeSpan.Zero)
            return currentMax;

        double roundedMs = Math.Round(duration.TotalMilliseconds);
        if (!double.IsFinite(roundedMs) || roundedMs > int.MaxValue)
            throw new ArgumentOutOfRangeException(nameof(duration), $"Configured retention window ({duration}) exceeds supported range.");

        Int128 candidate = SamplesFromMilliseconds((int)roundedMs, format) + marginSamples;
        return candidate > currentMax ? candidate : currentMax;
    }

    private static Int128 SamplesFromMilliseconds(int durationMs, PcmFormat format)
        => durationMs <= 0 ? Int128.Zero : (Int128)durationMs * format.SampleRate * format.Channels / 1000;
}
