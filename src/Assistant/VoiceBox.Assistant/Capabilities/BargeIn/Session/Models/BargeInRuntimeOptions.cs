using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;

/// <summary>
/// 冻结后的近端打断运行期预算配置：组合期一次性按采样率换算并冻结，确保在途采集不受配置变动影响。
/// </summary>
internal sealed class BargeInRuntimeOptions
{
    private BargeInRuntimeOptions(
        VoiceAssistantBargeInOptions options,
        BargeInTuning tuning,
        int minDurationMs,
        int effectiveMaxCandidateMs,
        int effectiveRecognitionAudioLimitMs,
        int reservoirMs,
        int reservoirSamples,
        int preRollSamples,
        int timelineAlignedAudioLimitSamples,
        int maxCandidateSamples,
        long maxCandidateAgeSamples,
        long recognitionAudioLimitSamples,
        int drainTimeoutSamples)
    {
        MinDurationMs = minDurationMs;
        MinRms = options.MinRms;
        ActiveNearEndWindowMs = tuning.ActiveNearEndWindowMs;
        PlaybackMaxCandidateMs = effectiveMaxCandidateMs;
        PlaybackRecognitionAudioLimitMs = effectiveRecognitionAudioLimitMs;
        ActiveNearEndEndSilenceMs = tuning.ActiveNearEndEndSilenceMs;
        ActiveNearEndCooldownMs = tuning.ActiveNearEndCooldownMs;
        EnableSpeakerSpeculativeDucking = options.EnableSpeculativeDucking;
        SpeakerSpeculativeDuckGain = tuning.SpeakerSpeculativeDuckGain;
        SpeakerFastConfirmThreshold = tuning.SpeakerFastConfirmThreshold;
        RetentionRequirement = new AudioRetentionRequirement(reservoirMs, reservoirSamples);
        ReservoirSamples = reservoirSamples;
        PreRollSamples = preRollSamples;
        TimelineAlignedAudioLimitSamples = timelineAlignedAudioLimitSamples;
        MaxCandidateSamples = maxCandidateSamples;
        MaxCandidateAgeSamples = maxCandidateAgeSamples;
        RecognitionAudioLimitSamples = recognitionAudioLimitSamples;
        DrainTimeoutSamples = drainTimeoutSamples;
    }

    public int MinDurationMs { get; }
    public float MinRms { get; }
    public int ActiveNearEndWindowMs { get; }
    public int PlaybackMaxCandidateMs { get; }
    public int PlaybackRecognitionAudioLimitMs { get; }
    public int ActiveNearEndEndSilenceMs { get; }
    public int ActiveNearEndCooldownMs { get; }
    public bool EnableSpeakerSpeculativeDucking { get; }
    public float SpeakerSpeculativeDuckGain { get; }
    public float SpeakerFastConfirmThreshold { get; }
    public AudioRetentionRequirement RetentionRequirement { get; }
    public int ReservoirSamples { get; }
    public int PreRollSamples { get; }
    public int TimelineAlignedAudioLimitSamples { get; }
    public int MaxCandidateSamples { get; }
    public long MaxCandidateAgeSamples { get; }
    public long RecognitionAudioLimitSamples { get; }
    public int DrainTimeoutSamples { get; }

    public static BargeInRuntimeOptions From(
        VoiceAssistantBargeInOptions options,
        PcmFormat format,
        bool identityRequired,
        int minIdentityCandidateMs = 0,
        BargeInTuning? tuning = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (!format.IsValid)
            throw new ArgumentOutOfRangeException(nameof(format), "Audio format must be valid.");

        if (options.MinDuration < TimeSpan.FromMilliseconds(1))
            throw new ArgumentOutOfRangeException(nameof(options), "BargeIn.MinDuration must be >= 1ms.");
        int minDurationMs = checked((int)Math.Round(options.MinDuration.TotalMilliseconds));
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(minDurationMs, nameof(options));

        BargeInTuning effectiveTuning = tuning ?? BargeInTuning.Default;
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(effectiveTuning.ActiveNearEndWindowMs, nameof(tuning));
        ArgumentOutOfRangeException.ThrowIfNegative(effectiveTuning.PlaybackMaxCandidateMs, nameof(tuning));
        ArgumentOutOfRangeException.ThrowIfNegative(effectiveTuning.PlaybackRecognitionAudioLimitMs, nameof(tuning));
        ArgumentOutOfRangeException.ThrowIfNegative(effectiveTuning.ActiveNearEndPreRollMs, nameof(tuning));
        ArgumentOutOfRangeException.ThrowIfNegative(effectiveTuning.ActiveNearEndEndSilenceMs, nameof(tuning));
        ArgumentOutOfRangeException.ThrowIfNegative(effectiveTuning.ActiveNearEndAudioDrainTimeoutMs, nameof(tuning));
        ArgumentOutOfRangeException.ThrowIfNegative(effectiveTuning.ActiveNearEndCooldownMs, nameof(tuning));
        if (effectiveTuning.AcousticPathChangeGuardMs is < 0 or > 60000)
            throw new ArgumentOutOfRangeException(nameof(tuning), "BargeIn.AcousticPathChangeGuardMs must be within [0, 60000].");
        if (effectiveTuning.RenderAlignment is null)
            throw new ArgumentException("BargeIn.RenderAlignment must not be null.", nameof(tuning));
        if (effectiveTuning.RenderAlignment.MaxTrackedDelayMs is < 0 or > 5000)
            throw new ArgumentOutOfRangeException(nameof(tuning), "BargeIn.RenderAlignment.MaxTrackedDelayMs must be within [0, 5000].");
        int effectiveMaxCandidateMs = identityRequired && effectiveTuning.PlaybackMaxCandidateMs > 0
            ? Math.Max(effectiveTuning.PlaybackMaxCandidateMs, minIdentityCandidateMs)
            : effectiveTuning.PlaybackMaxCandidateMs;
        // 启用声纹时确认窗口由 effectiveMaxCandidateMs 决定，识别前滚上限需同步覆盖候选窗 + 前滚，避免截断打断句开头。
        int effectiveRecognitionAudioLimitMs = identityRequired && effectiveTuning.PlaybackRecognitionAudioLimitMs > 0
            ? Math.Max(effectiveTuning.PlaybackRecognitionAudioLimitMs, checked(effectiveMaxCandidateMs + effectiveTuning.ActiveNearEndPreRollMs))
            : effectiveTuning.PlaybackRecognitionAudioLimitMs;
        int timelineAlignedAudioLimitMs = ComputeTimelineAlignedAudioLimitMs(
            effectiveTuning,
            identityRequired,
            effectiveMaxCandidateMs,
            effectiveRecognitionAudioLimitMs);
        int reservoirMs = Math.Max(timelineAlignedAudioLimitMs, effectiveTuning.ActiveNearEndWindowMs);
        long maxCandidateAgeSamples = effectiveMaxCandidateMs > 0 ? format.SamplesFromMilliseconds(effectiveMaxCandidateMs) : long.MaxValue;
        long recognitionAudioLimitSamples = effectiveRecognitionAudioLimitMs > 0 ? format.SamplesFromMilliseconds(effectiveRecognitionAudioLimitMs) : 0;
        return new BargeInRuntimeOptions(
            options,
            effectiveTuning,
            minDurationMs,
            effectiveMaxCandidateMs,
            effectiveRecognitionAudioLimitMs,
            reservoirMs,
            format.SamplesFromMillisecondsToInt32(reservoirMs),
            format.SamplesFromMillisecondsToInt32(effectiveTuning.ActiveNearEndPreRollMs),
            format.SamplesFromMillisecondsToInt32(timelineAlignedAudioLimitMs),
            format.SamplesFromMillisecondsToInt32(effectiveMaxCandidateMs),
            maxCandidateAgeSamples,
            recognitionAudioLimitSamples,
            format.SamplesFromMillisecondsToInt32(effectiveTuning.ActiveNearEndAudioDrainTimeoutMs));
    }

    private static int ComputeTimelineAlignedAudioLimitMs(
        BargeInTuning tuning,
        bool identityRequired,
        int effectiveMaxCandidateMs,
        int effectiveRecognitionAudioLimitMs)
    {
        int speakerCandidateAudioLimitMs = identityRequired ? checked(tuning.ActiveNearEndPreRollMs + effectiveMaxCandidateMs) : tuning.ActiveNearEndPreRollMs;
        int candidateWindowMs = Math.Max(
            checked(effectiveMaxCandidateMs + tuning.ActiveNearEndPreRollMs),
            checked(tuning.ActiveNearEndWindowMs + tuning.ActiveNearEndPreRollMs));
        int candidateMs = Math.Max(speakerCandidateAudioLimitMs, Math.Max(candidateWindowMs, effectiveRecognitionAudioLimitMs));
        return checked(candidateMs + tuning.ActiveNearEndAudioDrainTimeoutMs);
    }
}