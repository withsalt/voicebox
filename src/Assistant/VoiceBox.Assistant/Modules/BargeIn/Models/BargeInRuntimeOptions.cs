using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// Frozen near-end runtime configuration. The data plane never reads the mutable options object;
/// every budget is captured once at composition time together with its sample-rate dependent
/// limits, so a configuration reload cannot change the meaning of an in-flight capture.
/// </summary>
internal sealed class BargeInRuntimeOptions
{
    private BargeInRuntimeOptions(
        VoiceAssistantBargeInOptions options,
        BargeInInternalOptions tuning,
        int effectiveMaxCandidateMs,
        int reservoirSamples,
        int preRollSamples,
        int timelineAlignedAudioLimitSamples,
        int maxCandidateSamples,
        long maxCandidateAgeSamples,
        long recognitionAudioLimitSamples,
        int drainTimeoutSamples)
    {
        Enable = true;
        MinDurationMs = BargeInInternalOptions.NormalizeMinDurationMs(options.MinDurationMs);
        MinRms = options.MinRms;
        ActiveNearEndWindowMs = tuning.ActiveNearEndWindowMs;
        PlaybackMaxCandidateMs = effectiveMaxCandidateMs;
        PlaybackRecognitionAudioLimitMs = tuning.PlaybackRecognitionAudioLimitMs;
        ActiveNearEndEndSilenceMs = tuning.ActiveNearEndEndSilenceMs;
        ActiveNearEndCooldownMs = tuning.ActiveNearEndCooldownMs;
        PlaybackDuckGain = tuning.PlaybackDuckGain;
        EnableSpeakerSpeculativeDucking = options.EnableSpeculativeDucking;
        SpeakerSpeculativeDuckGain = tuning.SpeakerSpeculativeDuckGain;
        PlaybackDuckReleaseMs = tuning.PlaybackDuckReleaseMs;
        SpeakerFastConfirmThreshold = tuning.SpeakerFastConfirmThreshold;
        ReservoirSamples = reservoirSamples;
        PreRollSamples = preRollSamples;
        TimelineAlignedAudioLimitSamples = timelineAlignedAudioLimitSamples;
        MaxCandidateSamples = maxCandidateSamples;
        MaxCandidateAgeSamples = maxCandidateAgeSamples;
        RecognitionAudioLimitSamples = recognitionAudioLimitSamples;
        DrainTimeoutSamples = drainTimeoutSamples;
    }

    public bool Enable { get; }

    public int MinDurationMs { get; }

    public float MinRms { get; }

    public int ActiveNearEndWindowMs { get; }

    public int PlaybackMaxCandidateMs { get; }

    public int PlaybackRecognitionAudioLimitMs { get; }

    public int ActiveNearEndEndSilenceMs { get; }

    public int ActiveNearEndCooldownMs { get; }

    public float PlaybackDuckGain { get; }

    public bool EnableSpeakerSpeculativeDucking { get; }

    public float SpeakerSpeculativeDuckGain { get; }

    public int PlaybackDuckReleaseMs { get; }

    public float SpeakerFastConfirmThreshold { get; }

    public int ReservoirSamples { get; }

    public int PreRollSamples { get; }

    public int TimelineAlignedAudioLimitSamples { get; }

    public int MaxCandidateSamples { get; }

    public long MaxCandidateAgeSamples { get; }

    public long RecognitionAudioLimitSamples { get; }

    public int DrainTimeoutSamples { get; }

    public static BargeInRuntimeOptions From(
        VoiceAssistantBargeInOptions options,
        AssistantAudioFormat audioFormat,
        bool identityRequired,
        int minIdentityCandidateMs = 0,
        BargeInInternalOptions? internalOptions = null)
    {
        ArgumentNullException.ThrowIfNull(options);
        ArgumentNullException.ThrowIfNull(audioFormat);

        BargeInInternalOptions tuning = internalOptions ?? new BargeInInternalOptions();
        int effectiveMaxCandidateMs = identityRequired && tuning.PlaybackMaxCandidateMs > 0
            ? Math.Max(tuning.PlaybackMaxCandidateMs, minIdentityCandidateMs)
            : tuning.PlaybackMaxCandidateMs;
        int timelineAlignedAudioLimitMs = ComputeTimelineAlignedAudioLimitMs(tuning, identityRequired, effectiveMaxCandidateMs);
        int reservoirMs = Math.Max(timelineAlignedAudioLimitMs, tuning.ActiveNearEndWindowMs);
        long maxCandidateAgeSamples = effectiveMaxCandidateMs > 0
            ? AssistantAudioFormat.SamplesFromMilliseconds(effectiveMaxCandidateMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels)
            : long.MaxValue;
        long recognitionAudioLimitSamples = tuning.PlaybackRecognitionAudioLimitMs > 0
            ? AssistantAudioFormat.SamplesFromMilliseconds(tuning.PlaybackRecognitionAudioLimitMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels)
            : 0;
        return new BargeInRuntimeOptions(
            options,
            tuning,
            effectiveMaxCandidateMs,
            audioFormat.SamplesFromMillisecondsToInt32(reservoirMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels),
            audioFormat.SamplesFromMillisecondsToInt32(tuning.ActiveNearEndPreRollMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels),
            audioFormat.SamplesFromMillisecondsToInt32(timelineAlignedAudioLimitMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels),
            audioFormat.SamplesFromMillisecondsToInt32(effectiveMaxCandidateMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels),
            maxCandidateAgeSamples,
            recognitionAudioLimitSamples,
            audioFormat.SamplesFromMillisecondsToInt32(tuning.ActiveNearEndAudioDrainTimeoutMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels));
    }

    private static int ComputeTimelineAlignedAudioLimitMs(BargeInInternalOptions tuning, bool identityRequired, int effectiveMaxCandidateMs)
    {
        // 两条异步处理链共享同一 capture timeline。复用已有的跨链 drain 预算作为
        // 对齐保留上限，不引入任何由当前设备实验得到的常数。
        int speakerCandidateAudioLimitMs = identityRequired
            ? checked(tuning.ActiveNearEndPreRollMs + effectiveMaxCandidateMs)
            : tuning.ActiveNearEndPreRollMs;
        int candidateWindowMs = Math.Max(
            checked(effectiveMaxCandidateMs + tuning.ActiveNearEndPreRollMs),
            checked(tuning.ActiveNearEndWindowMs + tuning.ActiveNearEndPreRollMs));
        int candidateMs = Math.Max(speakerCandidateAudioLimitMs, Math.Max(candidateWindowMs, tuning.PlaybackRecognitionAudioLimitMs));
        return checked(candidateMs + tuning.ActiveNearEndAudioDrainTimeoutMs);
    }
}
