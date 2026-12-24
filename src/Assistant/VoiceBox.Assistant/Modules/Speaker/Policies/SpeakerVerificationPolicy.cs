using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Immutable runtime speaker verification policy: provider geometry, effective enabled purposes,
/// and the single shared confirmation &amp; scoring policies. Option-range validation is performed
/// once in <see cref="Composition.Configuration.VoiceAssistantOptionsValidator"/>.
/// </summary>
internal sealed class SpeakerVerificationPolicy
{
    private SpeakerVerificationPolicy(
        int sampleRate,
        int windowSamples,
        int hopSamples,
        long retentionSamples,
        int inferenceQueueCapacity,
        int prefetchMaxWindows,
        float minFrameRms,
        SpeakerPurposeSet effectivePurposes,
        SpeakerPurposePolicy confirmation,
        SpeakerScoringPolicy scoring)
    {
        SampleRate = sampleRate;
        WindowSamples = windowSamples;
        HopSamples = hopSamples;
        RetentionSamples = retentionSamples;
        InferenceQueueCapacity = inferenceQueueCapacity;
        PrefetchMaxWindows = prefetchMaxWindows;
        MinFrameRms = minFrameRms;
        EffectivePurposes = effectivePurposes;
        Confirmation = confirmation;
        Scoring = scoring;
    }

    public int SampleRate { get; }
    public int WindowSamples { get; }
    public int HopSamples { get; }
    public long RetentionSamples { get; }
    public int InferenceQueueCapacity { get; }
    public int PrefetchMaxWindows { get; }
    public float MinFrameRms { get; }
    public SpeakerPurposeSet EffectivePurposes { get; }
    public SpeakerPurposePolicy Confirmation { get; }
    public SpeakerScoringPolicy Scoring { get; }

    public bool IsEnabled(SpeakerVerificationPurpose purpose)
        => purpose switch
        {
            SpeakerVerificationPurpose.Wakeup => EffectivePurposes.Wakeup,
            SpeakerVerificationPurpose.BargeInCommand => EffectivePurposes.BargeInCommand,
            SpeakerVerificationPurpose.SingleTalk => EffectivePurposes.SingleTalk,
            _ => throw new ArgumentOutOfRangeException(nameof(purpose), purpose, null),
        };

    public static SpeakerPurposeBank GetBank(SpeakerVerificationPurpose purpose)
        => purpose == SpeakerVerificationPurpose.BargeInCommand ? SpeakerPurposeBank.DoubleTalkNearEnd : SpeakerPurposeBank.CleanNearEnd;

    /// <summary>Banks every enabled purpose needs from the profile variant.</summary>
    public IReadOnlyCollection<SpeakerPurposeBank> RequiredBanks
    {
        get
        {
            var banks = new List<SpeakerPurposeBank>(2);
            if (EffectivePurposes.Wakeup || EffectivePurposes.SingleTalk)
                banks.Add(SpeakerPurposeBank.CleanNearEnd);
            if (EffectivePurposes.BargeInCommand)
                banks.Add(SpeakerPurposeBank.DoubleTalkNearEnd);
            return banks;
        }
    }

    public static SpeakerVerificationPolicy Create(
        ISpeakerService speaker,
        VoiceAssistantSpeakerOptions options,
        int audioSampleRate,
        int audioChannels,
        SpeakerPurposeSet effective)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(options);
        if (speaker.SampleRate <= 0 || audioSampleRate != speaker.SampleRate || audioChannels != 1)
        {
            throw new InvalidOperationException(
                $"Speaker identity input must be mono and match the speaker service: audio={audioSampleRate}Hz/{audioChannels}ch, speaker={speaker.SampleRate}Hz/1ch.");
        }
        if (options.InferenceQueueCapacity <= 0)
            throw new InvalidOperationException("Speaker.InferenceQueueCapacity must be positive.");
        if (options.PrefetchMaxWindows <= 0)
            throw new InvalidOperationException("Speaker.PrefetchMaxWindows must be positive.");
        if (!float.IsFinite(options.MinFrameRms) || options.MinFrameRms < 0f)
            throw new InvalidOperationException("Speaker.MinFrameRms must be finite and non-negative.");

        int windowSamples = speaker.StreamingWindowSamples;
        int hopSamples = speaker.StreamingHopSamples;
        if (windowSamples <= 0 || hopSamples <= 0 || hopSamples > windowSamples)
            throw new InvalidOperationException($"Speaker service returned invalid streaming window geometry: window={windowSamples}, hop={hopSamples} samples.");

        int windowMs = checked((int)((long)windowSamples * 1000 / speaker.SampleRate));
        if ((effective.Wakeup || effective.BargeInCommand) && windowMs > options.MaxRealtimeWindowMs)
        {
            throw new InvalidOperationException(
                $"Speaker service window {windowMs}ms exceeds Speaker.MaxRealtimeWindowMs={options.MaxRealtimeWindowMs}; it cannot serve realtime Wakeup/BargeInCommand verification.");
        }

        long retentionSamples = MillisecondsToSamples(speaker, options.AudioRetentionMs);
        if (retentionSamples < windowSamples * 2L)
            throw new InvalidOperationException("Speaker.AudioRetentionMs must cover at least two provider windows.");

        SpeakerConfirmationOptions confirmOptions = options.Confirmation ?? throw new InvalidOperationException("Speaker.Confirmation must not be null.");
        if (confirmOptions.WindowCount is < 1 or > 64)
            throw new InvalidOperationException("Speaker.Confirmation.WindowCount must be within [1, 64].");
        if (confirmOptions.RequiredMatches < 1 || confirmOptions.RequiredMatches > confirmOptions.WindowCount)
            throw new InvalidOperationException("Speaker.Confirmation.RequiredMatches must be within [1, WindowCount].");
        if (!float.IsFinite(confirmOptions.IndeterminateScoreMargin) || confirmOptions.IndeterminateScoreMargin < 0f)
            throw new InvalidOperationException("Speaker.Confirmation.IndeterminateScoreMargin must be finite and non-negative.");

        float threshold = confirmOptions.Threshold ?? options.Threshold ?? speaker.Threshold;
        if (!float.IsFinite(threshold) || threshold is < -1f or > 1f)
            throw new InvalidOperationException($"Speaker threshold {threshold} must be within [-1, 1].");
        float highConfidence = confirmOptions.HighConfidenceThreshold ?? Math.Min(1f, threshold + 0.15f);
        if (!float.IsFinite(highConfidence) || highConfidence is < -1f or > 1f)
            throw new InvalidOperationException($"Speaker high-confidence threshold {highConfidence} must be within [-1, 1].");
        if (confirmOptions.HighConfidenceThreshold.HasValue && highConfidence <= threshold)
            throw new InvalidOperationException("Speaker high-confidence threshold must be greater than the effective normal threshold.");

        long coverage = windowSamples + (long)(confirmOptions.WindowCount - 1) * hopSamples;
        if (effective.Any && coverage > retentionSamples)
            throw new InvalidOperationException($"Speaker.AudioRetentionMs must cover the decision window ({coverage} samples).");

        var confirmation = new SpeakerPurposePolicy(
            threshold,
            highConfidence,
            confirmOptions.IndeterminateScoreMargin,
            confirmOptions.WindowCount,
            confirmOptions.RequiredMatches,
            MillisecondsToSamples(speaker, confirmOptions.MinimumSpeechMs),
            TimeSpan.FromMilliseconds(confirmOptions.InferenceTimeoutMs),
            MillisecondsToSamples(speaker, confirmOptions.RecentOwnerPriorMs),
            confirmOptions.AllowStrongUpstreamOneVote);

        SpeakerScoringOptions scoringOptions = options.Scoring ?? new SpeakerScoringOptions();
        var scoring = new SpeakerScoringPolicy(
            scoringOptions.TtsOrthogonalFloor,
            scoringOptions.TtsEchoDominanceMinScore,
            scoringOptions.TtsEchoDominanceMargin,
            scoringOptions.TtsCompetitorPenaltyWeight,
            scoringOptions.QmfDurationReferenceSeconds,
            scoringOptions.QmfDurationFloor,
            checked((int)Math.Min(retentionSamples, MillisecondsToSamples(speaker, scoringOptions.MaxEvaluationWindowMs))),
            MillisecondsToSamples(speaker, scoringOptions.MinCompactedSpeechMs),
            scoringOptions.NearEndMaskMinProbability,
            scoringOptions.RenderActiveRms,
            scoringOptions.MaxCompetitorPrototypes,
            scoringOptions.CmnShrinkageReferenceSeconds,
            scoringOptions.ShortUtterancePriorThresholdRelaxation,
            scoringOptions.EnableSessionOwnerAdaptation,
            scoringOptions.EnableChannelMeanPrior,
            scoringOptions.ChannelMeanPriorWeightFrames,
            scoringOptions.EnableAsNormShadow,
            scoringOptions.AsNormCohortPath,
            scoringOptions.AsNormTopK,
            scoringOptions.AsNormMinStd,
            scoringOptions.AsNormShadowEarlyThreshold,
            scoringOptions.AsNormShadowLateThreshold);

        return new SpeakerVerificationPolicy(
            speaker.SampleRate,
            windowSamples,
            hopSamples,
            retentionSamples,
            options.InferenceQueueCapacity,
            options.PrefetchMaxWindows,
            options.MinFrameRms,
            effective,
            confirmation,
            scoring);
    }

    private static int MillisecondsToSamples(ISpeakerService speaker, int milliseconds)
        => checked((int)((long)speaker.SampleRate * milliseconds / 1000));
}
