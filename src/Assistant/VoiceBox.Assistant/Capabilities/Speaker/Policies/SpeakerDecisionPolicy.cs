using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Capabilities.Speaker.Policies;

/// <summary>
/// 冻结后的声纹验证策略配置与门面：
/// 负责几何/阈值校验与缓冲保留声明，并将在线决策委派给 <see cref="SpeakerDecisionEngine"/>、离线注册确认委派给 <see cref="SpeakerOfflineEvaluator"/>。
/// </summary>
internal sealed class SpeakerDecisionPolicy
{
    internal const float DefaultHighConfidenceMargin = SpeakerTuning.DefaultHighConfidenceMargin;
    internal const int AudioRetentionMs = 6000;
    internal const float MinFrameRmsValue = 0.005f;
    internal const float EarlyExitShortDurationMarginZ = 0.70f;
    internal const float HighConfidenceCompetitorMarginOffset = 0.45f;
    internal const float MinHighConfidenceCompetitorMargin = 1.10f;
    internal const float RecentPriorMinLeadMarginZ = 0.35f;
    internal const float EarlyExitMinQualityQ = 0.45f;
    internal const float EarlyExitMinRawCosine = 0.35f;
    internal const int HalfSplitMinSpeechMs = 800;
    internal const float HalfSplitFloorMarginZ = 1.20f;
    internal const bool AllowStrongUpstreamOneVote = true;
    internal const float TtsOrthogonalFloor = 0.55f;
    internal const float TtsEchoDominanceMinScore = 0.45f;
    internal const float TtsEchoDominanceMargin = 0.05f;
    internal const float TtsCompetitorPenaltyWeight = 1.50f;
    internal const float QmfDurationReferenceSeconds = 1.0f;
    internal const float QmfDurationFloor = 0.40f;
    internal const int MaxEvaluationWindowMs = 4000;
    internal const int MinPooledSpeechMs = 240;
    internal const float NearEndMaskMinProbability = 0.30f;
    internal const float RenderActiveRms = 0.01f;
    internal const float LinearAecMinCoverageRatio = 0.70f;
    internal const int MaxCompetitorPrototypes = 6;

    private SpeakerDecisionPolicy(
        int sampleRate,
        int chunkSamples,
        int playbackChunkSamples,
        int stepSamples,
        int frameLengthSamples,
        int frameShiftSamples,
        int effectiveHalfSplitMinSpeechMs,
        int retentionMs,
        long retentionSamples,
        float minFrameRms,
        SpeakerPurposeSet effectivePurposes,
        PurposePolicy wakeupConfirmation,
        PurposePolicy bargeInConfirmation,
        PurposePolicy singleTalkConfirmation,
        ScoringPolicy scoring)
    {
        SampleRate = sampleRate;
        ChunkSamples = chunkSamples;
        PlaybackChunkSamples = playbackChunkSamples;
        StepSamples = stepSamples;
        FrameLengthSamples = frameLengthSamples;
        FrameShiftSamples = frameShiftSamples;
        EffectiveHalfSplitMinSpeechMs = effectiveHalfSplitMinSpeechMs;
        RetentionRequirement = new AudioRetentionRequirement(retentionMs, retentionSamples);
        RetentionSamples = retentionSamples;
        MinFrameRms = minFrameRms;
        EffectivePurposes = effectivePurposes;
        WakeupConfirmation = wakeupConfirmation;
        BargeInConfirmation = bargeInConfirmation;
        SingleTalkConfirmation = singleTalkConfirmation;
        Scoring = scoring;
    }

    public int SampleRate { get; }
    public int ChunkSamples { get; }
    public int PlaybackChunkSamples { get; }
    public int StepSamples { get; }
    public int FrameLengthSamples { get; }
    public int FrameShiftSamples { get; }
    public int StepSupportSamples => FrameShiftSamples + FrameLengthSamples;
    public int EffectiveHalfSplitMinSpeechMs { get; }
    public AudioRetentionRequirement RetentionRequirement { get; }
    public long RetentionSamples { get; }
    public float MinFrameRms { get; }
    public SpeakerPurposeSet EffectivePurposes { get; }
    public PurposePolicy Confirmation => SingleTalkConfirmation;
    public PurposePolicy WakeupConfirmation { get; }
    public PurposePolicy BargeInConfirmation { get; }
    public PurposePolicy SingleTalkConfirmation { get; }
    public ScoringPolicy Scoring { get; }

    public PurposePolicy GetConfirmation(SpeakerVerificationPurpose purpose)
        => purpose switch
        {
            SpeakerVerificationPurpose.Wakeup => WakeupConfirmation,
            SpeakerVerificationPurpose.BargeInCommand => BargeInConfirmation,
            SpeakerVerificationPurpose.SingleTalk => SingleTalkConfirmation,
            _ => throw new ArgumentOutOfRangeException(nameof(purpose), purpose, null),
        };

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

    public static (float Wakeup, float BargeIn, float SingleTalk) ResolveThresholds(VoiceAssistantSpeakerThresholds thresholds)
        => SpeakerThresholdRules.Resolve(thresholds);

    public static void ValidatePublicThresholds(VoiceAssistantSpeakerThresholds thresholds, string parameterName)
        => SpeakerThresholdRules.ValidatePublic(thresholds, parameterName);

    public static void ValidateThresholds(VoiceAssistantSpeakerThresholds thresholds, float? explicitHighConfidenceThreshold, string parameterName)
        => SpeakerThresholdRules.ValidateWithHighConfidence(thresholds, explicitHighConfidenceThreshold, parameterName);

    public static SpeakerDecisionPolicy Create(
        IStreamingSpeakerService encoder,
        VoiceAssistantSpeakerOptions options,
        int audioSampleRate,
        int audioChannels,
        SpeakerPurposeSet effective,
        int wakeupPreRollMs = 0,
        SpeakerTuning? tuning = null)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(options);
        SpeakerTuning effectiveTuning = tuning ?? SpeakerTuning.Default;
        if (encoder.SampleRate <= 0 || audioSampleRate != encoder.SampleRate || audioChannels != 1)
        {
            throw new InvalidOperationException(
                $"Speaker identity input must be mono and match the encoder: audio={audioSampleRate}Hz/{audioChannels}ch, encoder={encoder.SampleRate}Hz/1ch.");
        }

        int stepSamples = encoder.StepSamples;
        int chunkSamples = encoder.StreamingChunkSamples;
        int playbackChunkSamples = encoder.PlaybackChunkSamples;
        int frameLen = encoder.FrameLengthSamples;
        int frameShift = encoder.FrameShiftSamples;
        if (stepSamples <= 0 || chunkSamples < stepSamples || playbackChunkSamples < stepSamples || frameLen <= 0 || frameShift <= 0)
        {
            throw new InvalidOperationException(
                $"Streaming encoder invalid geometry: step={stepSamples}, chunk={chunkSamples}/{playbackChunkSamples}, frame={frameLen}/{frameShift}.");
        }

        int minSpeechMs = checked((int)Math.Round(options.MinSpeechDuration.TotalMilliseconds));
        int recentPriorMs = checked((int)Math.Round(options.RecentSpeakerPriorWindow.TotalMilliseconds));
        if (minSpeechMs is < 240 or > 60000)
            throw new InvalidOperationException("Speaker.MinSpeechDuration must be within [240ms, 60s].");
        if (effectiveTuning.EarlyExitMinSpeechMs is < 240 or > 60000)
            throw new InvalidOperationException("Speaker.EarlyExitMinSpeechMs must be within [240, 60000].");
        if (effectiveTuning.InferenceTimeoutMs <= 0)
            throw new InvalidOperationException("Speaker.InferenceTimeoutMs must be > 0.");

        int effectiveEarlyExitMs = Math.Min(effectiveTuning.EarlyExitMinSpeechMs, minSpeechMs);
        int effectiveHalfSplitMs = Math.Max(HalfSplitMinSpeechMs, minSpeechMs);
        int baseRetentionMs = Math.Max(AudioRetentionMs, minSpeechMs);
        int effectiveRetentionMs = checked(baseRetentionMs + (effective.Wakeup ? Math.Max(0, wakeupPreRollMs) : 0) + 500);
        long retentionSamples = MillisecondsToSamples(encoder.SampleRate, effectiveRetentionMs);

        if (!float.IsFinite(effectiveTuning.IndeterminateScoreMargin) || effectiveTuning.IndeterminateScoreMargin is < 0f or > 10f)
            throw new InvalidOperationException("Speaker.IndeterminateScoreMargin must be finite and within [0, 10].");

        (float wakeupThreshold, float bargeInThreshold, float singleTalkThreshold) = ResolveThresholds(options.Thresholds);
        ValidatePurposeThreshold(wakeupThreshold, "Wakeup");
        ValidatePurposeThreshold(bargeInThreshold, "BargeIn");
        ValidatePurposeThreshold(singleTalkThreshold, "SingleTalk");

        float? explicitHigh = effectiveTuning.HighConfidenceThreshold;
        if (explicitHigh is { } high)
        {
            float maxThreshold = Math.Max(wakeupThreshold, Math.Max(bargeInThreshold, singleTalkThreshold));
            if (!float.IsFinite(high) || high is < -5f or > 20f || high <= maxThreshold)
                throw new InvalidOperationException($"Speaker high-confidence AS-Norm Z-score threshold {high} must be within ({maxThreshold}, 20].");
        }

        int minSpeechSamples = MillisecondsToSamples(encoder.SampleRate, minSpeechMs);
        int earlyExitMinSamples = MillisecondsToSamples(encoder.SampleRate, effectiveEarlyExitMs);
        int halfSplitMinSamples = MillisecondsToSamples(encoder.SampleRate, effectiveHalfSplitMs);
        int earlyRejectMinSamples = MillisecondsToSamples(encoder.SampleRate, 1200);
        TimeSpan inferenceTimeout = TimeSpan.FromMilliseconds(effectiveTuning.InferenceTimeoutMs);
        int recentSpeakerPriorSamples = MillisecondsToSamples(encoder.SampleRate, recentPriorMs);
        if (!float.IsFinite(options.CompetitorMargin) || options.CompetitorMargin is < 0f or > 10f)
            throw new InvalidOperationException("Speaker.CompetitorMargin must be finite and within [0, 10].");
        float competitorMargin = options.CompetitorMargin;
        float highConfCompetitorMargin = competitorMargin > 0f
            ? Math.Max(competitorMargin + HighConfidenceCompetitorMarginOffset, MinHighConfidenceCompetitorMargin)
            : 0f;

        PurposePolicy CreatePurpose(float th, string name)
        {
            float hc = explicitHigh ?? (th + DefaultHighConfidenceMargin);
            if (!float.IsFinite(hc) || hc is < -5f or > 20f || hc <= th)
                throw new InvalidOperationException($"Speaker {name} high-confidence AS-Norm Z-score threshold {hc} must be within ({th}, 20].");
            return new PurposePolicy(
                th,
                hc,
                effectiveTuning.IndeterminateScoreMargin,
                competitorMargin,
                highConfCompetitorMargin,
                minSpeechSamples,
                earlyExitMinSamples,
                EarlyExitShortDurationMarginZ,
                EarlyExitMinQualityQ,
                EarlyExitMinRawCosine,
                halfSplitMinSamples,
                earlyRejectMinSamples,
                HalfSplitFloorMarginZ,
                inferenceTimeout,
                recentSpeakerPriorSamples,
                AllowStrongUpstreamOneVote);
        }

        PurposePolicy wakeupConfirmation = CreatePurpose(wakeupThreshold, "Wakeup");
        PurposePolicy bargeInConfirmation = CreatePurpose(bargeInThreshold, "BargeIn");
        PurposePolicy singleTalkConfirmation = CreatePurpose(singleTalkThreshold, "SingleTalk");

        int effectiveMinPooledMs = Math.Min(MinPooledSpeechMs, effectiveEarlyExitMs);
        long maxEvalWindowSamples = MillisecondsToSamples(encoder.SampleRate, Math.Max(MaxEvaluationWindowMs, minSpeechMs));
        int maxEvalSamples = checked((int)Math.Min(retentionSamples, maxEvalWindowSamples));
        int minPooledSamples = MillisecondsToSamples(encoder.SampleRate, effectiveMinPooledMs);

        var scoring = new ScoringPolicy(
            TtsOrthogonalFloor,
            TtsEchoDominanceMinScore,
            TtsEchoDominanceMargin,
            TtsCompetitorPenaltyWeight,
            QmfDurationReferenceSeconds,
            QmfDurationFloor,
            maxEvalSamples,
            minPooledSamples,
            NearEndMaskMinProbability,
            RenderActiveRms,
            LinearAecMinCoverageRatio,
            MaxCompetitorPrototypes,
            effectiveTuning.ShortUtterancePriorThresholdRelaxation,
            options.AsNormCohortPath,
            effectiveTuning.AsNormTopK,
            effectiveTuning.AsNormMinStd);

        return new SpeakerDecisionPolicy(
            encoder.SampleRate,
            chunkSamples,
            playbackChunkSamples,
            stepSamples,
            frameLen,
            frameShift,
            effectiveHalfSplitMs,
            effectiveRetentionMs,
            retentionSamples,
            MinFrameRmsValue,
            effective,
            wakeupConfirmation,
            bargeInConfirmation,
            singleTalkConfirmation,
            scoring);
    }

    public static void ValidateCohort(ISpeakerService speaker, VoiceAssistantSpeakerOptions options)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(options);
        _ = SpeakerAsNormCohort.LoadRequired(speaker, options.AsNormCohortPath);
    }

    public static void ValidateBanksForCohort(
        ISpeakerService speaker,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks,
        VoiceAssistantSpeakerOptions options,
        SpeakerTuning? tuning = null)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(banks);
        ArgumentNullException.ThrowIfNull(options);
        SpeakerTuning effectiveTuning = tuning ?? SpeakerTuning.Default;
        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.LoadRequired(speaker, options.AsNormCohortPath);
        _ = cohort.ComputeRequiredBankStats(banks, effectiveTuning.AsNormTopK, effectiveTuning.AsNormMinStd);
    }

    private static void ValidatePurposeThreshold(float threshold, string name)
    {
        if (!float.IsFinite(threshold) || threshold is < -5f or > 20f)
            throw new InvalidOperationException($"Speaker {name} AS-Norm Z-score threshold {threshold} must be within [-5, 20].");
    }

    private static int MillisecondsToSamples(int sampleRate, int milliseconds) => checked((int)((long)sampleRate * milliseconds / 1000));

    internal sealed record PurposePolicy(
        float Threshold,
        float HighConfidenceThreshold,
        float IndeterminateScoreMargin,
        float CompetitorMargin,
        float HighConfidenceCompetitorMargin,
        int MinimumSpeechSamples,
        int EarlyExitMinSpeechSamples,
        float EarlyExitShortDurationMarginZ,
        float EarlyExitMinQualityQ,
        float EarlyExitMinRawCosine,
        int HalfSplitMinSpeechSamples,
        int EarlyRejectMinSpeechSamples,
        float HalfSplitFloorMarginZ,
        TimeSpan InferenceTimeout,
        int RecentSpeakerPriorSamples,
        bool AllowStrongUpstreamOneVote);

    internal sealed record ScoringPolicy(
        float TtsOrthogonalFloor,
        float TtsEchoDominanceMinScore,
        float TtsEchoDominanceMargin,
        float TtsCompetitorPenaltyWeight,
        float QmfDurationReferenceSeconds,
        float QmfDurationFloor,
        int MaxEvaluationWindowSamples,
        int MinPooledSpeechSamples,
        float NearEndMaskMinProbability,
        float RenderActiveRms,
        float LinearAecMinCoverageRatio,
        int MaxCompetitorPrototypes,
        float ShortUtterancePriorThresholdRelaxation = SpeakerTuning.DefaultShortUtterancePriorThresholdRelaxation,
        string? AsNormCohortPath = null,
        int AsNormTopK = 0,
        float AsNormMinStd = SpeakerTuning.DefaultAsNormMinStd)
    {
        public static ScoringPolicy CreateDefault(int maxEvaluationWindowSamples = 64000, int minPooledSpeechSamples = 3840)
            => new(
                SpeakerDecisionPolicy.TtsOrthogonalFloor,
                SpeakerDecisionPolicy.TtsEchoDominanceMinScore,
                SpeakerDecisionPolicy.TtsEchoDominanceMargin,
                SpeakerDecisionPolicy.TtsCompetitorPenaltyWeight,
                SpeakerDecisionPolicy.QmfDurationReferenceSeconds,
                SpeakerDecisionPolicy.QmfDurationFloor,
                maxEvaluationWindowSamples,
                minPooledSpeechSamples,
                SpeakerDecisionPolicy.NearEndMaskMinProbability,
                SpeakerDecisionPolicy.RenderActiveRms,
                SpeakerDecisionPolicy.LinearAecMinCoverageRatio,
                SpeakerDecisionPolicy.MaxCompetitorPrototypes);
    }

    internal readonly record struct DecisionInput(
        SpeakerVerificationPurpose Purpose,
        bool InputComplete,
        bool RingCaughtUp,
        bool HasFocusInterval,
        bool StrongUpstreamEvidence,
        bool HasRecentSpeakerPrior,
        int EffectiveSpeechSamples,
        int TotalActiveSpeechSamples,
        int EchoMaskedSteps,
        float MeanQualityQ,
        bool HasEvidenceRange,
        long EvidenceStartSample,
        long EvidenceEndSampleExclusive,
        bool HasFullScore,
        SpeakerWindowScore FullScore,
        bool HasHalfSplit,
        SpeakerWindowScore Half1Score,
        SpeakerWindowScore Half2Score,
        float EffectiveMatchThreshold,
        string? Top1UserId = null,
        string? RunnerUpUserId = null,
        bool HasRunnerUp = false,
        float RunnerUpScore = float.NaN,
        float MarginZ = float.PositiveInfinity,
        string? Half1UserId = null,
        string? Half2UserId = null,
        float Half2MarginZ = float.PositiveInfinity);

    internal readonly record struct ConfirmationEvaluation(
        bool Passed,
        float Score,
        float Threshold,
        int ObservedWindows,
        int MatchedWindows,
        int RequiredMatches,
        string Reason);
}