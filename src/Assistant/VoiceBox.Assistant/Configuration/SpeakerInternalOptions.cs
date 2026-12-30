using VoiceBox.Assistant.Api.Configuration;

namespace VoiceBox.Assistant.Configuration;

/// <summary>本人说话人验证内部打分、确认与缓冲调优参数，不对外暴露。</summary>
internal sealed class SpeakerInternalOptions
{
    public const float DefaultHighConfidenceMargin = 0.80f;
    public const int DefaultAudioRetentionMs = 6000;
    public const float DefaultMinFrameRms = 0.005f;
    public const int DefaultWakeupPostTriggerEvidenceMs = 300;
    public const int DefaultWakeupStrongScoreMargin = 15;
    public const int DefaultEarlyExitMinSpeechMs = 280;
    public const float DefaultEarlyExitShortDurationMarginZ = 0.70f;
    public const float DefaultEarlyExitMinQualityQ = 0.45f;
    public const float DefaultEarlyExitMinRawCosine = 0.35f;
    public const int DefaultHalfSplitMinSpeechMs = 800;
    public const float DefaultHalfSplitFloorMarginZ = 1.20f;
    public const float DefaultIndeterminateScoreMargin = 0.45f;
    public const int DefaultInferenceTimeoutMs = 150;
    public const float DefaultTtsOrthogonalFloor = 0.55f;
    public const float DefaultTtsEchoDominanceMinScore = 0.45f;
    public const float DefaultTtsEchoDominanceMargin = 0.05f;
    public const float DefaultTtsCompetitorPenaltyWeight = 1.50f;
    public const float DefaultQmfDurationReferenceSeconds = 1.0f;
    public const float DefaultQmfDurationFloor = 0.40f;
    public const int DefaultMaxEvaluationWindowMs = 4000;
    public const int DefaultMinPooledSpeechMs = 240;
    public const float DefaultNearEndMaskMinProbability = 0.30f;
    public const float DefaultRenderActiveRms = 0.01f;
    public const float DefaultLinearAecMinCoverageRatio = 0.70f;
    public const int DefaultMaxCompetitorPrototypes = 6;
    public const float DefaultAsNormMinStd = 1e-3f;
    public const float DefaultShortUtterancePriorThresholdRelaxation = 0.15f;

    public int AudioRetentionMs { get; set; } = DefaultAudioRetentionMs;
    public float MinFrameRms { get; set; } = DefaultMinFrameRms;
    public int WakeupPostTriggerEvidenceMs { get; set; } = DefaultWakeupPostTriggerEvidenceMs;
    public int WakeupStrongScoreMargin { get; set; } = DefaultWakeupStrongScoreMargin;
    public float? HighConfidenceThreshold { get; set; }
    public int InferenceTimeoutMs { get; set; } = DefaultInferenceTimeoutMs;
    public int EarlyExitMinSpeechMs { get; set; } = DefaultEarlyExitMinSpeechMs;
    public float EarlyExitShortDurationMarginZ { get; set; } = DefaultEarlyExitShortDurationMarginZ;
    public float EarlyExitMinQualityQ { get; set; } = DefaultEarlyExitMinQualityQ;
    public float EarlyExitMinRawCosine { get; set; } = DefaultEarlyExitMinRawCosine;
    public int HalfSplitMinSpeechMs { get; set; } = DefaultHalfSplitMinSpeechMs;
    public float HalfSplitFloorMarginZ { get; set; } = DefaultHalfSplitFloorMarginZ;
    public float IndeterminateScoreMargin { get; set; } = DefaultIndeterminateScoreMargin;
    public bool AllowStrongUpstreamOneVote { get; set; } = true;
    public int AsNormTopK { get; set; }
    public float AsNormMinStd { get; set; } = DefaultAsNormMinStd;
    public int MaxCompetitorPrototypes { get; set; } = DefaultMaxCompetitorPrototypes;
    public float ShortUtterancePriorThresholdRelaxation { get; set; } = DefaultShortUtterancePriorThresholdRelaxation;
    public float TtsOrthogonalFloor { get; set; } = DefaultTtsOrthogonalFloor;
    public float TtsEchoDominanceMinScore { get; set; } = DefaultTtsEchoDominanceMinScore;
    public float TtsEchoDominanceMargin { get; set; } = DefaultTtsEchoDominanceMargin;
    public float TtsCompetitorPenaltyWeight { get; set; } = DefaultTtsCompetitorPenaltyWeight;
    public float QmfDurationReferenceSeconds { get; set; } = DefaultQmfDurationReferenceSeconds;
    public float QmfDurationFloor { get; set; } = DefaultQmfDurationFloor;
    public int MaxEvaluationWindowMs { get; set; } = DefaultMaxEvaluationWindowMs;
    public int MinPooledSpeechMs { get; set; } = DefaultMinPooledSpeechMs;
    public float NearEndMaskMinProbability { get; set; } = DefaultNearEndMaskMinProbability;
    public float RenderActiveRms { get; set; } = DefaultRenderActiveRms;
    public float LinearAecMinCoverageRatio { get; set; } = DefaultLinearAecMinCoverageRatio;

    public SpeakerInternalOptions Clone() => new()
    {
        AudioRetentionMs = AudioRetentionMs,
        MinFrameRms = MinFrameRms,
        WakeupPostTriggerEvidenceMs = WakeupPostTriggerEvidenceMs,
        WakeupStrongScoreMargin = WakeupStrongScoreMargin,
        HighConfidenceThreshold = HighConfidenceThreshold,
        InferenceTimeoutMs = InferenceTimeoutMs,
        EarlyExitMinSpeechMs = EarlyExitMinSpeechMs,
        EarlyExitShortDurationMarginZ = EarlyExitShortDurationMarginZ,
        EarlyExitMinQualityQ = EarlyExitMinQualityQ,
        EarlyExitMinRawCosine = EarlyExitMinRawCosine,
        HalfSplitMinSpeechMs = HalfSplitMinSpeechMs,
        HalfSplitFloorMarginZ = HalfSplitFloorMarginZ,
        IndeterminateScoreMargin = IndeterminateScoreMargin,
        AllowStrongUpstreamOneVote = AllowStrongUpstreamOneVote,
        AsNormTopK = AsNormTopK,
        AsNormMinStd = AsNormMinStd,
        MaxCompetitorPrototypes = MaxCompetitorPrototypes,
        ShortUtterancePriorThresholdRelaxation = ShortUtterancePriorThresholdRelaxation,
        TtsOrthogonalFloor = TtsOrthogonalFloor,
        TtsEchoDominanceMinScore = TtsEchoDominanceMinScore,
        TtsEchoDominanceMargin = TtsEchoDominanceMargin,
        TtsCompetitorPenaltyWeight = TtsCompetitorPenaltyWeight,
        QmfDurationReferenceSeconds = QmfDurationReferenceSeconds,
        QmfDurationFloor = QmfDurationFloor,
        MaxEvaluationWindowMs = MaxEvaluationWindowMs,
        MinPooledSpeechMs = MinPooledSpeechMs,
        NearEndMaskMinProbability = NearEndMaskMinProbability,
        RenderActiveRms = RenderActiveRms,
        LinearAecMinCoverageRatio = LinearAecMinCoverageRatio,
    };

    public static (float Wakeup, float BargeIn, float SingleTalk) ResolveThresholds(VoiceAssistantSpeakerThresholds thresholds)
        => (
            thresholds.WakeupThreshold ?? VoiceAssistantSpeakerOptions.DefaultThreshold,
            thresholds.BargeInThreshold ?? VoiceAssistantSpeakerOptions.DefaultThreshold,
            thresholds.SingleTalkThreshold ?? VoiceAssistantSpeakerOptions.DefaultThreshold);

    public static VoiceAssistantSpeakerOptions ClonePublic(VoiceAssistantSpeakerOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new VoiceAssistantSpeakerOptions
        {
            ProfilePath = source.ProfilePath,
            Threshold = source.Threshold,
            MinimumSpeechMs = source.MinimumSpeechMs,
            RecentOwnerPriorMs = source.RecentOwnerPriorMs,
            AsNormCohortPath = source.AsNormCohortPath,
        };
    }
}
