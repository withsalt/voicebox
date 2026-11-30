using VoiceBox.Assistant.Modules.Speaker.Enrollment;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Pure, stateless speaker scoring backend combining multi-prototype consensus, online TTS
/// competitor echo-dominance detection + regularized orthogonal subspace de-echoing, optional
/// adaptive symmetric cohort normalization (AS-Norm), and duration/quality-aware QMF LLR calibration.
/// Holds no provider handles, mutable state, or runtime infrastructure.
/// </summary>
internal static class SpeakerScoringBackend
{
    private const float DurationPivotSeconds = 0.20f;
    private const float OrthogonalTriggerMinTts = 0.25f;
    private const float OrthogonalTriggerExcessOverOwner = 0.08f;
    private const float OrthogonalMaxOwnerTtsCorrelation = 0.90f;
    private const float OrthogonalDampingStartTts = 0.78f;
    private const float OrthogonalDampingZeroTts = 0.92f;
    private const float UnrescuedExcessOffset = 0.15f;
    private const float UnrescuedMaxPenalty = 0.15f;
    private const float EchoDominatedLlrCeiling = -2.0f;

    public static SpeakerWindowScore Score(
        ReadOnlySpan<float> embedding,
        SpeakerPrototypeBank bank,
        float threshold,
        float indeterminateMargin,
        SpeakerScoringPolicy scoring,
        SpeakerCompetitorSnapshot? competitors,
        SpeakerCohort? cohort,
        in SpeakerBankCohortStats bankCohortStats,
        float speechDurationSeconds,
        float meanNearEndProbability,
        bool isDoubleTalkContext)
    {
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(scoring);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        float rawCentroid = SpeakerEmbeddingMath.CosineSimilarity(embedding, bank.Centroid);
        float rawBest = float.NegativeInfinity;
        float rawSecond = float.NegativeInfinity;
        for (int i = 0; i < bank.Prototypes.Count; i++)
        {
            float score = SpeakerEmbeddingMath.CosineSimilarity(embedding, bank.Prototypes[i].Embedding);
            if (score > rawBest)
            {
                rawSecond = rawBest;
                rawBest = score;
            }
            else if (score > rawSecond)
            {
                rawSecond = score;
            }
        }

        float rawTop2 = (rawBest + rawSecond) / 2f;
        float rawReported = Math.Max(rawTop2, rawCentroid);

        float effCentroid = rawCentroid;
        float effBest = rawBest;
        float effTop2 = rawTop2;
        float competitorScore = float.NaN;
        float orthogonalScore = float.NaN;
        bool isEchoDominated = false;

        // 1. TTS competitor evaluation & regularized orthogonal subspace de-echoing.
        if (competitors is { IsUsable: true } && competitors.Centroid.Length == embedding.Length)
        {
            float[] closestCompetitor = SelectClosestCompetitor(embedding, competitors, out float bestTts);
            competitorScore = bestTts;
            float rCentroidTts = SpeakerEmbeddingMath.CosineSimilarity(bank.Centroid, closestCompetitor);

            bool shouldAttemptOrthogonal = isDoubleTalkContext
                && bestTts > Math.Max(OrthogonalTriggerMinTts, Math.Max(0f, rCentroidTts) + OrthogonalTriggerExcessOverOwner)
                && Math.Abs(rCentroidTts) < OrthogonalMaxOwnerTtsCorrelation;

            if (shouldAttemptOrthogonal)
            {
                float orthoCentroid = SpeakerEmbeddingMath.RegularizedOrthogonalCosine(rawCentroid, bestTts, rCentroidTts, scoring.TtsOrthogonalFloor);
                float orthoBest = float.NegativeInfinity;
                float orthoSecond = float.NegativeInfinity;
                for (int i = 0; i < bank.Prototypes.Count; i++)
                {
                    float[] proto = bank.Prototypes[i].Embedding;
                    float protoScore = SpeakerEmbeddingMath.CosineSimilarity(embedding, proto);
                    float rProtoTts = SpeakerEmbeddingMath.CosineSimilarity(proto, closestCompetitor);
                    float ortho = SpeakerEmbeddingMath.RegularizedOrthogonalCosine(protoScore, bestTts, rProtoTts, scoring.TtsOrthogonalFloor);
                    if (ortho > orthoBest)
                    {
                        orthoSecond = orthoBest;
                        orthoBest = ortho;
                    }
                    else if (ortho > orthoSecond)
                    {
                        orthoSecond = ortho;
                    }
                }

                float orthoTop2 = (orthoBest + orthoSecond) / 2f;
                float orthoReported = Math.Max(orthoTop2, orthoCentroid);
                orthogonalScore = orthoReported;

                float rescueWeight = Math.Clamp((OrthogonalDampingZeroTts - bestTts) / (OrthogonalDampingZeroTts - OrthogonalDampingStartTts), 0f, 1f);
                if (rescueWeight > 0f && orthoReported > rawReported)
                {
                    effCentroid = Math.Clamp(rawCentroid + rescueWeight * Math.Max(0f, orthoCentroid - rawCentroid), -1f, 1f);
                    effBest = Math.Clamp(rawBest + rescueWeight * Math.Max(0f, orthoBest - rawBest), -1f, 1f);
                    effTop2 = Math.Clamp(rawTop2 + rescueWeight * Math.Max(0f, orthoTop2 - rawTop2), -1f, 1f);
                }
                else if (orthoReported < rawReported
                    && bestTts >= scoring.TtsEchoDominanceMinScore
                    && (bestTts - rawReported) >= scoring.TtsEchoDominanceMargin)
                {
                    // Removing the TTS subspace reduced owner similarity while TTS already dominates
                    // raw cosine: apparent owner similarity was borrowed from owner-TTS overlap.
                    effCentroid = Math.Clamp(Math.Min(rawCentroid, orthoCentroid), -1f, 1f);
                    effBest = Math.Clamp(Math.Min(rawBest, orthoBest), -1f, 1f);
                    effTop2 = Math.Clamp(Math.Min(rawTop2, orthoTop2), -1f, 1f);
                }
            }

            float deechoReported = Math.Max(effTop2, effCentroid);
            isEchoDominated = bestTts >= scoring.TtsEchoDominanceMinScore
                && (bestTts - rawReported) >= scoring.TtsEchoDominanceMargin
                && deechoReported < threshold;

            bool orthogonalRescued = float.IsFinite(orthogonalScore) && orthogonalScore > rawReported;
            if (!isEchoDominated && isDoubleTalkContext && !orthogonalRescued && bestTts > rawReported)
            {
                float excessTts = Math.Max(0f, bestTts - Math.Max(0f, rCentroidTts) - UnrescuedExcessOffset);
                float penalty = Math.Min(UnrescuedMaxPenalty, scoring.TtsCompetitorPenaltyWeight * excessTts);
                if (penalty > 0f)
                {
                    effCentroid = Math.Clamp(effCentroid - penalty, -1f, 1f);
                    effBest = Math.Clamp(effBest - penalty, -1f, 1f);
                    effTop2 = Math.Clamp(effTop2 - penalty, -1f, 1f);
                }
            }
        }

        // 2. Adaptive Symmetric Cohort Score Normalization (AS-Norm).
        float cohortNormalizedScore = float.NaN;
        if (cohort is { IsUsable: true } && cohort.ComputeTopKStats(embedding, out float testMean, out float testStd))
        {
            float baseReported = Math.Max(effTop2, effCentroid);
            float zTest = (baseReported - testMean) / testStd;
            cohortNormalizedScore = bankCohortStats.IsValid
                ? 0.5f * (zTest + (baseReported - bankCohortStats.CentroidMean) / bankCohortStats.CentroidStd)
                : zTest;

            float deltaCohort = Math.Clamp(
                scoring.AsNormWeight * ((cohortNormalizedScore - scoring.AsNormTargetZ) / scoring.AsNormScale),
                -scoring.AsNormMaxAdjustment,
                scoring.AsNormMaxAdjustment);
            if (!isEchoDominated && float.IsFinite(deltaCohort) && deltaCohort != 0f)
            {
                effCentroid = Math.Clamp(effCentroid + deltaCohort, -1f, 1f);
                effBest = Math.Clamp(effBest + deltaCohort, -1f, 1f);
                effTop2 = Math.Clamp(effTop2 + deltaCohort, -1f, 1f);
            }
        }

        // 3. Quality Measure Function (QMF) reliability weighting & calibrated LLR.
        float calibratedScore = Math.Clamp(Math.Max(effTop2, effCentroid), -1f, 1f);
        float durationReliability = ComputeDurationReliability(speechDurationSeconds, scoring.QmfDurationReferenceSeconds, scoring.QmfDurationFloor);
        float nearEndReliability = float.IsFinite(meanNearEndProbability) ? 0.5f + 0.5f * Math.Clamp(meanNearEndProbability, 0f, 1f) : 1f;
        float qualityWeight = Math.Clamp(durationReliability * nearEndReliability, 0.25f, 1f);

        float marginScale = Math.Max(indeterminateMargin, 0.05f);
        float llr = (calibratedScore - threshold) / marginScale * qualityWeight;
        if (isEchoDominated)
        {
            float echoExcess = float.IsFinite(competitorScore) ? Math.Max(0f, competitorScore - rawReported) : 0f;
            llr = Math.Min(llr, EchoDominatedLlrCeiling) - echoExcess / marginScale;
        }

        return new SpeakerWindowScore(
            rawCentroid,
            rawBest,
            rawTop2,
            calibratedScore,
            llr,
            competitorScore,
            orthogonalScore,
            cohortNormalizedScore,
            isEchoDominated,
            qualityWeight,
            effCentroid,
            effBest,
            effTop2);
    }

    private static float[] SelectClosestCompetitor(ReadOnlySpan<float> embedding, SpeakerCompetitorSnapshot competitors, out float bestScore)
    {
        float[] bestVector = competitors.Centroid;
        bestScore = SpeakerEmbeddingMath.CosineSimilarity(embedding, competitors.Centroid);
        for (int i = 0; i < competitors.Prototypes.Count; i++)
        {
            float[] prototype = competitors.Prototypes[i];
            float score = SpeakerEmbeddingMath.CosineSimilarity(embedding, prototype);
            if (score > bestScore)
            {
                bestScore = score;
                bestVector = prototype;
            }
        }
        return bestVector;
    }

    private static float ComputeDurationReliability(float speechDurationSeconds, float referenceSeconds, float floor)
    {
        if (!float.IsFinite(speechDurationSeconds) || speechDurationSeconds <= 0f)
            return floor;
        double denom = Math.Log(1d + Math.Max(referenceSeconds, DurationPivotSeconds) / DurationPivotSeconds);
        if (denom <= 0d)
            return 1f;
        double ratio = Math.Log(1d + speechDurationSeconds / DurationPivotSeconds) / denom;
        return Math.Clamp((float)ratio, floor, 1f);
    }
}
