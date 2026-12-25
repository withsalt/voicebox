using System.Buffers;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Pure, stateless AS-Norm speaker scoring backend combining per-prototype symmetric Z-score
/// consensus, online TTS competitor echo-dominance detection + vector-space regularized orthogonal
/// subspace de-echoing (with fresh cohort stats on the de-echoed vector), and duration/quality-aware
/// QMF LLR calibration. Holds no provider handles, mutable state, or raw-cosine fallback.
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
    private const float UnrescuedMaxPenaltyZ = 0.80f;
    private const float MinLlrMarginScaleZ = 0.25f;
    private const float EchoDominatedLlrCeiling = -2.0f;
    private const float EchoExcessLlrScale = 0.10f;

    public static float[] SelectClosestCompetitor(ReadOnlySpan<float> embedding, SpeakerCompetitorSnapshot competitors, out float bestScore)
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

    public static bool ShouldAttemptOrthogonalDeEcho(float bestTtsCosine, ReadOnlySpan<float> ownerCentroid, ReadOnlySpan<float> closestCompetitor)
    {
        float rCentroidTts = SpeakerEmbeddingMath.CosineSimilarity(ownerCentroid, closestCompetitor);
        return bestTtsCosine > Math.Max(OrthogonalTriggerMinTts, Math.Max(0f, rCentroidTts) + OrthogonalTriggerExcessOverOwner)
            && Math.Abs(rCentroidTts) < OrthogonalMaxOwnerTtsCorrelation;
    }

    public static SpeakerWindowScore Score(
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormStats testStats,
        SpeakerPrototypeBank bank,
        SpeakerAsNormBankStats bankStats,
        SpeakerAsNormCohort cohort,
        float threshold,
        float indeterminateMargin,
        SpeakerScoringPolicy scoring,
        SpeakerCompetitorSnapshot? competitors,
        float speechDurationSeconds,
        float meanNearEndProbability,
        bool isDoubleTalkContext,
        float matchThresholdOverride = float.NaN)
    {
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(bankStats);
        ArgumentNullException.ThrowIfNull(cohort);
        ArgumentNullException.ThrowIfNull(scoring);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        if (competitors is not { IsUsable: true } || competitors.Centroid.Length != embedding.Length)
        {
            SpeakerDeEchoContext empty = default;
            return ScoreWithDeEchoContext(
                embedding,
                in testStats,
                bank,
                bankStats,
                in empty,
                threshold,
                indeterminateMargin,
                scoring,
                speechDurationSeconds,
                meanNearEndProbability,
                isDoubleTalkContext,
                matchThresholdOverride);
        }

        float[] closestCompetitor = SelectClosestCompetitor(embedding, competitors, out float bestTts);
        bool shouldAttempt = isDoubleTalkContext && ShouldAttemptOrthogonalDeEcho(bestTts, bank.Centroid, closestCompetitor);
        if (!shouldAttempt)
        {
            var noOrtho = new SpeakerDeEchoContext
            {
                HasCompetitor = true,
                ClosestCompetitor = closestCompetitor,
                BestTtsCosine = bestTts,
            };
            return ScoreWithDeEchoContext(
                embedding,
                in testStats,
                bank,
                bankStats,
                in noOrtho,
                threshold,
                indeterminateMargin,
                scoring,
                speechDurationSeconds,
                meanNearEndProbability,
                isDoubleTalkContext,
                matchThresholdOverride);
        }

        int dim = embedding.Length;
        float[]? rented = dim > 512 ? ArrayPool<float>.Shared.Rent(dim) : null;
        Span<float> orthoBuf = rented is not null ? rented.AsSpan(0, dim) : stackalloc float[dim];
        try
        {
            SpeakerAsNormStats orthoTestStats = default;
            bool hasOrtho = SpeakerEmbeddingMath.TryComputeOrthogonalResidual(embedding, closestCompetitor, bestTts, orthoBuf, out float residualNorm)
                && cohort.TryComputeStats(orthoBuf, scoring.AsNormTopK, scoring.AsNormMinStd, out orthoTestStats);

            var context = new SpeakerDeEchoContext
            {
                HasCompetitor = true,
                ClosestCompetitor = closestCompetitor,
                BestTtsCosine = bestTts,
                HasOrthogonalResidual = hasOrtho,
                OrthogonalResidual = hasOrtho ? orthoBuf : ReadOnlySpan<float>.Empty,
                ResidualNorm = hasOrtho ? residualNorm : 0f,
                OrthogonalTestStats = orthoTestStats,
            };
            return ScoreWithDeEchoContext(
                embedding,
                in testStats,
                bank,
                bankStats,
                in context,
                threshold,
                indeterminateMargin,
                scoring,
                speechDurationSeconds,
                meanNearEndProbability,
                isDoubleTalkContext,
                matchThresholdOverride);
        }
        finally
        {
            if (rented is not null)
                ArrayPool<float>.Shared.Return(rented);
        }
    }

    public static SpeakerWindowScore ScoreWithDeEchoContext(
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormStats testStats,
        SpeakerPrototypeBank bank,
        SpeakerAsNormBankStats bankStats,
        in SpeakerDeEchoContext deEcho,
        float threshold,
        float indeterminateMargin,
        SpeakerScoringPolicy scoring,
        float speechDurationSeconds,
        float meanNearEndProbability,
        bool isDoubleTalkContext,
        float matchThresholdOverride = float.NaN)
    {
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(bankStats);
        ArgumentNullException.ThrowIfNull(scoring);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        SpeakerAsNormWindowScore baseZ = SpeakerAsNormScorer.ScoreWithRawCosine(
            embedding,
            bank,
            bankStats,
            in testStats,
            isEchoDominated: false,
            scoring.AsNormMinStd,
            out float rawReported);
        if (!baseZ.IsValid)
            return SpeakerWindowScore.Invalid;

        float effCentroid = baseZ.CentroidZ;
        float effBest = baseZ.BestPrototypeZ;
        float effTop2 = baseZ.Top2MeanZ;
        float competitorScore = float.NaN;
        float orthogonalScore = float.NaN;
        bool isEchoDominated = false;

        // 1. TTS competitor evaluation & vector-space regularized orthogonal subspace de-echoing.
        if (deEcho.HasCompetitor && deEcho.ClosestCompetitor is { Length: > 0 } closestCompetitor && closestCompetitor.Length == embedding.Length)
        {
            float bestTts = deEcho.BestTtsCosine;
            competitorScore = bestTts;
            float rCentroidTts = SpeakerEmbeddingMath.CosineSimilarity(bank.Centroid, closestCompetitor);
            bool orthogonalRescued = false;

            bool shouldAttemptOrthogonal = isDoubleTalkContext
                && bestTts > Math.Max(OrthogonalTriggerMinTts, Math.Max(0f, rCentroidTts) + OrthogonalTriggerExcessOverOwner)
                && Math.Abs(rCentroidTts) < OrthogonalMaxOwnerTtsCorrelation;

            if (shouldAttemptOrthogonal && deEcho.HasOrthogonalResidual && deEcho.OrthogonalTestStats.IsValid)
            {
                SpeakerAsNormStats orthoStats = deEcho.OrthogonalTestStats;
                SpeakerAsNormWindowScore orthoZ = SpeakerAsNormScorer.Score(
                    deEcho.OrthogonalResidual,
                    bank,
                    bankStats,
                    in orthoStats,
                    isEchoDominated: false,
                    scoring.AsNormMinStd);
                if (orthoZ.IsValid)
                {
                    orthogonalScore = orthoZ.ConsensusZ;
                    float dampingSpan = OrthogonalDampingZeroTts - OrthogonalDampingStartTts;
                    float rescueWeight = Math.Clamp((OrthogonalDampingZeroTts - bestTts) / dampingSpan, 0f, 1f);
                    float floorScale = Math.Clamp(deEcho.ResidualNorm / Math.Max(deEcho.ResidualNorm, scoring.TtsOrthogonalFloor), 0f, 1f);
                    float effectiveWeight = rescueWeight * floorScale;

                    if (effectiveWeight > 0f && orthoZ.ConsensusZ > baseZ.ConsensusZ)
                    {
                        effCentroid = baseZ.CentroidZ + effectiveWeight * Math.Max(0f, orthoZ.CentroidZ - baseZ.CentroidZ);
                        effBest = baseZ.BestPrototypeZ + effectiveWeight * Math.Max(0f, orthoZ.BestPrototypeZ - baseZ.BestPrototypeZ);
                        effTop2 = baseZ.Top2MeanZ + effectiveWeight * Math.Max(0f, orthoZ.Top2MeanZ - baseZ.Top2MeanZ);
                        orthogonalRescued = true;
                    }
                    else if (orthoZ.ConsensusZ < baseZ.ConsensusZ
                        && bestTts >= scoring.TtsEchoDominanceMinScore
                        && (bestTts - rawReported) >= scoring.TtsEchoDominanceMargin)
                    {
                        // Removing the TTS subspace reduced owner AS-Norm Z-score while TTS already dominates
                        // raw cosine: apparent owner similarity was borrowed from owner-TTS overlap.
                        effCentroid = Math.Min(baseZ.CentroidZ, orthoZ.CentroidZ);
                        effBest = Math.Min(baseZ.BestPrototypeZ, orthoZ.BestPrototypeZ);
                        effTop2 = Math.Min(baseZ.Top2MeanZ, orthoZ.Top2MeanZ);
                    }
                }
            }

            float deechoConsensus = Math.Max(effTop2, Math.Min(effCentroid, effBest));
            isEchoDominated = bestTts >= scoring.TtsEchoDominanceMinScore
                && (bestTts - rawReported) >= scoring.TtsEchoDominanceMargin
                && deechoConsensus < threshold;

            if (!isEchoDominated && isDoubleTalkContext && !orthogonalRescued && bestTts > rawReported)
            {
                float excessTts = Math.Max(0f, bestTts - Math.Max(0f, rCentroidTts) - UnrescuedExcessOffset);
                float penaltyZ = Math.Min(UnrescuedMaxPenaltyZ, scoring.TtsCompetitorPenaltyWeight * excessTts);
                if (penaltyZ > 0f)
                {
                    effCentroid -= penaltyZ;
                    effBest -= penaltyZ;
                    effTop2 -= penaltyZ;
                }
            }
        }

        // 2. Quality Measure Function (QMF) reliability weighting & calibrated LLR on AS-Norm Z-score scale.
        float calibratedScore = Math.Max(effTop2, Math.Min(effCentroid, effBest));
        float durationReliability = ComputeDurationReliability(speechDurationSeconds, scoring.QmfDurationReferenceSeconds, scoring.QmfDurationFloor);
        float nearEndReliability = float.IsFinite(meanNearEndProbability) ? 0.5f + 0.5f * Math.Clamp(meanNearEndProbability, 0f, 1f) : 1f;
        float qualityWeight = Math.Clamp(durationReliability * nearEndReliability, 0.25f, 1f);

        float llrThreshold = float.IsFinite(matchThresholdOverride) ? matchThresholdOverride : threshold;
        float marginScale = Math.Max(indeterminateMargin, MinLlrMarginScaleZ);
        float llr = (calibratedScore - llrThreshold) / marginScale * qualityWeight;
        if (isEchoDominated)
        {
            float echoExcess = float.IsFinite(competitorScore) ? Math.Max(0f, competitorScore - rawReported) : 0f;
            llr = Math.Min(llr, EchoDominatedLlrCeiling) - echoExcess / EchoExcessLlrScale;
        }

        return new SpeakerWindowScore(
            baseZ.CentroidZ,
            baseZ.BestPrototypeZ,
            baseZ.Top2MeanZ,
            calibratedScore,
            llr,
            competitorScore,
            orthogonalScore,
            isEchoDominated,
            qualityWeight,
            effCentroid,
            effBest,
            effTop2,
            rawReported);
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
