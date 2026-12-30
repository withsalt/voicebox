using System.Buffers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.State;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Unified stateless AS-Norm speaker scorer combining per-prototype symmetric Z-score consensus,
/// vector-space regularized TTS orthogonal de-echoing, duration/quality-aware QMF LLR calibration,
/// and dual-bank selection (shared by both online verification and offline enrollment confirmation).
/// </summary>
internal static class SpeakerScorer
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

    public static float SymmetricZ(float rawScore, in SpeakerAsNormCohort.Stats templateStats, in SpeakerAsNormCohort.Stats testStats)
    {
        if (!float.IsFinite(rawScore) || !templateStats.IsValid || !testStats.IsValid)
            return float.NaN;
        double zEnroll = (rawScore - templateStats.Mean) / templateStats.Std;
        double zTest = (rawScore - testStats.Mean) / testStats.Std;
        return (float)(0.5 * (zEnroll + zTest));
    }

    public static AsNormScore ScoreAsNorm(
        ReadOnlySpan<float> embedding,
        SpeakerPrototypeBank bank,
        SpeakerAsNormCohort.BankStats bankStats,
        in SpeakerAsNormCohort.Stats testStats,
        bool isEchoDominated,
        float minStd,
        out float rawReportedCosine)
    {
        rawReportedCosine = float.NaN;
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(bankStats);
        if (!bank.IsUsable
            || !bankStats.IsValid
            || !testStats.IsValid
            || bankStats.PrototypeStats.Length != bank.Prototypes.Count
            || !string.Equals(bankStats.CohortVersion, testStats.CohortVersion, StringComparison.Ordinal)
            || embedding.Length != bank.Centroid.Length
            || !float.IsFinite(minStd)
            || minStd <= 0f)
        {
            return default;
        }

        SpeakerAsNormCohort.Stats centroidStats = bankStats.CentroidStats;
        if (testStats.Std < minStd || centroidStats.Std < minStd)
            return default;

        float rawCentroid = SpeakerEmbeddingMath.CosineSimilarity(embedding, bank.Centroid);
        float zCentroid = SymmetricZ(rawCentroid, in centroidStats, in testStats);
        if (!float.IsFinite(zCentroid))
            return default;

        float rawBest = float.NegativeInfinity, rawSecond = float.NegativeInfinity;
        float zBest = float.NegativeInfinity, zSecond = float.NegativeInfinity;
        int bestIdx = -1;
        for (int i = 0; i < bank.Prototypes.Count; i++)
        {
            SpeakerAsNormCohort.Stats protoStats = bankStats.PrototypeStats[i];
            if (!protoStats.IsValid || protoStats.Std < minStd)
                return default;

            float rawProto = SpeakerEmbeddingMath.CosineSimilarity(embedding, bank.Prototypes[i].Embedding);
            if (rawProto > rawBest)
            {
                rawSecond = rawBest;
                rawBest = rawProto;
            }
            else if (rawProto > rawSecond)
            {
                rawSecond = rawProto;
            }

            float zProto = SymmetricZ(rawProto, in protoStats, in testStats);
            if (!float.IsFinite(zProto))
                return default;

            if (zProto > zBest)
            {
                zSecond = zBest;
                zBest = zProto;
                bestIdx = i;
            }
            else if (zProto > zSecond)
            {
                zSecond = zProto;
            }
        }

        if (!float.IsFinite(zBest) || !float.IsFinite(zSecond))
            return default;

        rawReportedCosine = Math.Max(0.5f * (rawBest + rawSecond), rawCentroid);
        float zTop2 = 0.5f * (zBest + zSecond);
        float zConsensus = Math.Max(zTop2, Math.Min(zCentroid, zBest));
        return new AsNormScore(zCentroid, zBest, zSecond, zTop2, zConsensus, bestIdx, isEchoDominated, testStats.CohortVersion);
    }

    public static SpeakerWindowScore Score(
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormCohort.Stats testStats,
        SpeakerPrototypeBank bank,
        SpeakerAsNormCohort.BankStats bankStats,
        SpeakerAsNormCohort cohort,
        float threshold,
        float indeterminateMargin,
        SpeakerDecisionPolicy.ScoringPolicy scoring,
        SpeakerCompetitorBank.BankSnapshot? competitors,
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

        AsNormScore baseZ = ScoreAsNorm(embedding, bank, bankStats, in testStats, isEchoDominated: false, scoring.AsNormMinStd, out float rawReported);
        if (!baseZ.IsValid)
            return SpeakerWindowScore.Invalid;

        float effCentroid = baseZ.CentroidZ;
        float effBest = baseZ.BestPrototypeZ;
        float effTop2 = baseZ.Top2MeanZ;
        float competitorScore = float.NaN;
        float orthogonalScore = float.NaN;
        bool isEchoDominated = false;

        if (competitors is { IsUsable: true } && competitors.Centroid.Length == embedding.Length)
        {
            float[] closestCompetitor = SelectClosestCompetitor(embedding, competitors, out float bestTts);
            competitorScore = bestTts;
            float rCentroidTts = SpeakerEmbeddingMath.CosineSimilarity(bank.Centroid, closestCompetitor);
            bool orthogonalRescued = false;

            bool shouldAttemptOrthogonal = isDoubleTalkContext
                && bestTts > Math.Max(OrthogonalTriggerMinTts, Math.Max(0f, rCentroidTts) + OrthogonalTriggerExcessOverOwner)
                && Math.Abs(rCentroidTts) < OrthogonalMaxOwnerTtsCorrelation;

            if (shouldAttemptOrthogonal)
            {
                int dim = embedding.Length;
                float[]? rented = dim > 512 ? ArrayPool<float>.Shared.Rent(dim) : null;
                Span<float> orthoBuf = rented is not null ? rented.AsSpan(0, dim) : stackalloc float[dim];
                try
                {
                    if (SpeakerEmbeddingMath.TryComputeOrthogonalResidual(embedding, closestCompetitor, bestTts, orthoBuf, out float residualNorm)
                        && cohort.TryComputeStats(orthoBuf, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats orthoStats))
                    {
                        AsNormScore orthoZ = ScoreAsNorm(orthoBuf, bank, bankStats, in orthoStats, isEchoDominated: false, scoring.AsNormMinStd, out _);
                        if (orthoZ.IsValid)
                        {
                            orthogonalScore = orthoZ.ConsensusZ;
                            float dampingSpan = OrthogonalDampingZeroTts - OrthogonalDampingStartTts;
                            float rescueWeight = Math.Clamp((OrthogonalDampingZeroTts - bestTts) / dampingSpan, 0f, 1f);
                            float floorScale = Math.Clamp(residualNorm / Math.Max(residualNorm, scoring.TtsOrthogonalFloor), 0f, 1f);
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
                                effCentroid = Math.Min(baseZ.CentroidZ, orthoZ.CentroidZ);
                                effBest = Math.Min(baseZ.BestPrototypeZ, orthoZ.BestPrototypeZ);
                                effTop2 = Math.Min(baseZ.Top2MeanZ, orthoZ.Top2MeanZ);
                            }
                        }
                    }
                }
                finally
                {
                    if (rented is not null)
                        ArrayPool<float>.Shared.Return(rented);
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

    public static SpeakerWindowScore ScoreAcrossBanks(
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormCohort.Stats testStats,
        SpeakerPrototypeBank primaryBank,
        SpeakerAsNormCohort.BankStats primaryBankStats,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerAsNormCohort.BankStats? secondaryBankStats,
        SpeakerAsNormCohort cohort,
        float baseThreshold,
        float effectiveMatchThreshold,
        float indeterminateMargin,
        SpeakerDecisionPolicy.ScoringPolicy scoring,
        SpeakerCompetitorBank.BankSnapshot? competitors,
        float speechDurationSeconds,
        float meanNearEndProbability,
        bool isDoubleTalkContext)
    {
        SpeakerWindowScore best = Score(
            embedding,
            in testStats,
            primaryBank,
            primaryBankStats,
            cohort,
            baseThreshold,
            indeterminateMargin,
            scoring,
            competitors,
            speechDurationSeconds,
            meanNearEndProbability,
            isDoubleTalkContext,
            effectiveMatchThreshold);

        if (secondaryBank is not null
            && secondaryBankStats is { IsValid: true }
            && !ReferenceEquals(secondaryBank, primaryBank)
            && secondaryBank.IsUsable
            && secondaryBank.Centroid.Length == embedding.Length)
        {
            SpeakerWindowScore alt = Score(
                embedding,
                in testStats,
                secondaryBank,
                secondaryBankStats,
                cohort,
                baseThreshold,
                indeterminateMargin,
                scoring,
                competitors,
                speechDurationSeconds,
                meanNearEndProbability,
                isDoubleTalkContext,
                effectiveMatchThreshold);
            bool altBetter = alt.IsFinite
                && (!best.IsFinite || (best.IsEchoDominated && !alt.IsEchoDominated) || (!alt.IsEchoDominated && alt.Reported > best.Reported));
            if (altBetter)
                best = alt;
        }

        return best;
    }

    private static float[] SelectClosestCompetitor(ReadOnlySpan<float> embedding, SpeakerCompetitorBank.BankSnapshot competitors, out float bestScore)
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

    internal readonly record struct AsNormScore(
        float CentroidZ,
        float BestPrototypeZ,
        float SecondPrototypeZ,
        float Top2MeanZ,
        float ConsensusZ,
        int BestPrototypeIndex,
        bool BlockedByEchoDominance,
        string CohortVersion)
    {
        public bool IsValid => float.IsFinite(CentroidZ)
            && float.IsFinite(BestPrototypeZ)
            && float.IsFinite(SecondPrototypeZ)
            && float.IsFinite(Top2MeanZ)
            && float.IsFinite(ConsensusZ)
            && BestPrototypeIndex >= 0
            && !string.IsNullOrEmpty(CohortVersion);

        public bool ClearsThreshold(float thresholdZ) => IsValid && !BlockedByEchoDominance && ConsensusZ >= thresholdZ;
    }
}
