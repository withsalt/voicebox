using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Per-prototype Adaptive S-Norm with post-normalization re-ranking consensus:
/// <c>z_i = 0.5 * ((s_i - mu_i) / sigma_i + (s_i - mu_t) / sigma_t)</c> for each prototype and the
/// bank centroid, then <c>z_top2 = 0.5 * (z_best + z_second)</c> over prototypes only (centroid
/// excluded from prototype ranking), and <c>consensus = max(z_top2, min(z_centroid, z_best))</c>.
/// Preserves the raw cosine echo-dominance gate so normalized scores can never bypass echo rejection.
/// </summary>
internal static class SpeakerAsNormScorer
{
    public static SpeakerAsNormWindowScore Score(
        ReadOnlySpan<float> embedding,
        SpeakerPrototypeBank bank,
        SpeakerAsNormBankStats bankStats,
        in SpeakerAsNormStats testStats,
        bool isEchoDominated,
        float minStd)
        => ScoreCore(embedding, bank, bankStats, in testStats, isEchoDominated, minStd, out _);

    public static SpeakerAsNormWindowScore ScoreWithRawCosine(
        ReadOnlySpan<float> embedding,
        SpeakerPrototypeBank bank,
        SpeakerAsNormBankStats bankStats,
        in SpeakerAsNormStats testStats,
        bool isEchoDominated,
        float minStd,
        out float rawReportedCosine)
        => ScoreCore(embedding, bank, bankStats, in testStats, isEchoDominated, minStd, out rawReportedCosine);

    public static float SymmetricZ(float rawScore, in SpeakerAsNormStats templateStats, in SpeakerAsNormStats testStats)
    {
        if (!float.IsFinite(rawScore) || !templateStats.IsValid || !testStats.IsValid)
            return float.NaN;
        double zEnroll = (rawScore - templateStats.Mean) / templateStats.Std;
        double zTest = (rawScore - testStats.Mean) / testStats.Std;
        return (float)(0.5 * (zEnroll + zTest));
    }

    private static SpeakerAsNormWindowScore ScoreCore(
        ReadOnlySpan<float> embedding,
        SpeakerPrototypeBank bank,
        SpeakerAsNormBankStats bankStats,
        in SpeakerAsNormStats testStats,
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

        SpeakerAsNormStats centroidStats = bankStats.CentroidStats;
        if (testStats.Std < minStd || centroidStats.Std < minStd)
            return default;

        float rawCentroid = SpeakerEmbeddingMath.CosineSimilarity(embedding, bank.Centroid);
        float zCentroid = SymmetricZ(rawCentroid, in centroidStats, in testStats);
        if (!float.IsFinite(zCentroid))
            return default;

        float rawBest = float.NegativeInfinity;
        float rawSecond = float.NegativeInfinity;
        float zBest = float.NegativeInfinity;
        float zSecond = float.NegativeInfinity;
        int bestIdx = -1;
        for (int i = 0; i < bank.Prototypes.Count; i++)
        {
            SpeakerAsNormStats protoStats = bankStats.PrototypeStats[i];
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

        float rawTop2 = 0.5f * (rawBest + rawSecond);
        rawReportedCosine = Math.Max(rawTop2, rawCentroid);

        float zTop2 = 0.5f * (zBest + zSecond);
        float zConsensus = Math.Max(zTop2, Math.Min(zCentroid, zBest));
        return new SpeakerAsNormWindowScore(zCentroid, zBest, zSecond, zTop2, zConsensus, bestIdx, isEchoDominated, testStats.CohortVersion);
    }
}
