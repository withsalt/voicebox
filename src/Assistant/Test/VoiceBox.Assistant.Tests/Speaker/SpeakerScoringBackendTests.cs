using VoiceBox.Assistant.Modules.Speaker.Enrollment;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerScoringBackendTests
{
    private static readonly SpeakerScoringPolicy DefaultScoring = new(
        CohortTopK: 10,
        AsNormWeight: 0.08f,
        AsNormTargetZ: 2.0f,
        AsNormScale: 2.0f,
        AsNormMaxAdjustment: 0.12f,
        TtsOrthogonalFloor: 0.55f,
        TtsEchoDominanceMinScore: 0.50f,
        TtsEchoDominanceMargin: 0.12f,
        TtsCompetitorPenaltyWeight: 0.35f,
        QmfDurationReferenceSeconds: 1.2f,
        QmfDurationFloor: 0.55f,
        MaxEvaluationWindowSamples: 32000,
        MinCompactedSpeechSamples: 4000,
        NearEndMaskMinProbability: 0.35f,
        RenderActiveRms: 0.01f,
        MaxCompetitorPrototypes: 4);

    [Fact]
    public void CleanAudio_PreservesRawMultiPrototypeScoresAndSingleOutlierProtection()
    {
        SpeakerPrototypeBank bank = CreateBank(centroid: Unit(1f, 0f, 0f, 0f), p1: Unit(0.95f, 0.31225f, 0f, 0f), p2: Unit(0.95f, -0.31225f, 0f, 0f));

        // Probe near p1 (0.72) but far from p2 (0.20) and centroid (0.48) -> single outlier must not match.
        float[] outlierProbe = Unit(0.48f, 0.87727f, 0f, 0f);
        SpeakerWindowScore score = SpeakerScoringBackend.Score(
            outlierProbe,
            bank,
            threshold: 0.50f,
            indeterminateMargin: 0.08f,
            DefaultScoring,
            competitors: null,
            cohort: null,
            bankCohortStats: default,
            speechDurationSeconds: 0.8f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);

        Assert.True(score.IsFinite);
        Assert.Equal(score.RawReported, score.CalibratedScore, 4);
        Assert.True(score.BestPrototypeScore >= 0.70f);
        Assert.False(SpeakerProfileMatcher.IsMatch(in score, 0.50f));
    }

    [Fact]
    public void PureTtsEcho_TriggersEchoDominanceRejectionWithStronglyNegativeLlr()
    {
        SpeakerPrototypeBank owner = OwnerBankOnAxis0();
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        Assert.True(competitors.ObservePrototype(Unit(0f, 1f, 0f, 0f)));

        float[] echoEmbedding = Unit(0.08f, 0.9968f, 0f, 0f);
        SpeakerWindowScore score = SpeakerScoringBackend.Score(
            echoEmbedding,
            owner,
            threshold: 0.50f,
            indeterminateMargin: 0.08f,
            DefaultScoring,
            competitors.Snapshot,
            cohort: null,
            bankCohortStats: default,
            speechDurationSeconds: 0.6f,
            meanNearEndProbability: 0.25f,
            isDoubleTalkContext: true);

        Assert.True(score.IsEchoDominated);
        Assert.True(score.HasCompetitorScore);
        Assert.True(score.CompetitorScore > 0.95f);
        Assert.False(SpeakerProfileMatcher.IsMatch(in score, 0.50f));
        Assert.True(SpeakerProfileMatcher.IsRejected(in score, 0.50f, 0.08f));
        Assert.True(score.LogLikelihoodRatio <= -2.0f);
    }

    [Fact]
    public void SimilarGenderTtsEcho_CannotPiggybackOnOwnerTtsOverlapToFalseAccept()
    {
        SpeakerPrototypeBank owner = OwnerBankOnAxis0();
        // TTS voice shares 0.60 cosine correlation with owner (same gender/pitch).
        float[] similarTts = Unit(0.60f, 0.80f, 0f, 0f);
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        Assert.True(competitors.ObservePrototype(similarTts));

        // Echo embedding has raw owner cosine ~0.52 (>= threshold 0.50) purely via TTS overlap, while TTS cosine is ~0.85.
        float[] echoEmbedding = Unit(0.52f, 0.68f, 0.517f, 0f);
        SpeakerWindowScore score = SpeakerScoringBackend.Score(
            echoEmbedding,
            owner,
            threshold: 0.50f,
            indeterminateMargin: 0.08f,
            DefaultScoring,
            competitors.Snapshot,
            cohort: null,
            bankCohortStats: default,
            speechDurationSeconds: 0.6f,
            meanNearEndProbability: 0.30f,
            isDoubleTalkContext: true);

        Assert.True(score.RawReported >= 0.50f);
        Assert.True(score.CalibratedScore < 0.50f);
        Assert.True(score.IsEchoDominated);
        Assert.False(SpeakerProfileMatcher.IsMatch(in score, 0.50f));
        Assert.True(SpeakerProfileMatcher.IsRejected(in score, 0.50f, 0.08f));
    }

    [Fact]
    public void DoubleTalkOwnerMixedWithTts_RegularizedOrthogonalProjectionRescuesOwner()
    {
        SpeakerPrototypeBank owner = OwnerBankOnAxis0();
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        Assert.True(competitors.ObservePrototype(Unit(0f, 1f, 0f, 0f)));

        // Owner + loud orthogonal TTS mix: raw owner cosine is 0.42 (< 0.50 threshold), TTS cosine is 0.78.
        float[] doubleTalkOwner = Unit(0.42f, 0.78f, 0.464f, 0f);
        SpeakerWindowScore score = SpeakerScoringBackend.Score(
            doubleTalkOwner,
            owner,
            threshold: 0.50f,
            indeterminateMargin: 0.08f,
            DefaultScoring,
            competitors.Snapshot,
            cohort: null,
            bankCohortStats: default,
            speechDurationSeconds: 0.6f,
            meanNearEndProbability: 0.75f,
            isDoubleTalkContext: true);

        Assert.True(score.RawReported < 0.50f);
        Assert.True(score.HasOrthogonalScore);
        Assert.True(score.OrthogonalOwnerScore > 0.55f);
        Assert.True(score.CalibratedScore >= 0.50f);
        Assert.False(score.IsEchoDominated);
        Assert.True(SpeakerProfileMatcher.IsMatch(in score, 0.50f));
    }

    [Fact]
    public void DoubleTalkImpostorMixedWithTts_StaysRejectedEvenWithOrthogonalProjection()
    {
        SpeakerPrototypeBank owner = OwnerBankOnAxis0();
        var competitors = new SpeakerCompetitorBank(maxPrototypes: 4);
        Assert.True(competitors.ObservePrototype(Unit(0f, 1f, 0f, 0f)));

        // Impostor (axis 2 with tiny 0.08 owner bleed) + loud TTS (axis 1).
        float[] doubleTalkImpostor = Unit(0.08f, 0.76f, 0.645f, 0f);
        SpeakerWindowScore score = SpeakerScoringBackend.Score(
            doubleTalkImpostor,
            owner,
            threshold: 0.50f,
            indeterminateMargin: 0.08f,
            DefaultScoring,
            competitors.Snapshot,
            cohort: null,
            bankCohortStats: default,
            speechDurationSeconds: 0.6f,
            meanNearEndProbability: 0.75f,
            isDoubleTalkContext: true);

        Assert.True(score.CalibratedScore < 0.40f);
        Assert.False(SpeakerProfileMatcher.IsMatch(in score, 0.50f));
        Assert.True(SpeakerProfileMatcher.IsRejected(in score, 0.50f, 0.08f));
    }

    [Fact]
    public void AsNormCohort_BoostsCompressedOwnerAndPenalizesImpostorHubWithinConfiguredBounds()
    {
        // Build a 12-vector background cohort with realistic cosine spread (~0.05..0.32) against owner axis 0.
        var cohortVectors = new List<float[]>(12);
        for (int i = 0; i < 12; i++)
        {
            var v = new float[8];
            v[0] = 0.04f + 0.025f * i;
            v[1] = 0.70f;
            v[2 + (i % 5)] = 0.55f;
            Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(v));
            cohortVectors.Add(v);
        }

        var cohort = new SpeakerCohort(cohortVectors, topK: 10);
        SpeakerPrototypeBank owner = OwnerBank8D();
        SpeakerBankCohortStats bankStats = cohort.PrecomputeBankStats(owner);
        Assert.True(bankStats.IsValid);

        // Compressed owner embedding (raw 0.48 < 0.50 threshold, orthogonal to cohort cluster -> high Z-score -> boosted).
        float[] compressedOwner = Unit8(0.48f, 0f, 0f, 0f, 0f, 0f, 0f, 0.877f);
        SpeakerWindowScore ownerScore = SpeakerScoringBackend.Score(
            compressedOwner,
            owner,
            threshold: 0.50f,
            indeterminateMargin: 0.08f,
            DefaultScoring,
            competitors: null,
            cohort,
            in bankStats,
            speechDurationSeconds: 0.4f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);

        Assert.True(ownerScore.HasCohortScore);
        Assert.True(ownerScore.CohortNormalizedScore > DefaultScoring.AsNormTargetZ);
        Assert.True(ownerScore.CalibratedScore > ownerScore.RawReported);
        Assert.True(ownerScore.CalibratedScore - ownerScore.RawReported <= DefaultScoring.AsNormMaxAdjustment + 1e-4f);
        Assert.True(SpeakerProfileMatcher.IsMatch(in ownerScore, 0.50f));

        // Impostor aligned with cohort hub (very similar to the entire cohort on axis 1 -> negative zTest -> penalized).
        float[] impostorHub = Unit8(0.44f, 0.80f, 0.25f, 0.25f, 0.15f, 0.10f, 0.05f, 0f);
        SpeakerWindowScore impostorScore = SpeakerScoringBackend.Score(
            impostorHub,
            owner,
            threshold: 0.50f,
            indeterminateMargin: 0.08f,
            DefaultScoring,
            competitors: null,
            cohort,
            in bankStats,
            speechDurationSeconds: 0.8f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);

        Assert.True(impostorScore.HasCohortScore);
        Assert.True(impostorScore.CohortNormalizedScore < ownerScore.CohortNormalizedScore);
        Assert.True(impostorScore.RawReported - impostorScore.CalibratedScore <= DefaultScoring.AsNormMaxAdjustment + 1e-4f);
        Assert.False(SpeakerProfileMatcher.IsMatch(in impostorScore, 0.50f));
    }

    [Fact]
    public void QmfQualityWeight_ScalesWithSpeechDurationAndNearEndProbability()
    {
        SpeakerPrototypeBank owner = OwnerBankOnAxis0();
        float[] ownerProbe = Unit(0.65f, 0f, 0.76f, 0f);

        SpeakerWindowScore shortLowProb = SpeakerScoringBackend.Score(
            ownerProbe,
            owner,
            0.50f,
            0.08f,
            DefaultScoring,
            null,
            null,
            default,
            speechDurationSeconds: 0.25f,
            meanNearEndProbability: 0.25f,
            isDoubleTalkContext: true);
        SpeakerWindowScore longHighProb = SpeakerScoringBackend.Score(
            ownerProbe,
            owner,
            0.50f,
            0.08f,
            DefaultScoring,
            null,
            null,
            default,
            speechDurationSeconds: 1.20f,
            meanNearEndProbability: 0.95f,
            isDoubleTalkContext: true);

        Assert.True(longHighProb.QualityWeight > shortLowProb.QualityWeight);
        Assert.True(longHighProb.LogLikelihoodRatio > shortLowProb.LogLikelihoodRatio);
    }

    private static SpeakerPrototypeBank OwnerBankOnAxis0() => CreateBank(Unit(1f, 0f, 0f, 0f), Unit(1f, 0f, 0f, 0f), Unit(0.99f, 0f, 0f, 0.14107f));

    private static SpeakerPrototypeBank OwnerBank8D()
    {
        float[] centroid = Unit8(1f, 0f, 0f, 0f, 0f, 0f, 0f, 0f);
        float[] second = Unit8(0.99f, 0f, 0f, 0f, 0f, 0f, 0f, 0.14107f);
        return CreateBank(centroid, centroid, second);
    }

    private static SpeakerPrototypeBank CreateBank(float[] centroid, float[] p1, float[] p2)
        => new(centroid, [new SpeakerPrototype("p1", p1, 1f), new SpeakerPrototype("p2", p2, 0.99f)]);

    private static float[] Unit(float x, float y, float z, float w)
    {
        float[] v = [x, y, z, w];
        Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(v));
        return v;
    }

    private static float[] Unit8(float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7)
    {
        float[] v = [v0, v1, v2, v3, v4, v5, v6, v7];
        Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(v));
        return v;
    }
}
