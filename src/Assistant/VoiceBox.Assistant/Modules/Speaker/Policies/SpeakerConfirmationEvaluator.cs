using System.Buffers;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Streaming;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Narrow public verification entry point for independent enrollment confirmation (pure AS-Norm,
/// fail-closed on missing or mismatched cohort). Uses the exact causal streaming encoder, real
/// frame quality <c>q_t</c>, 0%-overlap H1/H2 half-split consistency, and
/// <see cref="SpeakerScoringBackend"/> with zeroed recent-owner prior and session adaptation.
/// </summary>
public static class SpeakerConfirmationEvaluator
{
    public static void ValidateCohort(ISpeakerService speaker, VoiceAssistantSpeakerOptions options)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(options);
        SpeakerScoringOptions scoring = options.Scoring ?? new SpeakerScoringOptions();
        _ = SpeakerAsNormCohort.LoadRequired(speaker, scoring.AsNormCohortPath);
    }

    public static void ValidateBanksForCohort(
        ISpeakerService speaker,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks,
        VoiceAssistantSpeakerOptions options)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(banks);
        ArgumentNullException.ThrowIfNull(options);

        SpeakerScoringOptions scoring = options.Scoring ?? new SpeakerScoringOptions();
        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.LoadRequired(speaker, scoring.AsNormCohortPath);
        _ = cohort.ComputeRequiredBankStats(banks, scoring.AsNormTopK, scoring.AsNormMinStd);
    }

    public static bool EvaluateWindow(
        ISpeakerService speaker,
        SpeakerPrototypeBank bank,
        ReadOnlySpan<float> embedding,
        VoiceAssistantSpeakerOptions options,
        out float reported)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(options);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        ResolvePolicyAndCohort(
            speaker,
            bank,
            options,
            isDoubleTalkContext: false,
            out _,
            out SpeakerPurposePolicy confirm,
            out SpeakerScoringPolicy scoring,
            out SpeakerAsNormCohort cohort,
            out SpeakerAsNormBankStats bankStats);
        if (embedding.Length != bank.Centroid.Length
            || !SpeakerEmbeddingMath.IsFiniteNonZero(embedding)
            || !cohort.TryComputeStats(embedding, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormStats testStats))
        {
            reported = float.NaN;
            return false;
        }

        SpeakerWindowScore score = SpeakerScoringBackend.Score(
            embedding,
            in testStats,
            bank,
            bankStats,
            cohort,
            confirm.Threshold,
            confirm.IndeterminateScoreMargin,
            scoring,
            competitors: null,
            speechDurationSeconds: 0.5f,
            meanNearEndProbability: float.NaN,
            isDoubleTalkContext: false);
        if (!score.IsFinite)
        {
            reported = float.NaN;
            return false;
        }

        reported = score.Reported;
        return score.IsMatch(confirm.Threshold);
    }

    public static SpeakerConfirmationEvaluation EvaluateEmbeddings(
        ISpeakerService speaker,
        SpeakerPrototypeBank bank,
        IReadOnlyList<float[]> windowEmbeddings,
        VoiceAssistantSpeakerOptions options,
        bool isDoubleTalkContext = false)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(windowEmbeddings);
        ArgumentNullException.ThrowIfNull(options);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        ResolvePolicyAndCohort(
            speaker,
            bank,
            options,
            isDoubleTalkContext,
            out _,
            out SpeakerPurposePolicy confirm,
            out SpeakerScoringPolicy scoring,
            out SpeakerAsNormCohort cohort,
            out SpeakerAsNormBankStats bankStats);

        int matched = 0;
        int observed = 0;
        float bestScore = float.NegativeInfinity;
        for (int i = 0; i < windowEmbeddings.Count; i++)
        {
            float[] emb = windowEmbeddings[i];
            if (emb is null
                || emb.Length != bank.Centroid.Length
                || !SpeakerEmbeddingMath.IsFiniteNonZero(emb)
                || !cohort.TryComputeStats(emb, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormStats testStats))
            {
                continue;
            }

            SpeakerWindowScore score = SpeakerScoringBackend.Score(
                emb,
                in testStats,
                bank,
                bankStats,
                cohort,
                confirm.Threshold,
                confirm.IndeterminateScoreMargin,
                scoring,
                competitors: null,
                speechDurationSeconds: 1.0f,
                meanNearEndProbability: float.NaN,
                isDoubleTalkContext);
            if (!score.IsFinite)
                continue;

            observed++;
            if (score.Reported > bestScore)
                bestScore = score.Reported;
            if (score.IsMatch(confirm.Threshold))
                matched++;
        }

        int required = observed > 0 ? observed / 2 + 1 : 1;
        bool passed = observed > 0 && matched >= required;
        return new SpeakerConfirmationEvaluation(
            passed,
            float.IsFinite(bestScore) ? bestScore : float.NaN,
            confirm.Threshold,
            observed,
            matched,
            required,
            passed ? nameof(SpeakerVerificationReason.MajorityMatch) : nameof(SpeakerVerificationReason.MajorityMismatch));
    }

    public static SpeakerConfirmationEvaluation Evaluate(
        ISpeakerService speaker,
        SpeakerPrototypeBank bank,
        IReadOnlyList<float[]> speechRuns,
        VoiceAssistantSpeakerOptions options,
        bool isDoubleTalkContext = false,
        SpeakerPrototypeBank? secondaryBank = null)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(speechRuns);
        ArgumentNullException.ThrowIfNull(options);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        ResolvePolicyAndCohort(
            speaker,
            bank,
            options,
            isDoubleTalkContext,
            out IStreamSpeakerService encoder,
            out SpeakerPurposePolicy confirm,
            out SpeakerScoringPolicy scoring,
            out SpeakerAsNormCohort cohort,
            out SpeakerAsNormBankStats primaryBankStats);
        SpeakerAsNormBankStats? secondaryBankStats = null;
        if (secondaryBank is not null && !ReferenceEquals(secondaryBank, bank) && secondaryBank.IsUsable)
        {
            if (!cohort.TryComputeBankStats(secondaryBank, scoring.AsNormTopK, scoring.AsNormMinStd, out secondaryBankStats) || secondaryBankStats is null)
                throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for secondary bank against cohort '{cohort.CohortId}'.");
        }

        var qualityEvaluator = new SpeakerWindowQualityEvaluator(options.MinFrameRms, encoder.SampleRate);
        int totalSpeechSamples = 0;
        double qualityQWeightedSum = 0;
        var runEmbeddings = new List<float[]>();
        var runWeights = new List<float>();
        var runAudios = new List<ReadOnlyMemory<float>>();

        int observed = 0;
        int matched = 0;
        int rejected = 0;
        SpeakerWindowScore singleRunScore = default;
        bool hasSingleRunScore = false;

        for (int r = 0; r < speechRuns.Count; r++)
        {
            float[] run = speechRuns[r];
            if (run is null || run.Length == 0)
                continue;

            int evalLen = Math.Min(run.Length, scoring.MaxEvaluationWindowSamples);
            ReadOnlySpan<float> slice = run.AsSpan(0, evalLen);
            SpeakerWindowQuality q = qualityEvaluator.Evaluate(slice);
            if (!q.AllFinite || q.SpeechSamples < scoring.MinPooledSpeechSamples)
                continue;

            if (!TryExtractWithQuality(encoder, slice, options.MinFrameRms, out float[]? emb, out float runMeanQ))
                continue;
            if (emb is null
                || emb.Length != bank.Centroid.Length
                || !SpeakerEmbeddingMath.TryNormalizeInPlace(emb)
                || !cohort.TryComputeStats(emb, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormStats testStats))
            {
                continue;
            }

            float durationSec = q.SpeechSamples / (float)encoder.SampleRate;
            SpeakerWindowScore score = ScoreAcrossBanks(
                emb,
                in testStats,
                bank,
                primaryBankStats,
                secondaryBank,
                secondaryBankStats,
                cohort,
                confirm,
                scoring,
                durationSec,
                isDoubleTalkContext);
            if (!score.IsFinite)
                continue;

            observed++;
            totalSpeechSamples += q.SpeechSamples;
            qualityQWeightedSum += runMeanQ * q.SpeechSamples;
            if (score.IsMatch(confirm.Threshold))
                matched++;
            else if (score.IsRejected(confirm.Threshold, confirm.IndeterminateScoreMargin))
                rejected++;

            if (!hasSingleRunScore || score.Reported > singleRunScore.Reported)
            {
                hasSingleRunScore = true;
                singleRunScore = score;
            }
            runEmbeddings.Add(emb);
            runWeights.Add(Math.Max(0.1f, durationSec));
            runAudios.Add(run.AsMemory(0, evalLen));
        }

        int requiredRuns = observed > 0 ? observed / 2 + 1 : 1;
        bool hasFullScore = false;
        SpeakerWindowScore fullScore = default;
        if (runEmbeddings.Count == 1)
        {
            hasFullScore = hasSingleRunScore;
            fullScore = singleRunScore;
        }
        else if (runEmbeddings.Count >= 2)
        {
            var fused = new float[bank.Centroid.Length];
            if (SpeakerEmbeddingMath.TryWeightedNormalizedMean(runEmbeddings.ToArray(), runWeights.ToArray(), fused)
                && cohort.TryComputeStats(fused, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormStats fusedStats))
            {
                float fusedSec = Math.Min(scoring.MaxEvaluationWindowSamples, totalSpeechSamples) / (float)encoder.SampleRate;
                fullScore = ScoreAcrossBanks(
                    fused,
                    in fusedStats,
                    bank,
                    primaryBankStats,
                    secondaryBank,
                    secondaryBankStats,
                    cohort,
                    confirm,
                    scoring,
                    fusedSec,
                    isDoubleTalkContext);
                hasFullScore = fullScore.IsFinite;
            }
        }

        // Strict majority across independent runs prevents a single matching run from overriding rejected/impostor runs.
        if (observed >= 2 && (matched < requiredRuns || rejected > observed - requiredRuns))
        {
            float scoreOut = hasFullScore ? fullScore.Reported : (hasSingleRunScore ? singleRunScore.Reported : float.NaN);
            return new SpeakerConfirmationEvaluation(
                false,
                scoreOut,
                confirm.Threshold,
                observed,
                matched,
                requiredRuns,
                nameof(SpeakerVerificationReason.MajorityMismatch));
        }

        bool hasHalfSplit = false;
        SpeakerWindowScore half1Score = default;
        SpeakerWindowScore half2Score = default;
        if (hasFullScore && totalSpeechSamples >= confirm.HalfSplitMinSpeechSamples)
        {
            hasHalfSplit = TryComputeHalfSplitScores(
                encoder,
                runAudios,
                runEmbeddings,
                runWeights,
                bank,
                primaryBankStats,
                secondaryBank,
                secondaryBankStats,
                cohort,
                confirm,
                scoring,
                isDoubleTalkContext,
                out half1Score,
                out half2Score);
        }

        float meanQualityQ = totalSpeechSamples > 0 ? (float)(qualityQWeightedSum / totalSpeechSamples) : 0f;
        var decisionInput = new StreamingDecisionInput(
            isDoubleTalkContext ? SpeakerVerificationPurpose.BargeInCommand : SpeakerVerificationPurpose.SingleTalk,
            InputComplete: true,
            RingCaughtUp: true,
            HasFocusInterval: false,
            StrongUpstreamEvidence: false,
            HasRecentOwnerPrior: false,
            EffectiveSpeechSamples: totalSpeechSamples,
            TotalActiveSpeechSamples: totalSpeechSamples,
            EchoMaskedSteps: 0,
            MeanQualityQ: meanQualityQ,
            UsedLinearAec: false,
            EvidenceRange: SpeakerSampleRange.Empty,
            HasFullScore: hasFullScore,
            FullScore: fullScore,
            HasHalfSplit: hasHalfSplit,
            Half1Score: half1Score,
            Half2Score: half2Score,
            EffectiveMatchThreshold: confirm.Threshold);

        StreamingDecision decision = ProgressiveDecisionPolicy.Decide(in decisionInput, confirm, scoring);
        float reportedScore = decision.HasReportedScore ? decision.ReportedScore.Reported : (hasFullScore ? fullScore.Reported : float.NaN);
        return new SpeakerConfirmationEvaluation(
            decision.Status == SpeakerVerificationStatus.Match,
            reportedScore,
            confirm.Threshold,
            observed,
            matched,
            requiredRuns,
            decision.Reason.ToString());
    }

    private static bool TryExtractWithQuality(
        IStreamSpeakerService encoder,
        ReadOnlySpan<float> pcm,
        float minFrameRms,
        out float[]? embedding,
        out float meanQualityQ)
    {
        embedding = null;
        meanQualityQ = 0f;
        int minSamples = encoder.FrameLengthSamples + encoder.FrameShiftSamples;
        if (pcm.Length < minSamples)
            return false;

        int maxSteps = ((pcm.Length - encoder.FrameLengthSamples) / encoder.FrameShiftSamples + 1) / 2;
        if (maxSteps <= 0)
            return false;

        int dim = encoder.FrameEmbeddingDim;
        float[] h = ArrayPool<float>.Shared.Rent(checked(maxSteps * dim));
        float[] w = ArrayPool<float>.Shared.Rent(checked(maxSteps * dim));
        float[] q = ArrayPool<float>.Shared.Rent(maxSteps);
        float[] rms = ArrayPool<float>.Shared.Rent(maxSteps);
        try
        {
            using IStreamingSpeakerState state = encoder.CreateState();
            int emitted = encoder.ProcessChunk(pcm, state, h, w, q, rms);
            if (emitted <= 0)
                return false;

            double qSum = 0;
            int qCount = 0;
            for (int i = 0; i < emitted; i++)
            {
                if (float.IsFinite(rms[i]) && rms[i] >= minFrameRms && float.IsFinite(q[i]))
                {
                    qSum += q[i];
                    qCount++;
                }
            }
            if (qCount == 0)
            {
                for (int i = 0; i < emitted; i++)
                {
                    if (float.IsFinite(q[i]))
                    {
                        qSum += q[i];
                        qCount++;
                    }
                }
            }
            meanQualityQ = qCount > 0 ? (float)(qSum / qCount) : 0f;

            var emb = new float[encoder.EmbeddingSize];
            if (!StreamingIntervalPooler.PoolAndProject(encoder, h.AsSpan(0, emitted * dim), w.AsSpan(0, emitted * dim), emitted, emb))
                return false;

            embedding = emb;
            return true;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rms);
            ArrayPool<float>.Shared.Return(q);
            ArrayPool<float>.Shared.Return(w);
            ArrayPool<float>.Shared.Return(h);
        }
    }

    private static bool TryComputeHalfSplitScores(
        IStreamSpeakerService encoder,
        List<ReadOnlyMemory<float>> runAudios,
        List<float[]> runEmbeddings,
        List<float> runWeights,
        SpeakerPrototypeBank primaryBank,
        SpeakerAsNormBankStats primaryBankStats,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerAsNormBankStats? secondaryBankStats,
        SpeakerAsNormCohort cohort,
        SpeakerPurposePolicy confirm,
        SpeakerScoringPolicy scoring,
        bool isDoubleTalkContext,
        out SpeakerWindowScore half1Score,
        out SpeakerWindowScore half2Score)
    {
        half1Score = default;
        half2Score = default;
        float[]? e1 = null;
        float[]? e2 = null;
        float halfSec = 0.5f;

        if (runAudios.Count == 1)
        {
            ReadOnlySpan<float> audio = runAudios[0].Span;
            int mid = audio.Length / 2;
            int minSamples = encoder.FrameLengthSamples + encoder.FrameShiftSamples;
            if (mid < minSamples || audio.Length - mid < minSamples)
                return false;
            e1 = encoder.ExtractUtteranceEmbedding(audio.Slice(0, mid));
            e2 = encoder.ExtractUtteranceEmbedding(audio.Slice(mid));
            halfSec = mid / (float)encoder.SampleRate;
        }
        else if (runEmbeddings.Count >= 2)
        {
            int split = runEmbeddings.Count / 2;
            e1 = new float[primaryBank.Centroid.Length];
            e2 = new float[primaryBank.Centroid.Length];
            if (!SpeakerEmbeddingMath.TryWeightedNormalizedMean(
                    runEmbeddings.Take(split).ToArray(),
                    runWeights.Take(split).ToArray(),
                    e1)
                || !SpeakerEmbeddingMath.TryWeightedNormalizedMean(
                    runEmbeddings.Skip(split).ToArray(),
                    runWeights.Skip(split).ToArray(),
                    e2))
            {
                return false;
            }
            halfSec = Math.Max(0.25f, runWeights.Sum() * 0.5f);
        }

        if (e1 is null || e2 is null)
            return false;
        if (!SpeakerEmbeddingMath.TryNormalizeInPlace(e1) || !SpeakerEmbeddingMath.TryNormalizeInPlace(e2))
            return false;
        if (!cohort.TryComputeStats(e1, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormStats s1)
            || !cohort.TryComputeStats(e2, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormStats s2))
        {
            return false;
        }

        half1Score = ScoreAcrossBanks(
            e1,
            in s1,
            primaryBank,
            primaryBankStats,
            secondaryBank,
            secondaryBankStats,
            cohort,
            confirm,
            scoring,
            halfSec,
            isDoubleTalkContext);
        half2Score = ScoreAcrossBanks(
            e2,
            in s2,
            primaryBank,
            primaryBankStats,
            secondaryBank,
            secondaryBankStats,
            cohort,
            confirm,
            scoring,
            halfSec,
            isDoubleTalkContext);
        return half1Score.IsFinite && half2Score.IsFinite;
    }

    private static void ResolvePolicyAndCohort(
        ISpeakerService speaker,
        SpeakerPrototypeBank bank,
        VoiceAssistantSpeakerOptions options,
        bool isDoubleTalkContext,
        out IStreamSpeakerService encoder,
        out SpeakerPurposePolicy confirm,
        out SpeakerScoringPolicy scoring,
        out SpeakerAsNormCohort cohort,
        out SpeakerAsNormBankStats bankStats)
    {
        if (speaker is not IStreamSpeakerService streaming)
        {
            throw new NotSupportedException(
                $"SpeakerConfirmationEvaluator requires an IStreamSpeakerService implementation, got '{speaker.GetType().Name}'.");
        }

        encoder = streaming;
        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: isDoubleTalkContext, SingleTalk: !isDoubleTalkContext);
        SpeakerVerificationPolicy policy = SpeakerVerificationPolicy.Create(encoder, options, encoder.SampleRate, audioChannels: 1, purposes);
        confirm = policy.Confirmation;
        scoring = policy.Scoring;

        cohort = SpeakerAsNormCohort.LoadRequired(speaker, scoring.AsNormCohortPath);
        if (!cohort.TryComputeBankStats(bank, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormBankStats? computed) || computed is null)
            throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for enrollment bank against cohort '{cohort.CohortId}'.");
        bankStats = computed;
    }

    private static SpeakerWindowScore ScoreAcrossBanks(
        ReadOnlySpan<float> embedding,
        in SpeakerAsNormStats testStats,
        SpeakerPrototypeBank primaryBank,
        SpeakerAsNormBankStats primaryBankStats,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerAsNormBankStats? secondaryBankStats,
        SpeakerAsNormCohort cohort,
        SpeakerPurposePolicy confirm,
        SpeakerScoringPolicy scoring,
        float durationSec,
        bool isDoubleTalkContext)
    {
        SpeakerWindowScore best = SpeakerScoringBackend.Score(
            embedding,
            in testStats,
            primaryBank,
            primaryBankStats,
            cohort,
            confirm.Threshold,
            confirm.IndeterminateScoreMargin,
            scoring,
            competitors: null,
            durationSec,
            float.NaN,
            isDoubleTalkContext);

        if (secondaryBank is not null
            && secondaryBankStats is { IsValid: true }
            && !ReferenceEquals(secondaryBank, primaryBank)
            && secondaryBank.IsUsable
            && secondaryBank.Centroid.Length == embedding.Length)
        {
            SpeakerWindowScore alt = SpeakerScoringBackend.Score(
                embedding,
                in testStats,
                secondaryBank,
                secondaryBankStats,
                cohort,
                confirm.Threshold,
                confirm.IndeterminateScoreMargin,
                scoring,
                competitors: null,
                durationSec,
                float.NaN,
                isDoubleTalkContext);
            if (alt.IsFinite && (!best.IsFinite || alt.Reported > best.Reported))
                best = alt;
        }

        return best;
    }
}
