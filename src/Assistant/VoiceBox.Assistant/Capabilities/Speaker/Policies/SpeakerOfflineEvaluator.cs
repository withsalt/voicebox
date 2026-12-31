using System.Buffers;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Streaming;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;

namespace VoiceBox.Assistant.Capabilities.Speaker.Policies;

/// <summary>
/// 离线注册期声纹确认与跨用户声纹碰撞检测纯函数评估器（比特级保真）。
/// 复用与在线验证完全一致的流式编码器、真实 <c>q_t</c>、0% 重叠 H1/H2 一致性与 <see cref="SpeakerScorer"/>。
/// </summary>
internal static class SpeakerOfflineEvaluator
{
    public static float ComputeCrossSpeakerSimilarityZ(
        ISpeakerService speaker,
        SpeakerPrototypeBank candidateBank,
        SpeakerPrototypeBank peerBank,
        VoiceAssistantSpeakerOptions options,
        SpeakerTuning? tuning = null)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(candidateBank);
        ArgumentNullException.ThrowIfNull(peerBank);
        ArgumentNullException.ThrowIfNull(options);
        if (!candidateBank.IsUsable || !peerBank.IsUsable || candidateBank.Centroid.Length != peerBank.Centroid.Length)
            return float.NaN;

        SpeakerTuning effectiveTuning = tuning ?? SpeakerTuning.Default;
        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.LoadRequired(speaker, options.AsNormCohortPath);
        if (!cohort.TryComputeBankStats(candidateBank, effectiveTuning.AsNormTopK, effectiveTuning.AsNormMinStd, out SpeakerAsNormCohort.BankStats? candStats)
            || candStats is null
            || !cohort.TryComputeBankStats(peerBank, effectiveTuning.AsNormTopK, effectiveTuning.AsNormMinStd, out SpeakerAsNormCohort.BankStats? peerStats)
            || peerStats is null)
        {
            return float.NaN;
        }

        float maxZ = float.NegativeInfinity;
        void Observe(ReadOnlySpan<float> emb, SpeakerPrototypeBank targetBank, SpeakerAsNormCohort.BankStats targetStats)
        {
            if (!cohort.TryComputeStats(emb, effectiveTuning.AsNormTopK, effectiveTuning.AsNormMinStd, out SpeakerAsNormCohort.Stats probeStats))
                return;
            SpeakerScorer.AsNormScore score = SpeakerScorer.ScoreAsNorm(
                emb, targetBank, targetStats, in probeStats, isEchoDominated: false, effectiveTuning.AsNormMinStd, out _);
            if (score.IsValid && score.ConsensusZ > maxZ)
                maxZ = score.ConsensusZ;
        }

        Observe(candidateBank.Centroid, peerBank, peerStats);
        Observe(peerBank.Centroid, candidateBank, candStats);
        for (int i = 0; i < candidateBank.Prototypes.Count; i++)
            Observe(candidateBank.Prototypes[i].Embedding, peerBank, peerStats);
        for (int i = 0; i < peerBank.Prototypes.Count; i++)
            Observe(peerBank.Prototypes[i].Embedding, candidateBank, candStats);

        return float.IsFinite(maxZ) ? maxZ : float.NaN;
    }

    public static SpeakerDecisionPolicy.ConfirmationEvaluation ConfirmSpeechRuns(
        IStreamingSpeakerService encoder,
        SpeakerPrototypeBank bank,
        IReadOnlyList<float[]> speechRuns,
        VoiceAssistantSpeakerOptions options,
        bool isDoubleTalkContext = false,
        SpeakerPrototypeBank? secondaryBank = null,
        SpeakerTuning? tuning = null)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(speechRuns);
        ArgumentNullException.ThrowIfNull(options);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        SpeakerTuning effectiveTuning = tuning ?? SpeakerTuning.Default;
        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: isDoubleTalkContext, SingleTalk: !isDoubleTalkContext);
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(encoder, options, encoder.SampleRate, audioChannels: 1, purposes, tuning: effectiveTuning);
        SpeakerDecisionPolicy.PurposePolicy confirm = isDoubleTalkContext ? policy.BargeInConfirmation : policy.SingleTalkConfirmation;
        SpeakerDecisionPolicy.ScoringPolicy scoring = policy.Scoring;

        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.LoadRequired(encoder, scoring.AsNormCohortPath);
        if (!cohort.TryComputeBankStats(bank, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormCohort.BankStats? primaryStats)
            || primaryStats is null)
        {
            throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for enrollment bank against cohort '{cohort.CohortId}'.");
        }

        SpeakerAsNormCohort.BankStats? secondaryStats = null;
        if (secondaryBank is not null && !ReferenceEquals(secondaryBank, bank) && secondaryBank.IsUsable)
        {
            if (!cohort.TryComputeBankStats(secondaryBank, scoring.AsNormTopK, scoring.AsNormMinStd, out secondaryStats) || secondaryStats is null)
                throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for secondary bank against cohort '{cohort.CohortId}'.");
        }

        var qualityEvaluator = new SpeakerWindowQualityEvaluator(SpeakerDecisionPolicy.MinFrameRmsValue, encoder.SampleRate);
        int totalSpeechSamples = 0, observed = 0, matched = 0, rejected = 0;
        double qualityQWeightedSum = 0;
        var runEmbeddings = new List<float[]>();
        var runWeights = new List<float>();
        var runAudios = new List<ReadOnlyMemory<float>>();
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

            if (!TryExtractWithQuality(encoder, slice, SpeakerDecisionPolicy.MinFrameRmsValue, out float[]? emb, out float runMeanQ))
                continue;
            if (emb is null || emb.Length != bank.Centroid.Length || !SpeakerEmbeddingMath.TryNormalizeInPlace(emb)
                || !cohort.TryComputeStats(emb, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats testStats))
            {
                continue;
            }

            float durationSec = q.SpeechSamples / (float)encoder.SampleRate;
            SpeakerWindowScore score = SpeakerScorer.ScoreAcrossBanks(
                emb,
                in testStats,
                bank,
                primaryStats,
                secondaryBank,
                secondaryStats,
                cohort,
                confirm.Threshold,
                confirm.Threshold,
                confirm.IndeterminateScoreMargin,
                scoring,
                competitors: null,
                durationSec,
                float.NaN,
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
                && cohort.TryComputeStats(fused, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats fusedStats))
            {
                float fusedSec = Math.Min(scoring.MaxEvaluationWindowSamples, totalSpeechSamples) / (float)encoder.SampleRate;
                fullScore = SpeakerScorer.ScoreAcrossBanks(
                    fused,
                    in fusedStats,
                    bank,
                    primaryStats,
                    secondaryBank,
                    secondaryStats,
                    cohort,
                    confirm.Threshold,
                    confirm.Threshold,
                    confirm.IndeterminateScoreMargin,
                    scoring,
                    competitors: null,
                    fusedSec,
                    float.NaN,
                    isDoubleTalkContext);
                hasFullScore = fullScore.IsFinite;
            }
        }

        if (observed >= 2 && (matched < requiredRuns || rejected > observed - requiredRuns))
        {
            float scoreOut = hasFullScore ? fullScore.Reported : (hasSingleRunScore ? singleRunScore.Reported : float.NaN);
            return new SpeakerDecisionPolicy.ConfirmationEvaluation(
                false,
                scoreOut,
                confirm.Threshold,
                observed,
                matched,
                requiredRuns,
                nameof(SpeakerVerificationReason.MajorityMismatch));
        }

        SpeakerWindowScore half1Score = default;
        SpeakerWindowScore half2Score = default;
        bool hasHalfSplit = hasFullScore
            && totalSpeechSamples >= confirm.HalfSplitMinSpeechSamples
            && TryComputeHalfSplit(
                encoder,
                runAudios,
                runEmbeddings,
                runWeights,
                bank,
                primaryStats,
                secondaryBank,
                secondaryStats,
                cohort,
                confirm,
                scoring,
                isDoubleTalkContext,
                out half1Score,
                out half2Score);

        float meanQualityQ = totalSpeechSamples > 0 ? (float)(qualityQWeightedSum / totalSpeechSamples) : 0f;
        var input = new SpeakerDecisionPolicy.DecisionInput(
            isDoubleTalkContext ? SpeakerVerificationPurpose.BargeInCommand : SpeakerVerificationPurpose.SingleTalk,
            InputComplete: true,
            RingCaughtUp: true,
            HasFocusInterval: false,
            StrongUpstreamEvidence: false,
            HasRecentSpeakerPrior: false,
            EffectiveSpeechSamples: totalSpeechSamples,
            TotalActiveSpeechSamples: totalSpeechSamples,
            EchoMaskedSteps: 0,
            MeanQualityQ: meanQualityQ,
            HasEvidenceRange: false,
            EvidenceStartSample: 0,
            EvidenceEndSampleExclusive: 0,
            HasFullScore: hasFullScore,
            FullScore: fullScore,
            HasHalfSplit: hasHalfSplit,
            Half1Score: half1Score,
            Half2Score: half2Score,
            EffectiveMatchThreshold: confirm.Threshold);

        SpeakerDecisionEngine.DecideCore(
            in input,
            confirm,
            scoring,
            out SpeakerVerificationStatus status,
            out SpeakerVerificationReason reason,
            out _,
            out _,
            out _,
            out bool hasReported);
        float reportedScore = hasReported ? fullScore.Reported : float.NaN;
        return new SpeakerDecisionPolicy.ConfirmationEvaluation(
            status == SpeakerVerificationStatus.Match,
            reportedScore,
            confirm.Threshold,
            observed,
            matched,
            requiredRuns,
            reason.ToString());
    }

    private static bool TryExtractWithQuality(
        IStreamingSpeakerService encoder,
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

        int dim = encoder.FrameEmbeddingDimension;
        float[] h = ArrayPool<float>.Shared.Rent(checked(maxSteps * dim));
        float[] w = ArrayPool<float>.Shared.Rent(checked(maxSteps * dim));
        float[] q = ArrayPool<float>.Shared.Rent(maxSteps);
        float[] rms = ArrayPool<float>.Shared.Rent(maxSteps);
        try
        {
            using IStreamingSpeakerState state = encoder.CreateState();
            int emitted = encoder.ProcessChunk(pcm, state, new StreamingSpeakerChunkOutput(h, w, q, rms));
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

            var emb = new float[encoder.EmbeddingDimension];
            if (!SpeakerIntervalPooler.PoolAndProject(encoder, h.AsSpan(0, emitted * dim), w.AsSpan(0, emitted * dim), emitted, emb))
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

    private static bool TryComputeHalfSplit(
        IStreamingSpeakerService encoder,
        List<ReadOnlyMemory<float>> runAudios,
        List<float[]> runEmbeddings,
        List<float> runWeights,
        SpeakerPrototypeBank primaryBank,
        SpeakerAsNormCohort.BankStats primaryStats,
        SpeakerPrototypeBank? secondaryBank,
        SpeakerAsNormCohort.BankStats? secondaryStats,
        SpeakerAsNormCohort cohort,
        SpeakerDecisionPolicy.PurposePolicy confirm,
        SpeakerDecisionPolicy.ScoringPolicy scoring,
        bool isDoubleTalkContext,
        out SpeakerWindowScore half1Score,
        out SpeakerWindowScore half2Score)
    {
        half1Score = default;
        half2Score = default;
        float[]? e1 = null, e2 = null;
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
            if (!SpeakerEmbeddingMath.TryWeightedNormalizedMean(runEmbeddings.Take(split).ToArray(), runWeights.Take(split).ToArray(), e1)
                || !SpeakerEmbeddingMath.TryWeightedNormalizedMean(runEmbeddings.Skip(split).ToArray(), runWeights.Skip(split).ToArray(), e2))
            {
                return false;
            }

            halfSec = Math.Max(0.25f, runWeights.Sum() * 0.5f);
        }

        if (e1 is null || e2 is null || !SpeakerEmbeddingMath.TryNormalizeInPlace(e1) || !SpeakerEmbeddingMath.TryNormalizeInPlace(e2))
            return false;
        if (!cohort.TryComputeStats(e1, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats s1)
            || !cohort.TryComputeStats(e2, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormCohort.Stats s2))
        {
            return false;
        }

        half1Score = SpeakerScorer.ScoreAcrossBanks(
            e1,
            in s1,
            primaryBank,
            primaryStats,
            secondaryBank,
            secondaryStats,
            cohort,
            confirm.Threshold,
            confirm.Threshold,
            confirm.IndeterminateScoreMargin,
            scoring,
            competitors: null,
            halfSec,
            float.NaN,
            isDoubleTalkContext);
        half2Score = SpeakerScorer.ScoreAcrossBanks(
            e2,
            in s2,
            primaryBank,
            primaryStats,
            secondaryBank,
            secondaryStats,
            cohort,
            confirm.Threshold,
            confirm.Threshold,
            confirm.IndeterminateScoreMargin,
            scoring,
            competitors: null,
            halfSec,
            float.NaN,
            isDoubleTalkContext);
        return half1Score.IsFinite && half2Score.IsFinite;
    }
}