using System.Buffers;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Streaming;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Unified runtime speaker verification policy, stateless progressive streaming decision engine
/// (Path A 300-400ms early exit, Path B >=500ms confirmation with fail-closed 0%-overlap H1/H2
/// consistency, Path C short-evidence KWS/prior acceleration, Path D early/deferred rejection),
/// and offline enrollment confirmation evaluator.
/// </summary>
internal sealed class SpeakerDecisionPolicy
{
    internal const float DefaultHighConfidenceMargin = 0.80f;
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
        => (
            thresholds.Wakeup ?? VoiceAssistantSpeakerOptions.DefaultThreshold,
            thresholds.BargeIn ?? VoiceAssistantSpeakerOptions.DefaultThreshold,
            thresholds.SingleTalk ?? VoiceAssistantSpeakerOptions.DefaultThreshold);

    public static void ValidatePublicThresholds(VoiceAssistantSpeakerThresholds thresholds, string parameterName)
    {
        (float wakeup, float bargeIn, float singleTalk) = ResolveThresholds(thresholds);
        ValidateSpeakerThresholdArgument(wakeup, "Speaker.Thresholds.Wakeup", parameterName);
        ValidateSpeakerThresholdArgument(bargeIn, "Speaker.Thresholds.BargeIn", parameterName);
        ValidateSpeakerThresholdArgument(singleTalk, "Speaker.Thresholds.SingleTalk", parameterName);
    }

    public static void ValidateThresholds(VoiceAssistantSpeakerThresholds thresholds, float? explicitHighConfidenceThreshold, string parameterName)
    {
        (float wakeup, float bargeIn, float singleTalk) = ResolveThresholds(thresholds);
        ValidateSpeakerThresholdArgument(wakeup, "Speaker.Thresholds.Wakeup", parameterName);
        ValidateSpeakerThresholdArgument(bargeIn, "Speaker.Thresholds.BargeIn", parameterName);
        ValidateSpeakerThresholdArgument(singleTalk, "Speaker.Thresholds.SingleTalk", parameterName);

        if (explicitHighConfidenceThreshold is { } high)
        {
            float maxThreshold = Math.Max(wakeup, Math.Max(bargeIn, singleTalk));
            if (!float.IsFinite(high) || high is < -5f or > 20f || high <= maxThreshold)
            {
                throw new ArgumentException(
                    "Speaker high-confidence threshold must be finite, within [-5, 20], and greater than all thresholds.",
                    parameterName);
            }
        }
        else
        {
            ValidateImplicitHighConfidenceArgument(wakeup, "Wakeup", parameterName);
            ValidateImplicitHighConfidenceArgument(bargeIn, "BargeIn", parameterName);
            ValidateImplicitHighConfidenceArgument(singleTalk, "SingleTalk", parameterName);
        }
    }

    private static void ValidateSpeakerThresholdArgument(float threshold, string name, string parameterName)
    {
        if (!float.IsFinite(threshold) || threshold is < -5f or > 20f)
            throw new ArgumentException($"{name} must be finite and within [-5, 20].", parameterName);
    }

    private static void ValidateImplicitHighConfidenceArgument(float threshold, string name, string parameterName)
    {
        float high = threshold + DefaultHighConfidenceMargin;
        if (!float.IsFinite(high) || high is < -5f or > 20f || high <= threshold)
        {
            throw new ArgumentException(
                $"Speaker {name} high-confidence threshold must be finite, within [-5, 20], and greater than threshold.",
                parameterName);
        }
    }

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
            retentionSamples,
            MinFrameRmsValue,
            effective,
            wakeupConfirmation,
            bargeInConfirmation,
            singleTalkConfirmation,
            scoring);
    }

    public static SpeakerVerificationResult Decide(
        in SpeakerEvidenceQuery query,
        in DecisionInput input,
        PurposePolicy policy,
        ScoringPolicy scoring,
        long requiredEndSample,
        long pendingStartSample,
        long pendingEndSample,
        out long priorEvidenceEnd)
    {
        ArgumentNullException.ThrowIfNull(policy);
        ArgumentNullException.ThrowIfNull(scoring);
        priorEvidenceEnd = 0;

        DecideCore(in input, policy, scoring, out SpeakerVerificationStatus status, out SpeakerVerificationReason reason, out bool highConf, out bool usedStrong, out bool usedPrior, out bool hasScore);

        SpeakerWindowScore s = input.FullScore;
        long evStart = input.HasEvidenceRange ? input.EvidenceStartSample : query.CandidateStartSample;
        long evEnd = input.HasEvidenceRange ? input.EvidenceEndSampleExclusive : query.CandidateEndSampleExclusive;
        if (status == SpeakerVerificationStatus.Match)
            priorEvidenceEnd = evEnd;

        return new SpeakerVerificationResult(
            status,
            hasScore ? s.Reported : 0f,
            policy.Threshold,
            query.StreamEpoch,
            evStart,
            evEnd,
            reason,
            ObservedWindows: input.HasFullScore ? 1 : 0,
            MatchedWindows: status == SpeakerVerificationStatus.Match ? 1 : 0,
            RequiredMatches: 1,
            HighConfidenceMatch: status == SpeakerVerificationStatus.Match && highConf,
            AmbiguousWindows: status == SpeakerVerificationStatus.InsufficientEvidence
                && reason is SpeakerVerificationReason.AmbiguousEvidence or SpeakerVerificationReason.AmbiguousSpeakerConflict ? 1 : 0,
            RejectedWindows: status == SpeakerVerificationStatus.Mismatch ? 1 : 0,
            UsedStrongUpstreamEvidence: status == SpeakerVerificationStatus.Match && usedStrong,
            UsedRecentSpeakerPrior: status == SpeakerVerificationStatus.Match && usedPrior,
            RequiredEvidenceEndSampleExclusive: requiredEndSample,
            CentroidScore: hasScore ? s.CentroidScore : 0f,
            BestPrototypeScore: hasScore ? s.BestPrototypeScore : 0f,
            Top2MeanScore: hasScore ? s.Top2MeanScore : 0f,
            CandidateId: query.CandidateId,
            PendingWindowStartSample: status == SpeakerVerificationStatus.Pending ? pendingStartSample : -1,
            PendingWindowEndSampleExclusive: status == SpeakerVerificationStatus.Pending ? pendingEndSample : -1,
            LogLikelihoodRatio: hasScore ? s.LogLikelihoodRatio : 0f,
            CompetitorScore: hasScore ? s.CompetitorScore : float.NaN,
            OrthogonalOwnerScore: hasScore ? s.OrthogonalOwnerScore : float.NaN,
            RawCosineScore: hasScore ? s.RawCosineScore : float.NaN,
            MatchedUserId: status == SpeakerVerificationStatus.Match ? input.Top1UserId : null,
            RunnerUpUserId: input.HasRunnerUp ? input.RunnerUpUserId : null,
            RunnerUpScore: input.HasRunnerUp ? input.RunnerUpScore : float.NaN,
            MarginZ: input.HasRunnerUp ? input.MarginZ : float.NaN);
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

    /// <summary>
    /// 计算两个用户原型库之间的对称交叉 AS-Norm Z-score（取双向最高分），用于注册新用户时的跨用户声纹碰撞检测。
    /// </summary>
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

    /// <summary>
    /// Offline enrollment confirmation using the exact streaming encoder, real <c>q_t</c>,
    /// 0%-overlap H1/H2 consistency, and <see cref="SpeakerScorer"/> with zero prior.
    /// </summary>
    public static ConfirmationEvaluation ConfirmSpeechRuns(
        ISpeakerService speaker,
        SpeakerPrototypeBank bank,
        IReadOnlyList<float[]> speechRuns,
        VoiceAssistantSpeakerOptions options,
        bool isDoubleTalkContext = false,
        SpeakerPrototypeBank? secondaryBank = null,
        SpeakerTuning? tuning = null)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        ArgumentNullException.ThrowIfNull(bank);
        ArgumentNullException.ThrowIfNull(speechRuns);
        ArgumentNullException.ThrowIfNull(options);
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");
        if (speaker is not IStreamingSpeakerService encoder)
            throw new NotSupportedException($"Enrollment confirmation requires an IStreamingSpeakerService implementation, got '{speaker.GetType().Name}'.");

        SpeakerTuning effectiveTuning = tuning ?? SpeakerTuning.Default;
        var purposes = new SpeakerPurposeSet(Wakeup: false, BargeInCommand: isDoubleTalkContext, SingleTalk: !isDoubleTalkContext);
        SpeakerDecisionPolicy policy = Create(encoder, options, encoder.SampleRate, audioChannels: 1, purposes, tuning: effectiveTuning);
        PurposePolicy confirm = isDoubleTalkContext ? policy.BargeInConfirmation : policy.SingleTalkConfirmation;
        ScoringPolicy scoring = policy.Scoring;

        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.LoadRequired(speaker, scoring.AsNormCohortPath);
        if (!cohort.TryComputeBankStats(bank, scoring.AsNormTopK, scoring.AsNormMinStd, out SpeakerAsNormCohort.BankStats? primaryStats) || primaryStats is null)
            throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for enrollment bank against cohort '{cohort.CohortId}'.");

        SpeakerAsNormCohort.BankStats? secondaryStats = null;
        if (secondaryBank is not null && !ReferenceEquals(secondaryBank, bank) && secondaryBank.IsUsable)
        {
            if (!cohort.TryComputeBankStats(secondaryBank, scoring.AsNormTopK, scoring.AsNormMinStd, out secondaryStats) || secondaryStats is null)
                throw new InvalidOperationException($"Failed to compute AS-Norm cohort statistics for secondary bank against cohort '{cohort.CohortId}'.");
        }

        var qualityEvaluator = new SpeakerWindowQualityEvaluator(MinFrameRmsValue, encoder.SampleRate);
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

            if (!TryExtractWithQuality(encoder, slice, MinFrameRmsValue, out float[]? emb, out float runMeanQ))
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
            return new ConfirmationEvaluation(false, scoreOut, confirm.Threshold, observed, matched, requiredRuns, nameof(SpeakerVerificationReason.MajorityMismatch));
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
        var input = new DecisionInput(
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

        DecideCore(in input, confirm, scoring, out SpeakerVerificationStatus status, out SpeakerVerificationReason reason, out _, out _, out _, out bool hasReported);
        float reportedScore = hasReported ? fullScore.Reported : float.NaN;
        return new ConfirmationEvaluation(status == SpeakerVerificationStatus.Match, reportedScore, confirm.Threshold, observed, matched, requiredRuns, reason.ToString());
    }

    internal static void DecideCore(
        in DecisionInput input,
        PurposePolicy policy,
        ScoringPolicy scoring,
        out SpeakerVerificationStatus status,
        out SpeakerVerificationReason reason,
        out bool highConfidence,
        out bool usedStrongUpstream,
        out bool usedRecentSpeakerPrior,
        out bool hasReportedScore)
    {
        highConfidence = false;
        usedStrongUpstream = false;
        usedRecentSpeakerPrior = false;
        hasReportedScore = input.HasFullScore;

        SpeakerWindowScore full = input.FullScore;
        SpeakerWindowScore h1 = input.Half1Score;
        SpeakerWindowScore h2 = input.Half2Score;

        float effBase = Math.Max(policy.Threshold, input.EffectiveMatchThreshold);
        float effHc = Math.Max(policy.HighConfidenceThreshold, effBase);
        float halfFloor = input.EffectiveMatchThreshold - policy.HalfSplitFloorMarginZ;
        bool marginOk = !input.HasRunnerUp || (float.IsFinite(input.MarginZ) && input.MarginZ >= policy.CompetitorMargin);
        bool highConfidenceMarginOk = !input.HasRunnerUp || (float.IsFinite(input.MarginZ) && input.MarginZ >= policy.HighConfidenceCompetitorMargin);
        bool bothHalvesFinite = input.HasHalfSplit && h1.IsFinite && h2.IsFinite;
        bool halvesSameSpeaker = string.IsNullOrEmpty(input.Top1UserId)
            || (string.Equals(input.Half1UserId, input.Top1UserId, StringComparison.Ordinal)
                && string.Equals(input.Half2UserId, input.Top1UserId, StringComparison.Ordinal));
        bool halvesClean = bothHalvesFinite
            && halvesSameSpeaker
            && !h1.IsEchoDominated
            && !h2.IsEchoDominated
            && Math.Min(h1.Reported, h2.Reported) >= halfFloor;
        bool h2SameSpeaker = string.IsNullOrEmpty(input.Top1UserId) || string.Equals(input.Half2UserId, input.Top1UserId, StringComparison.Ordinal);
        bool h2MarginOk = !input.HasRunnerUp || (float.IsFinite(input.Half2MarginZ) && input.Half2MarginZ >= policy.CompetitorMargin);
        bool bargeInSecondHalfRescue = input.HasHalfSplit
            && input.Purpose == SpeakerVerificationPurpose.BargeInCommand
            && h2SameSpeaker && h2MarginOk
            && h2.IsFinite && !h2.IsEchoDominated && h2.IsHighConfidence(effBase, effHc);
        bool enforceHalfSplit = input.Purpose != SpeakerVerificationPurpose.Wakeup && input.EffectiveSpeechSamples >= policy.HalfSplitMinSpeechSamples;
        bool halfSplitPassed = !enforceHalfSplit || halvesClean || bargeInSecondHalfRescue;
        bool qualityFinite = float.IsFinite(input.MeanQualityQ);

        // Path A: 300-400ms duration-adaptive high-confidence early exit (requires strong Top-1 vs Top-2 margin).
        if (input.HasFullScore && !full.IsEchoDominated
            && highConfidenceMarginOk
            && input.EffectiveSpeechSamples >= policy.EarlyExitMinSpeechSamples
            && input.EffectiveSpeechSamples < policy.MinimumSpeechSamples)
        {
            float frac = ShortnessFraction(input.EffectiveSpeechSamples, policy.EarlyExitMinSpeechSamples, policy.MinimumSpeechSamples);
            float earlyHcThreshold = Math.Max(effHc, policy.HighConfidenceThreshold + policy.EarlyExitShortDurationMarginZ * frac);
            bool qualityOk = qualityFinite && input.MeanQualityQ >= policy.EarlyExitMinQualityQ;
            bool rawCosOk = float.IsFinite(full.RawCosineScore) && full.RawCosineScore >= policy.EarlyExitMinRawCosine;
            if (qualityOk && rawCosOk && full.IsHighConfidence(effBase, earlyHcThreshold))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.HighConfidenceMatch;
                highConfidence = true;
                return;
            }
        }

        // Path B: Regular & high-confidence confirmation (>= MinimumSpeechSamples) with Top-1/Top-2 margin & H1/H2 consistency.
        if (input.HasFullScore && !full.IsEchoDominated && marginOk && input.EffectiveSpeechSamples >= policy.MinimumSpeechSamples && halfSplitPassed)
        {
            if (highConfidenceMarginOk && full.IsHighConfidence(effBase, effHc))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.HighConfidenceMatch;
                highConfidence = true;
                return;
            }
            if (full.IsMatch(input.EffectiveMatchThreshold))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.MajorityMatch;
                return;
            }
        }

        // Path C: Strong upstream (KWS) or recent-speaker-prior acceleration strictly on short evidence (< MinimumSpeechSamples).
        bool strongUpstream = policy.AllowStrongUpstreamOneVote && input.StrongUpstreamEvidence;
        if ((strongUpstream || input.HasRecentSpeakerPrior)
            && input.HasFullScore && !full.IsEchoDominated && marginOk
            && input.EffectiveSpeechSamples < policy.MinimumSpeechSamples
            && halfSplitPassed && qualityFinite)
        {
            if (strongUpstream
                && input.EffectiveSpeechSamples >= scoring.MinPooledSpeechSamples
                && input.MeanQualityQ >= policy.EarlyExitMinQualityQ * 0.80f
                && full.IsMatch(input.EffectiveMatchThreshold))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.StrongUpstreamMatch;
                usedStrongUpstream = true;
                return;
            }

            if (input.HasRecentSpeakerPrior && !strongUpstream
                && input.EffectiveSpeechSamples >= policy.EarlyExitMinSpeechSamples
                && input.MeanQualityQ >= policy.EarlyExitMinQualityQ * 0.90f
                && float.IsFinite(full.RawCosineScore) && full.RawCosineScore >= policy.EarlyExitMinRawCosine
                && full.IsMatch(policy.Threshold))
            {
                status = SpeakerVerificationStatus.Match;
                reason = SpeakerVerificationReason.RecentSpeakerPriorMatch;
                usedRecentSpeakerPrior = true;
                return;
            }
        }

        // Path D1: Streaming lane still catching up to the candidate's received PCM.
        if (!input.RingCaughtUp)
        {
            status = SpeakerVerificationStatus.Pending;
            reason = SpeakerVerificationReason.WaitingForInference;
            return;
        }

        // Path D2: Input still open (barge-in may early-reject clear impostor/echo; single-talk defers rejection).
        if (!input.InputComplete)
        {
            if (input.Purpose == SpeakerVerificationPurpose.BargeInCommand && input.HasFullScore)
            {
                int echoEarlyRejectMin = Math.Max(policy.MinimumSpeechSamples, policy.HalfSplitMinSpeechSamples);
                if (full.IsEchoDominated && input.EffectiveSpeechSamples >= echoEarlyRejectMin)
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.EchoDominatedMismatch;
                    return;
                }
                int earlyRejectMin = Math.Max(policy.HalfSplitMinSpeechSamples, policy.EarlyRejectMinSpeechSamples);
                if (full.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin) && input.EffectiveSpeechSamples >= earlyRejectMin)
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.MajorityMismatch;
                    return;
                }
            }

            status = SpeakerVerificationStatus.Pending;
            reason = input.EffectiveSpeechSamples >= policy.MinimumSpeechSamples
                ? SpeakerVerificationReason.WaitingForEvidence
                : SpeakerVerificationReason.CollectingCandidate;
            return;
        }

        // Path D3: Input complete and streaming lane caught up -> final verdict.
        if (input.HasFullScore)
        {
            if (full.IsEchoDominated)
            {
                status = SpeakerVerificationStatus.Mismatch;
                reason = SpeakerVerificationReason.EchoDominatedMismatch;
                return;
            }

            if (input.EffectiveSpeechSamples < policy.MinimumSpeechSamples)
            {
                bool focusShortMatch = input.HasFocusInterval
                    && input.EffectiveSpeechSamples >= scoring.MinPooledSpeechSamples
                    && full.IsMatch(input.EffectiveMatchThreshold);
                float frac = ShortnessFraction(input.EffectiveSpeechSamples, scoring.MinPooledSpeechSamples, policy.MinimumSpeechSamples);
                float shortFinalThreshold = input.EffectiveMatchThreshold + 0.70f * policy.EarlyExitShortDurationMarginZ * frac;
                float minShortQ = input.EffectiveSpeechSamples >= policy.EarlyExitMinSpeechSamples
                    ? policy.EarlyExitMinQualityQ * 0.80f
                    : policy.EarlyExitMinQualityQ * 0.75f;
                bool commandShortMatch = !input.HasFocusInterval
                    && input.EffectiveSpeechSamples >= scoring.MinPooledSpeechSamples
                    && qualityFinite && input.MeanQualityQ >= minShortQ
                    && float.IsFinite(full.RawCosineScore) && full.RawCosineScore >= policy.EarlyExitMinRawCosine
                    && full.IsMatch(shortFinalThreshold);
                if ((focusShortMatch || commandShortMatch) && marginOk)
                {
                    status = SpeakerVerificationStatus.Match;
                    reason = SpeakerVerificationReason.CompactedUtteranceMatch;
                    return;
                }

                if ((focusShortMatch || commandShortMatch) && !marginOk)
                {
                    status = SpeakerVerificationStatus.InsufficientEvidence;
                    reason = SpeakerVerificationReason.AmbiguousSpeakerConflict;
                    return;
                }

                if (full.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin))
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.MajorityMismatch;
                    return;
                }

                status = SpeakerVerificationStatus.InsufficientEvidence;
                reason = SpeakerVerificationReason.InsufficientSpeech;
                return;
            }

            if (enforceHalfSplit && bothHalvesFinite && !halvesSameSpeaker && h1.IsMatch(policy.Threshold) && h2.IsMatch(policy.Threshold))
            {
                status = SpeakerVerificationStatus.InsufficientEvidence;
                reason = SpeakerVerificationReason.AmbiguousSpeakerConflict;
                return;
            }

            if (full.IsRejected(policy.Threshold, policy.IndeterminateScoreMargin))
            {
                status = SpeakerVerificationStatus.Mismatch;
                reason = SpeakerVerificationReason.MajorityMismatch;
                return;
            }

            if (!marginOk && full.IsMatch(input.EffectiveMatchThreshold))
            {
                status = SpeakerVerificationStatus.InsufficientEvidence;
                reason = SpeakerVerificationReason.AmbiguousSpeakerConflict;
                return;
            }

            if (enforceHalfSplit && !halfSplitPassed)
            {
                if (bothHalvesFinite && !halvesSameSpeaker)
                {
                    status = SpeakerVerificationStatus.InsufficientEvidence;
                    reason = SpeakerVerificationReason.AmbiguousSpeakerConflict;
                    return;
                }
                if (bothHalvesFinite && (h1.IsEchoDominated || h2.IsEchoDominated))
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.EchoDominatedMismatch;
                    return;
                }
                float rejectFloor = policy.Threshold - policy.IndeterminateScoreMargin - policy.HalfSplitFloorMarginZ;
                if (bothHalvesFinite && Math.Min(h1.Reported, h2.Reported) < rejectFloor)
                {
                    status = SpeakerVerificationStatus.Mismatch;
                    reason = SpeakerVerificationReason.MajorityMismatch;
                    return;
                }
            }

            status = SpeakerVerificationStatus.InsufficientEvidence;
            reason = SpeakerVerificationReason.AmbiguousEvidence;
            return;
        }

        hasReportedScore = false;
        if (input.EchoMaskedSteps > 0 && input.TotalActiveSpeechSamples >= scoring.MinPooledSpeechSamples)
        {
            status = SpeakerVerificationStatus.Mismatch;
            reason = SpeakerVerificationReason.EchoDominatedMismatch;
            return;
        }

        status = SpeakerVerificationStatus.InsufficientEvidence;
        reason = SpeakerVerificationReason.InsufficientSpeech;
    }

    private static bool TryExtractWithQuality(IStreamingSpeakerService encoder, ReadOnlySpan<float> pcm, float minFrameRms, out float[]? embedding, out float meanQualityQ)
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
        PurposePolicy confirm,
        ScoringPolicy scoring,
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

    private static void ValidatePurposeThreshold(float threshold, string name)
    {
        if (!float.IsFinite(threshold) || threshold is < -5f or > 20f)
            throw new InvalidOperationException($"Speaker {name} AS-Norm Z-score threshold {threshold} must be within [-5, 20].");
    }

    private static float ShortnessFraction(int effectiveSamples, int earlyMinSamples, int fullMinSamples)
    {
        int span = fullMinSamples - earlyMinSamples;
        return span > 0 ? Math.Clamp((fullMinSamples - effectiveSamples) / (float)span, 0f, 1f) : 0f;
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
