using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Immutable runtime speaker verification policy for true causal streaming encoders:
/// encoder geometry, effective enabled purposes, and shared confirmation &amp; scoring policies.
/// </summary>
internal sealed class SpeakerVerificationPolicy
{
    private SpeakerVerificationPolicy(
        int sampleRate,
        int chunkSamples,
        int playbackChunkSamples,
        int stepSamples,
        int frameLengthSamples,
        int frameShiftSamples,
        long retentionSamples,
        float minFrameRms,
        SpeakerPurposeSet effectivePurposes,
        SpeakerPurposePolicy confirmation,
        SpeakerPurposePolicy wakeupConfirmation,
        SpeakerPurposePolicy bargeInConfirmation,
        SpeakerPurposePolicy singleTalkConfirmation,
        SpeakerScoringPolicy scoring)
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
        Confirmation = confirmation;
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
    public long RetentionSamples { get; }
    public float MinFrameRms { get; }
    public SpeakerPurposeSet EffectivePurposes { get; }
    public SpeakerPurposePolicy Confirmation { get; }
    public SpeakerPurposePolicy WakeupConfirmation { get; }
    public SpeakerPurposePolicy BargeInConfirmation { get; }
    public SpeakerPurposePolicy SingleTalkConfirmation { get; }
    public SpeakerScoringPolicy Scoring { get; }

    public SpeakerPurposePolicy GetConfirmation(SpeakerVerificationPurpose purpose)
        => purpose switch
        {
            SpeakerVerificationPurpose.Wakeup => WakeupConfirmation,
            SpeakerVerificationPurpose.BargeInCommand => BargeInConfirmation,
            SpeakerVerificationPurpose.SingleTalk => SingleTalkConfirmation,
            _ => throw new ArgumentOutOfRangeException(nameof(purpose), purpose, null),
        };

    /// <summary>Total input samples spanned by one 20ms step (<c>FrameShiftSamples + FrameLengthSamples</c>, e.g., 560).</summary>
    public int StepSupportSamples => FrameShiftSamples + FrameLengthSamples;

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

    public static SpeakerVerificationPolicy Create(
        IStreamSpeakerService encoder,
        VoiceAssistantSpeakerOptions options,
        int audioSampleRate,
        int audioChannels,
        SpeakerPurposeSet effective,
        int wakeupPreRollMs = 0)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        ArgumentNullException.ThrowIfNull(options);
        if (encoder.SampleRate <= 0 || audioSampleRate != encoder.SampleRate || audioChannels != 1)
        {
            throw new InvalidOperationException(
                $"Speaker identity input must be mono and match the encoder: audio={audioSampleRate}Hz/{audioChannels}ch, encoder={encoder.SampleRate}Hz/1ch.");
        }
        if (!float.IsFinite(options.MinFrameRms) || options.MinFrameRms < 0f)
            throw new InvalidOperationException("Speaker.MinFrameRms must be finite and non-negative.");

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

        int effectiveRetentionMs = checked(options.AudioRetentionMs + (effective.Wakeup ? Math.Max(0, wakeupPreRollMs) : 0) + 500);
        long retentionSamples = MillisecondsToSamples(encoder.SampleRate, effectiveRetentionMs);

        SpeakerConfirmationOptions confirmOptions = options.Confirmation ?? throw new InvalidOperationException("Speaker.Confirmation must not be null.");
        if (confirmOptions.MinimumSpeechMs is < 240 or > 60000)
            throw new InvalidOperationException("Speaker.Confirmation.MinimumSpeechMs must be within [240, 60000].");
        if (confirmOptions.EarlyExitMinSpeechMs is < 240 or > 60000 || confirmOptions.EarlyExitMinSpeechMs > confirmOptions.MinimumSpeechMs)
            throw new InvalidOperationException("Speaker.Confirmation.EarlyExitMinSpeechMs must be within [240, MinimumSpeechMs].");
        if (confirmOptions.HalfSplitMinSpeechMs is < 480 or > 60000 || confirmOptions.HalfSplitMinSpeechMs < confirmOptions.MinimumSpeechMs)
            throw new InvalidOperationException("Speaker.Confirmation.HalfSplitMinSpeechMs must be within [MinimumSpeechMs, 60000].");
        if (!float.IsFinite(confirmOptions.IndeterminateScoreMargin) || confirmOptions.IndeterminateScoreMargin is < 0f or > 10f)
            throw new InvalidOperationException("Speaker.Confirmation.IndeterminateScoreMargin must be finite and within [0, 10].");
        if (!float.IsFinite(confirmOptions.EarlyExitMinQualityQ) || confirmOptions.EarlyExitMinQualityQ is < 0f or > 1f)
            throw new InvalidOperationException("Speaker.Confirmation.EarlyExitMinQualityQ must be finite and within [0, 1].");
        if (!float.IsFinite(confirmOptions.EarlyExitMinRawCosine) || confirmOptions.EarlyExitMinRawCosine is < -1f or > 1f)
            throw new InvalidOperationException("Speaker.Confirmation.EarlyExitMinRawCosine must be finite and within [-1, 1].");
        float threshold = confirmOptions.Threshold ?? options.Threshold ?? SpeakerConfirmationOptions.DefaultThreshold;
        if (!float.IsFinite(threshold) || threshold is < -5f or > 20f)
            throw new InvalidOperationException($"Speaker AS-Norm Z-score threshold {threshold} must be within [-5, 20].");
        float highConfidence = confirmOptions.HighConfidenceThreshold ?? (threshold + SpeakerConfirmationOptions.DefaultHighConfidenceMargin);
        if (!float.IsFinite(highConfidence) || highConfidence is < -5f or > 20f)
            throw new InvalidOperationException($"Speaker high-confidence AS-Norm Z-score threshold {highConfidence} must be within [-5, 20].");
        if (highConfidence <= threshold)
            throw new InvalidOperationException("Speaker high-confidence threshold must be greater than the effective normal threshold.");

        int minSpeechSamples = MillisecondsToSamples(encoder.SampleRate, confirmOptions.MinimumSpeechMs);
        int earlyExitMinSamples = MillisecondsToSamples(encoder.SampleRate, Math.Min(confirmOptions.EarlyExitMinSpeechMs, confirmOptions.MinimumSpeechMs));
        int halfSplitMinSamples = MillisecondsToSamples(encoder.SampleRate, confirmOptions.HalfSplitMinSpeechMs);

        float highConfidenceMargin = highConfidence - threshold;
        var confirmation = new SpeakerPurposePolicy(
            threshold,
            highConfidence,
            confirmOptions.IndeterminateScoreMargin,
            minSpeechSamples,
            earlyExitMinSamples,
            confirmOptions.EarlyExitShortDurationMarginZ,
            confirmOptions.EarlyExitMinQualityQ,
            confirmOptions.EarlyExitMinRawCosine,
            halfSplitMinSamples,
            confirmOptions.HalfSplitFloorMarginZ,
            TimeSpan.FromMilliseconds(confirmOptions.InferenceTimeoutMs),
            MillisecondsToSamples(encoder.SampleRate, confirmOptions.RecentOwnerPriorMs),
            confirmOptions.AllowStrongUpstreamOneVote);

        SpeakerPurposePolicy wakeupConfirmation = ApplyPurposeThreshold(confirmation, confirmOptions.WakeupThreshold, highConfidenceMargin, "Wakeup");
        SpeakerPurposePolicy bargeInConfirmation = ApplyPurposeThreshold(confirmation, confirmOptions.BargeInThreshold, highConfidenceMargin, "BargeIn");
        SpeakerPurposePolicy singleTalkConfirmation = ApplyPurposeThreshold(confirmation, confirmOptions.SingleTalkThreshold, highConfidenceMargin, "SingleTalk");

        SpeakerScoringOptions scoringOptions = options.Scoring ?? new SpeakerScoringOptions();
        if (scoringOptions.MinPooledSpeechMs is < 160 or > 2000 || scoringOptions.MinPooledSpeechMs > confirmOptions.EarlyExitMinSpeechMs)
            throw new InvalidOperationException("Speaker.Scoring.MinPooledSpeechMs must be within [160, EarlyExitMinSpeechMs].");
        int maxEvalSamples = checked((int)Math.Min(retentionSamples, MillisecondsToSamples(encoder.SampleRate, scoringOptions.MaxEvaluationWindowMs)));
        int minPooledSamples = MillisecondsToSamples(encoder.SampleRate, scoringOptions.MinPooledSpeechMs);
        var scoring = new SpeakerScoringPolicy(
            scoringOptions.TtsOrthogonalFloor,
            scoringOptions.TtsEchoDominanceMinScore,
            scoringOptions.TtsEchoDominanceMargin,
            scoringOptions.TtsCompetitorPenaltyWeight,
            scoringOptions.QmfDurationReferenceSeconds,
            scoringOptions.QmfDurationFloor,
            maxEvalSamples,
            minPooledSamples,
            scoringOptions.NearEndMaskMinProbability,
            scoringOptions.RenderActiveRms,
            scoringOptions.LinearAecMinCoverageRatio,
            scoringOptions.MaxCompetitorPrototypes,
            scoringOptions.ShortUtterancePriorThresholdRelaxation,
            scoringOptions.EnableSessionOwnerAdaptation,
            scoringOptions.EnableDeviceResidualPrior,
            scoringOptions.AsNormCohortPath,
            scoringOptions.AsNormTopK,
            scoringOptions.AsNormMinStd);

        return new SpeakerVerificationPolicy(
            encoder.SampleRate,
            chunkSamples,
            playbackChunkSamples,
            stepSamples,
            frameLen,
            frameShift,
            retentionSamples,
            options.MinFrameRms,
            effective,
            confirmation,
            wakeupConfirmation,
            bargeInConfirmation,
            singleTalkConfirmation,
            scoring);
    }

    private static SpeakerPurposePolicy ApplyPurposeThreshold(SpeakerPurposePolicy basePolicy, float? overrideThreshold, float highMargin, string name)
    {
        if (overrideThreshold is not { } th)
            return basePolicy;
        if (!float.IsFinite(th) || th is < -5f or > 20f)
            throw new InvalidOperationException($"Speaker {name} AS-Norm Z-score threshold {th} must be within [-5, 20].");
        float hc = th + highMargin;
        if (!float.IsFinite(hc) || hc is < -5f or > 20f || hc <= th)
            throw new InvalidOperationException($"Speaker {name} high-confidence AS-Norm Z-score threshold {hc} is out of valid range.");
        return basePolicy with { Threshold = th, HighConfidenceThreshold = hc };
    }

    private static int MillisecondsToSamples(int sampleRate, int milliseconds) => checked((int)((long)sampleRate * milliseconds / 1000));
}
