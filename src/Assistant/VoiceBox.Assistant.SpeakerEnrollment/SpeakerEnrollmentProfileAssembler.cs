using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Builds prototype banks, scores independent confirmation segments via the narrow public online
/// confirmation evaluator (with zeroed prior/session state), validates existing profiles, and
/// persists the assembled profile.
/// </summary>
internal sealed class SpeakerEnrollmentProfileAssembler
{
    private readonly ISpeakerService _speaker;
    private readonly SpeakerCaptureDescriptor _descriptor;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly SpeakerProfileBuilder _builder;
    private readonly float _threshold;
    private readonly VoiceAssistantSpeakerOptions _speakerOptions;
    private readonly ILogger _logger;

    public SpeakerEnrollmentProfileAssembler(
        ISpeakerService speaker,
        SpeakerCaptureDescriptor descriptor,
        SpeakerEnrollmentOptions options,
        SpeakerProfileBuilder builder,
        float threshold,
        ILogger logger,
        VoiceAssistantSpeakerOptions? speakerOptions = null)
    {
        _speaker = speaker;
        _descriptor = descriptor;
        _options = options;
        _builder = builder;
        _threshold = threshold;
        _logger = logger;
        _speakerOptions = speakerOptions ?? new VoiceAssistantSpeakerOptions
        {
            Threshold = threshold,
        };
    }

    public bool HasUsableProfile(string profilePath, bool requireDoubleTalkBank)
    {
        try
        {
            OwnerSpeakerProfile profile = SpeakerProfileStore.Load(_speaker, profilePath);
            var banks = new List<SpeakerPurposeBank>
            {
                SpeakerPurposeBank.CleanNearEnd,
            };
            if (requireDoubleTalkBank)
                banks.Add(SpeakerPurposeBank.DoubleTalkNearEnd);
            _ = SpeakerProfileStore.RequireVariant(profile, _descriptor, banks, profilePath);
            return true;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or UnauthorizedAccessException)
        {
            return false;
        }
    }

    public SpeakerBankBuildResult? TryBuildBank(IReadOnlyList<SpeakerEnrollmentSegmentEmbedding> segments, int minRetained)
        => _builder.TryBuildBank(segments, minRetained);

    public async Task<double> ConfirmBankAsync(
        SpeakerEnrollmentCaptureSession captureSession,
        SpeakerEnrollmentStage stage,
        SpeakerEnrollmentCondition condition,
        SpeakerPrototypeBank bank,
        SpeakerConfirmationOptions purpose,
        int requiredSamples,
        ISpeakerEnrollmentPacer? pacer,
        CancellationToken ct)
    {
        SpeakerEnrollmentSegmentEvaluation evaluation = default;
        for (int attempt = 1; attempt <= _options.MaxAttemptsPerSegment; attempt++)
        {
            evaluation = await captureSession.RecordSegmentAsync(stage, condition, 0, 1, attempt, requiredSamples, pacer, ct).ConfigureAwait(false);
            if (evaluation.Accepted)
                break;
        }

        if (!evaluation.Accepted)
        {
            throw new SpeakerEnrollmentException(SpeakerEnrollmentReasonCode.TooManyRetries, $"{condition} 确认段未通过质量门（{evaluation.Reason}）。", stage, 0);
        }

        bool isDoubleTalk = condition == SpeakerEnrollmentCondition.DoubleTalk;
        SpeakerEnrollmentSegmentEmbedding accepted = evaluation.Embedding!;
        SpeakerConfirmationEvaluation outcome;
        if (accepted.SpeechRuns is { Count: > 0 })
        {
            outcome = SpeakerConfirmationEvaluator.Evaluate(_speaker, bank, accepted.SpeechRuns, _speakerOptions, isDoubleTalk);
        }
        else
        {
            float threshold = purpose.Threshold ?? _threshold;
            int matched = 0;
            float bestScore = float.NegativeInfinity;
            foreach (float[] window in accepted.WindowEmbeddings)
            {
                bool isMatch = EvaluateMultiPrototypeWindow(bank, window, threshold, out float reported);
                if (reported > bestScore)
                    bestScore = reported;
                if (isMatch)
                    matched++;
            }
            int requiredMatches = Math.Min(accepted.WindowEmbeddings.Length, Math.Max(1, purpose.RequiredMatches));
            bool passed = accepted.WindowEmbeddings.Length > 0 && matched >= requiredMatches;
            outcome = new SpeakerConfirmationEvaluation(
                passed,
                float.IsFinite(bestScore) ? bestScore : 0f,
                threshold,
                accepted.WindowEmbeddings.Length,
                matched,
                requiredMatches,
                passed ? "MajorityMatch" : "MajorityMismatch");
        }

        _logger.LogInformation(
            "Enrollment confirmation: condition={Condition}, windows={Windows}, matched={Matched}, required={Required}, score={Score:F4}, threshold={Threshold:F4}, reason={Reason}, passed={Passed}.",
            condition,
            outcome.ObservedWindows,
            outcome.MatchedWindows,
            outcome.RequiredMatches,
            outcome.Score,
            outcome.Threshold,
            outcome.Reason,
            outcome.Passed);
        if (!outcome.Passed)
        {
            throw new SpeakerEnrollmentException(
                SpeakerEnrollmentReasonCode.ConfirmationFailed,
                $"{condition} 独立确认未通过：matched={outcome.MatchedWindows}/{outcome.ObservedWindows}, score={outcome.Score:F4}, threshold={outcome.Threshold:F4}, reason={outcome.Reason}。将重试该确认段。",
                stage,
                0);
        }

        return float.IsFinite(outcome.Score) ? outcome.Score : 0;
    }

    public async Task<SpeakerEnrollmentResult> SaveProfileAsync(
        string profilePath,
        SpeakerBankBuildResult cleanBank,
        SpeakerBankBuildResult? doubleTalkBank,
        double cleanConfirmation,
        double doubleTalkConfirmation,
        int retriedSegments,
        CancellationToken ct,
        SpeakerBankBuildResult? wakeupPhraseBank = null)
    {
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = cleanBank.Bank,
        };
        if (doubleTalkBank is not null)
            banks[SpeakerPurposeBank.DoubleTalkNearEnd] = doubleTalkBank.Bank;
        if (wakeupPhraseBank is not null && wakeupPhraseBank.Bank.IsUsable)
            banks[SpeakerPurposeBank.WakeupPhrase] = wakeupPhraseBank.Bank;

        double confirmationMin = doubleTalkBank is null || !double.IsFinite(doubleTalkConfirmation)
            ? cleanConfirmation
            : Math.Min(cleanConfirmation, doubleTalkConfirmation);
        double maxSpread = Math.Max(cleanBank.WithinSpeakerSpread, doubleTalkBank?.WithinSpeakerSpread ?? 0);
        int retainedTotal = cleanBank.Retained.Count + (wakeupPhraseBank?.Retained.Count ?? 0) + (doubleTalkBank?.Retained.Count ?? 0);
        int discardedTotal = cleanBank.Discarded.Count + (wakeupPhraseBank?.Discarded.Count ?? 0) + (doubleTalkBank?.Discarded.Count ?? 0);

        float[] isolatedConditioning = ComputeIsolatedConditioningEmbedding(cleanBank);
        float[]? channelMeanFbank = ExtractCleanChannelMeanFbank(cleanBank.Retained, out int channelMeanFrames);
        string? captureDeviceId = !string.IsNullOrWhiteSpace(_descriptor.CaptureDeviceId)
            && !string.Equals(_descriptor.CaptureDeviceId, SpeakerCaptureDescriptor.Unknown, StringComparison.OrdinalIgnoreCase)
            ? _descriptor.CaptureDeviceId
            : null;
        var variant = new OwnerSpeakerProfileVariant(
            Guid.NewGuid().ToString("N"),
            _descriptor.FrontendFingerprint,
            _descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            new OwnerSpeakerProfileQuality(
                retainedTotal,
                doubleTalkBank is null ? 1 : 2,
                cleanBank.PairwiseP10,
                cleanBank.PairwiseMedian,
                confirmationMin,
                maxSpread),
            ConditioningEmbedding: isolatedConditioning,
            ChannelMeanFbank: channelMeanFbank,
            CaptureDeviceId: captureDeviceId,
            ChannelMeanFrameCount: channelMeanFrames);

        if (SpeakerProfileStore.TryPeekProfileVersion(profilePath, out int existingFormat, out string? existingSchema)
            && existingFormat > SpeakerProfileStore.CurrentFormatVersion)
        {
            _logger.LogWarning(
                "Existing speaker profile '{Path}' uses newer format {FormatVersion} ('{Schema}'); preserving a .bak copy before writing format {CurrentVersion}.",
                profilePath,
                existingFormat,
                existingSchema ?? "unknown",
                SpeakerProfileStore.CurrentFormatVersion);
        }

        // Preserve other enrolled acoustic front-end variants when updating an existing profile for the same provider.
        OwnerSpeakerProfile? existing = TryLoadCompatibleProfile(profilePath);
        OwnerSpeakerProfile profile = existing is not null
            ? existing.WithVariant(variant)
            : new OwnerSpeakerProfile(OwnerSpeakerProfile.OwnerSpeakerId, DateTimeOffset.UtcNow, SpeakerProfileStore.DescribeProvider(_speaker), [variant]);
        await SpeakerProfileStore.SaveAsync(_speaker, profilePath, profile, ct).ConfigureAwait(false);

        _logger.LogInformation(
            "Owner speaker profile saved: path={Path}, fingerprint={Fingerprint}, cleanPrototypes={Clean}, doubleTalkPrototypes={DoubleTalk}, retried={Retried}, discarded={Discarded}, confirmationMin={ConfirmationMin:F4}.",
            profilePath,
            _descriptor.FrontendFingerprint,
            cleanBank.Bank.Prototypes.Count,
            doubleTalkBank?.Bank.Prototypes.Count ?? 0,
            retriedSegments,
            discardedTotal,
            confirmationMin);

        return new SpeakerEnrollmentResult(
            profilePath,
            variant.VariantId,
            _descriptor.FrontendFingerprint,
            cleanBank.Bank.Prototypes.Count,
            doubleTalkBank?.Bank.Prototypes.Count ?? 0,
            cleanBank.Retained.Count,
            doubleTalkBank?.Retained.Count ?? 0,
            retriedSegments,
            discardedTotal,
            cleanBank.PairwiseMedian,
            cleanBank.PairwiseP10,
            confirmationMin,
            maxSpread,
            _threshold,
            wakeupPhraseBank?.Bank.Prototypes.Count ?? 0,
            wakeupPhraseBank?.Retained.Count ?? 0);
    }

    internal bool EvaluateMultiPrototypeWindow(SpeakerPrototypeBank bank, ReadOnlySpan<float> embedding, float threshold, out float reported)
        => SpeakerConfirmationEvaluator.EvaluateWindow(bank, embedding, threshold, out reported);

    private float[]? ExtractCleanChannelMeanFbank(IReadOnlyList<SpeakerEnrollmentSegmentEmbedding> retainedClean, out int totalFrames)
    {
        totalFrames = 0;
        if (_speaker is not ISpeakerFeatureService featureService)
            return null;
        int dim = featureService.FeatureDim;
        int frameLen = featureService.FrameLengthSamples;
        int frameShift = featureService.FrameShiftSamples;
        if (dim <= 0 || frameLen <= 0 || frameShift <= 0)
            return null;

        var sum = new double[dim];
        double minEnergy = (double)_options.MinimumRms * _options.MinimumRms;
        for (int s = 0; s < retainedClean.Count; s++)
        {
            IReadOnlyList<float[]>? runs = retainedClean[s].SpeechRuns;
            if (runs is null)
                continue;
            for (int r = 0; r < runs.Count; r++)
            {
                float[] run = runs[r];
                if (run is null || run.Length < frameLen)
                    continue;
                int maxFrames = (run.Length - frameLen) / frameShift + 1;
                if (maxFrames <= 0)
                    continue;

                var features = new float[maxFrames * dim];
                featureService.ComputeRawFrameFeatures(run, features, out int computed);
                for (int f = 0; f < computed; f++)
                {
                    int sampleStart = f * frameShift;
                    double energy = 0;
                    bool pcmFinite = true;
                    for (int k = 0; k < frameLen; k++)
                    {
                        float sample = run[sampleStart + k];
                        if (!float.IsFinite(sample))
                        {
                            pcmFinite = false;
                            break;
                        }
                        energy += (double)sample * sample;
                    }
                    if (!pcmFinite || energy / frameLen < minEnergy)
                        continue;

                    int featOffset = f * dim;
                    bool featFinite = true;
                    for (int d = 0; d < dim; d++)
                    {
                        if (!float.IsFinite(features[featOffset + d]))
                        {
                            featFinite = false;
                            break;
                        }
                    }
                    if (!featFinite)
                        continue;

                    for (int d = 0; d < dim; d++)
                        sum[d] += features[featOffset + d];
                    totalFrames++;
                }
            }
        }

        if (totalFrames < 20)
        {
            totalFrames = 0;
            return null;
        }

        // Unnormalized arithmetic mean in raw log-mel FBank space (never L2-normalized).
        var mean = new float[dim];
        for (int d = 0; d < dim; d++)
            mean[d] = (float)(sum[d] / totalFrames);
        return mean;
    }

    private static float[] ComputeIsolatedConditioningEmbedding(SpeakerBankBuildResult cleanBank)
    {
        float[]? isolated = null;
        if (cleanBank.Retained.Count > 0)
        {
            float[][] retainedEmbeddings = cleanBank.Retained.Select(static s => s.Embedding).ToArray();
            float[] mean = SpeakerEmbeddingMath.NormalizedMean(retainedEmbeddings);
            if (mean.Length > 0)
                isolated = mean;
        }
        return isolated ?? (float[])cleanBank.Bank.Centroid.Clone();
    }

    private OwnerSpeakerProfile? TryLoadCompatibleProfile(string profilePath)
    {
        if (!File.Exists(profilePath))
            return null;

        try
        {
            return SpeakerProfileStore.Load(_speaker, profilePath);
        }
        catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException or InvalidDataException or InvalidOperationException)
        {
            _logger.LogDebug(ex, "Existing speaker profile at '{Path}' cannot be merged; writing fresh profile.", profilePath);
            return null;
        }
    }
}
