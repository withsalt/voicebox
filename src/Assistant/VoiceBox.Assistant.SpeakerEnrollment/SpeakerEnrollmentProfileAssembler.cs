using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Builds prototype banks, scores independent confirmation segments using the multi-prototype
/// agreement rule, validates existing profiles, and persists the assembled v2 profile.
/// </summary>
internal sealed class SpeakerEnrollmentProfileAssembler
{
    private readonly ISpeakerService _speaker;
    private readonly SpeakerCaptureDescriptor _descriptor;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly SpeakerProfileBuilder _builder;
    private readonly float _threshold;
    private readonly ILogger _logger;

    public SpeakerEnrollmentProfileAssembler(
        ISpeakerService speaker,
        SpeakerCaptureDescriptor descriptor,
        SpeakerEnrollmentOptions options,
        SpeakerProfileBuilder builder,
        float threshold,
        ILogger logger)
    {
        _speaker = speaker;
        _descriptor = descriptor;
        _options = options;
        _builder = builder;
        _threshold = threshold;
        _logger = logger;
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
        float threshold = purpose.Threshold ?? _threshold;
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

        // Same multi-prototype rule as online verification: every accepted window is scored against
        // the bank, and confirmation passes only when enough windows match the normal threshold.
        float[][] windows = evaluation.Embedding!.WindowEmbeddings;
        int matched = 0;
        float minScore = float.PositiveInfinity;
        foreach (float[] window in windows)
        {
            bool isMatch = EvaluateMultiPrototypeWindow(bank, window, threshold, out float reported);
            minScore = Math.Min(minScore, reported);
            if (isMatch)
                matched++;
        }

        int requiredMatches = Math.Max(1, (int)Math.Ceiling(windows.Length * purpose.RequiredMatches / (double)Math.Max(1, purpose.WindowCount)));
        bool passed = windows.Length > 0 && matched >= Math.Min(windows.Length, requiredMatches);
        _logger.LogInformation(
            "Enrollment confirmation: condition={Condition}, windows={Windows}, matched={Matched}, required={Required}, minScore={MinScore:F4}, threshold={Threshold:F4}, passed={Passed}.",
            condition,
            windows.Length,
            matched,
            requiredMatches,
            minScore,
            threshold,
            passed);
        if (!passed)
        {
            throw new SpeakerEnrollmentException(
                SpeakerEnrollmentReasonCode.ConfirmationFailed,
                $"{condition} 独立确认未通过：matched={matched}/{windows.Length}, minScore={minScore:F4}, threshold={threshold:F4}。将重试该确认段。",
                stage,
                0);
        }

        return float.IsFinite(minScore) ? minScore : 0;
    }

    public async Task<SpeakerEnrollmentResult> SaveProfileAsync(
        string profilePath,
        SpeakerBankBuildResult cleanBank,
        SpeakerBankBuildResult? doubleTalkBank,
        double cleanConfirmation,
        double doubleTalkConfirmation,
        int retriedSegments,
        CancellationToken ct)
    {
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = cleanBank.Bank,
        };
        if (doubleTalkBank is not null)
            banks[SpeakerPurposeBank.DoubleTalkNearEnd] = doubleTalkBank.Bank;

        double confirmationMin = doubleTalkBank is null ? cleanConfirmation : Math.Min(cleanConfirmation, doubleTalkConfirmation);
        double maxSpread = Math.Max(cleanBank.WithinSpeakerSpread, doubleTalkBank?.WithinSpeakerSpread ?? 0);
        int retainedTotal = cleanBank.Retained.Count + (doubleTalkBank?.Retained.Count ?? 0);
        int discardedTotal = cleanBank.Discarded.Count + (doubleTalkBank?.Discarded.Count ?? 0);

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
                maxSpread));

        // Bug #10 fix: preserve other enrolled acoustic front-end variants when updating an existing profile for the same provider.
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
            _threshold);
    }

    internal bool EvaluateMultiPrototypeWindow(SpeakerPrototypeBank bank, ReadOnlySpan<float> embedding, float threshold, out float reported)
    {
        if (!bank.IsUsable)
            throw new InvalidOperationException("Speaker prototype bank needs at least two prototypes and a centroid.");

        float centroid = _speaker.CompareEmbeddings(embedding, bank.Centroid);
        float best = float.NegativeInfinity;
        float second = float.NegativeInfinity;
        foreach (SpeakerPrototype prototype in bank.Prototypes)
        {
            float score = _speaker.CompareEmbeddings(embedding, prototype.Embedding);
            if (score > best)
            {
                second = best;
                best = score;
            }
            else if (score > second)
            {
                second = score;
            }
        }

        float top2 = (best + second) / 2f;
        reported = Math.Max(top2, centroid);
        return float.IsFinite(centroid) && float.IsFinite(best) && float.IsFinite(top2) && (top2 >= threshold || (centroid >= threshold && best >= threshold));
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
