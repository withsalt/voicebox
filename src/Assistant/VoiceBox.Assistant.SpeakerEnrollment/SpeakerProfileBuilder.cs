using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Builds prototype banks (MAD + LOOCV outlier removal, farthest-point prototype selection),
/// scores independent confirmation segments via <see cref="SpeakerDecisionPolicy.ConfirmSpeechRuns"/>,
/// validates existing profiles, and atomically merges &amp; persists owner speaker profiles.
/// </summary>
internal sealed class SpeakerProfileBuilder
{
    private const float DuplicateDirectionDistanceTolerance = 1e-6f;

    private readonly ISpeakerService _speaker;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly SpeakerCaptureDescriptor? _descriptor;
    private readonly VoiceAssistantSpeakerOptions? _speakerOptions;
    private readonly ILogger _logger;

    public SpeakerProfileBuilder(
        ISpeakerService speaker,
        SpeakerEnrollmentOptions options,
        SpeakerCaptureDescriptor? descriptor = null,
        VoiceAssistantSpeakerOptions? speakerOptions = null,
        ILogger? logger = null)
    {
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _descriptor = descriptor;
        _speakerOptions = speakerOptions;
        _logger = logger ?? NullLogger.Instance;
    }

    public BankBuildResult? TryBuildBank(IReadOnlyList<SegmentEmbedding> segments, int minRetained)
    {
        ArgumentNullException.ThrowIfNull(segments);
        if (segments.Count == 0)
            return null;

        int n = segments.Count;
        var matrix = new float[n, n];
        var pairwise = new List<float>();
        for (int i = 0; i < n; i++)
        {
            matrix[i, i] = 1f;
            for (int j = i + 1; j < n; j++)
            {
                float score = _speaker.CompareEmbeddings(segments[i].Embedding, segments[j].Embedding);
                matrix[i, j] = score;
                matrix[j, i] = score;
                pairwise.Add(score);
            }
        }

        var agreement = new float[n];
        for (int i = 0; i < n; i++)
        {
            double sum = 0;
            for (int j = 0; j < n; j++)
            {
                if (j != i)
                    sum += matrix[i, j];
            }
            agreement[i] = n > 1 ? (float)(sum / (n - 1)) : 1f;
        }

        var retainedIndices = new List<int>();
        var discardedIndices = new List<int>();
        if (n >= 3)
        {
            double median = SpeakerEnrollmentQualityEvaluator.Median(agreement.ToList());
            double mad = SpeakerEnrollmentQualityEvaluator.Median(agreement.Select(v => (float)Math.Abs(v - median)).ToList());
            double cutoff = median - _options.OutlierMadMultiplier * Math.Max(mad, _options.OutlierMadFloor);
            for (int i = 0; i < n; i++)
            {
                float loocv = ComputeLeaveOneOutSimilarity(segments, i);
                if (!float.IsFinite(agreement[i]) || !float.IsFinite(loocv)
                    || agreement[i] < cutoff
                    || agreement[i] < _options.MinSegmentAgreement
                    || loocv < _options.MinSegmentAgreement)
                {
                    discardedIndices.Add(i);
                }
                else
                {
                    retainedIndices.Add(i);
                }
            }
        }
        else if (n == 2)
        {
            if (!float.IsFinite(matrix[0, 1]) || matrix[0, 1] < _options.MinSegmentAgreement)
            {
                discardedIndices.Add(0);
                discardedIndices.Add(1);
            }
            else
            {
                retainedIndices.Add(0);
                retainedIndices.Add(1);
            }
        }
        else
        {
            retainedIndices.Add(0);
        }

        if (retainedIndices.Count < Math.Max(minRetained, SpeakerPrototypeBank.MinPrototypes))
        {
            return new BankBuildResult(
                new SpeakerPrototypeBank([], []),
                retainedIndices.Select(i => segments[i]).ToArray(),
                discardedIndices.Select(i => segments[i]).ToArray(),
                SpeakerEnrollmentQualityEvaluator.Median(pairwise),
                Percentile(pairwise, 0.10),
                0);
        }

        SegmentEmbedding[] retained = retainedIndices.Select(i => segments[i]).ToArray();
        float[] centroid = SpeakerEmbeddingMath.NormalizedMean(retained.Select(static s => s.Embedding).ToArray());
        if (centroid.Length == 0)
            return null;

        int medoid = retainedIndices.OrderByDescending(i => agreement[i]).First();
        var selected = new List<int> { medoid };
        int maxPrototypes = Math.Clamp(_options.MaxPrototypesPerBank, SpeakerPrototypeBank.MinPrototypes, SpeakerPrototypeBank.MaxPrototypes);
        int minPrototypes = Math.Clamp(_options.MinPrototypesPerBank, SpeakerPrototypeBank.MinPrototypes, maxPrototypes);
        while (selected.Count < Math.Min(maxPrototypes, retainedIndices.Count))
        {
            int best = -1;
            float bestDistance = float.NegativeInfinity;
            foreach (int candidate in retainedIndices)
            {
                if (selected.Contains(candidate))
                    continue;
                float nearestSimilarity = selected.Max(s => matrix[candidate, s]);
                float distance = 1f - nearestSimilarity;
                if (distance > bestDistance)
                {
                    bestDistance = distance;
                    best = candidate;
                }
            }
            if (best < 0 || (selected.Count >= minPrototypes && bestDistance <= DuplicateDirectionDistanceTolerance))
                break;
            selected.Add(best);
        }

        List<SpeakerPrototype> prototypes = selected
            .Select(i => new SpeakerPrototype(
                $"{segments[i].Condition.ToString().ToLowerInvariant()}-{segments[i].SegmentIndex + 1}",
                segments[i].Embedding,
                Math.Clamp(agreement[i], 0f, 1f)))
            .ToList();

        double spread = 0;
        foreach (int i in retainedIndices)
            spread = Math.Max(spread, 1 - _speaker.CompareEmbeddings(segments[i].Embedding, centroid));

        return new BankBuildResult(
            new SpeakerPrototypeBank(centroid, prototypes.AsReadOnly()),
            retained,
            discardedIndices.Select(i => segments[i]).ToArray(),
            SpeakerEnrollmentQualityEvaluator.Median(pairwise),
            Percentile(pairwise, 0.10),
            spread);
    }

    public bool HasUsableProfile(string profilePath, bool requireDoubleTalkBank)
    {
        if (_descriptor is null)
            throw new InvalidOperationException("SpeakerCaptureDescriptor is required to check profile usability.");
        try
        {
            OwnerSpeakerProfile profile = SpeakerProfileStore.Load(_speaker, profilePath);
            var banks = new List<SpeakerPurposeBank> { SpeakerPurposeBank.CleanNearEnd };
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

    public async Task<double> ConfirmBankAsync(
        SpeakerEnrollmentCaptureSession captureSession,
        SpeakerEnrollmentStage stage,
        SpeakerEnrollmentCondition condition,
        SpeakerPrototypeBank bank,
        int requiredSamples,
        ISpeakerEnrollmentPacer? pacer,
        CancellationToken ct)
    {
        VoiceAssistantSpeakerOptions speakerOptions = _speakerOptions ?? throw new InvalidOperationException("VoiceAssistantSpeakerOptions is required for confirmation.");
        SpeakerEnrollmentCaptureSession.SegmentEvaluation evaluation = default;
        for (int attempt = 1; attempt <= _options.MaxAttemptsPerSegment; attempt++)
        {
            evaluation = await captureSession.RecordSegmentAsync(stage, condition, 0, 1, attempt, requiredSamples, pacer, ct).ConfigureAwait(false);
            if (evaluation.Accepted)
                break;
        }

        if (!evaluation.Accepted)
            throw new SpeakerEnrollmentException(SpeakerEnrollmentReasonCode.TooManyRetries, $"{condition} 确认段未通过质量门（{evaluation.Reason}）。", stage, 0);

        bool isDoubleTalk = condition == SpeakerEnrollmentCondition.DoubleTalk;
        SpeakerDecisionPolicy.ConfirmationEvaluation outcome = SpeakerDecisionPolicy.ConfirmSpeechRuns(
            _speaker, bank, evaluation.Embedding!.SpeechRuns, speakerOptions, isDoubleTalk);

        _logger.LogInformation(
            "Enrollment confirmation: condition={Condition}, windows={Windows}, matched={Matched}/{Required}, " +
            "scoreZ={Score:F3}/{Threshold:F3}, reason={Reason}, passed={Passed}.",
            condition, outcome.ObservedWindows, outcome.MatchedWindows, outcome.RequiredMatches,
            outcome.Score, outcome.Threshold, outcome.Reason, outcome.Passed);
        if (!outcome.Passed)
        {
            throw new SpeakerEnrollmentException(
                SpeakerEnrollmentReasonCode.ConfirmationFailed,
                $"{condition} 独立确认未通过：matched={outcome.MatchedWindows}/{outcome.ObservedWindows}, " +
                $"scoreZ={outcome.Score:F3}/{outcome.Threshold:F3}, reason={outcome.Reason}。将重试该确认段。",
                stage,
                0);
        }

        return float.IsFinite(outcome.Score) ? outcome.Score : 0;
    }

    public async Task<SpeakerEnrollmentResult> SaveProfileAsync(
        string profilePath,
        BankBuildResult cleanBank,
        BankBuildResult? doubleTalkBank,
        double cleanConfirmation,
        double doubleTalkConfirmation,
        int retriedSegments,
        CancellationToken ct,
        BankBuildResult? wakeupPhraseBank = null)
    {
        SpeakerCaptureDescriptor descriptor = _descriptor ?? throw new InvalidOperationException("SpeakerCaptureDescriptor is required to save profile.");
        VoiceAssistantSpeakerOptions speakerOptions = _speakerOptions ?? throw new InvalidOperationException("VoiceAssistantSpeakerOptions is required to save profile.");

        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = cleanBank.Bank,
        };
        if (doubleTalkBank is not null)
            banks[SpeakerPurposeBank.DoubleTalkNearEnd] = doubleTalkBank.Bank;
        if (wakeupPhraseBank is not null && wakeupPhraseBank.Bank.IsUsable)
            banks[SpeakerPurposeBank.WakeupPhrase] = wakeupPhraseBank.Bank;

        SpeakerDecisionPolicy.ValidateBanksForCohort(_speaker, banks, speakerOptions);

        double confirmationMin = doubleTalkBank is null || !double.IsFinite(doubleTalkConfirmation)
            ? cleanConfirmation
            : Math.Min(cleanConfirmation, doubleTalkConfirmation);
        double maxSpread = Math.Max(cleanBank.WithinSpeakerSpread, doubleTalkBank?.WithinSpeakerSpread ?? 0);
        int retainedTotal = cleanBank.Retained.Count + (wakeupPhraseBank?.Retained.Count ?? 0) + (doubleTalkBank?.Retained.Count ?? 0);
        int discardedTotal = cleanBank.Discarded.Count + (wakeupPhraseBank?.Discarded.Count ?? 0) + (doubleTalkBank?.Discarded.Count ?? 0);

        float[] isolatedConditioning = ComputeIsolatedConditioningEmbedding(cleanBank);
        var variant = new OwnerSpeakerProfileVariant(
            Guid.NewGuid().ToString("N"),
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            new OwnerSpeakerProfileQuality(
                retainedTotal,
                doubleTalkBank is null ? 1 : 2,
                cleanBank.PairwiseP10,
                cleanBank.PairwiseMedian,
                confirmationMin,
                maxSpread),
            ConditioningEmbedding: isolatedConditioning);

        if (SpeakerProfileStore.TryPeekProfileVersion(profilePath, out int existingFormat, out string? existingSchema)
            && existingFormat > SpeakerProfileStore.CurrentFormatVersion)
        {
            _logger.LogWarning(
                "Existing speaker profile '{Path}' uses newer format {FormatVersion} ('{Schema}'); preserving .bak before writing v{CurrentVersion}.",
                profilePath, existingFormat, existingSchema ?? "unknown", SpeakerProfileStore.CurrentFormatVersion);
        }

        SpeakerProfileProvider currentProvider = SpeakerProfileStore.DescribeProvider(_speaker);
        OwnerSpeakerProfile? existing = TryLoadCompatibleProfile(profilePath, out bool existingCorrupt);
        OwnerSpeakerProfile profile = existing is not null
            ? existing.WithVariant(variant, currentProvider)
            : new OwnerSpeakerProfile(OwnerSpeakerProfile.OwnerSpeakerId, DateTimeOffset.UtcNow, currentProvider, [variant]);
        await SpeakerProfileStore.SaveAsync(_speaker, profilePath, profile, ct, forceCorruptBackup: existingCorrupt).ConfigureAwait(false);

        _logger.LogInformation(
            "Owner speaker profile saved: path={Path}, fingerprint={Fingerprint}, clean={Clean}, doubleTalk={DoubleTalk}, " +
            "retried={Retried}, discarded={Discarded}, confirmationMin={ConfirmationMin:F4}.",
            profilePath, descriptor.FrontendFingerprint, cleanBank.Bank.Prototypes.Count,
            doubleTalkBank?.Bank.Prototypes.Count ?? 0, retriedSegments, discardedTotal, confirmationMin);

        return new SpeakerEnrollmentResult(
            profilePath,
            variant.VariantId,
            descriptor.FrontendFingerprint,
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
            speakerOptions.Threshold,
            wakeupPhraseBank?.Bank.Prototypes.Count ?? 0,
            wakeupPhraseBank?.Retained.Count ?? 0);
    }

    private float ComputeLeaveOneOutSimilarity(IReadOnlyList<SegmentEmbedding> segments, int excludedIndex)
    {
        var others = new List<float[]>(segments.Count - 1);
        for (int i = 0; i < segments.Count; i++)
        {
            if (i != excludedIndex)
                others.Add(segments[i].Embedding);
        }
        float[] leaveOneOutCentroid = SpeakerEmbeddingMath.NormalizedMean(others);
        return leaveOneOutCentroid.Length == 0 ? float.NaN : _speaker.CompareEmbeddings(segments[excludedIndex].Embedding, leaveOneOutCentroid);
    }

    private static float[] ComputeIsolatedConditioningEmbedding(BankBuildResult cleanBank)
    {
        if (cleanBank.Retained.Count > 0)
        {
            float[] mean = SpeakerEmbeddingMath.NormalizedMean(cleanBank.Retained.Select(static s => s.Embedding).ToArray());
            if (mean.Length > 0)
                return mean;
        }
        return (float[])cleanBank.Bank.Centroid.Clone();
    }

    private OwnerSpeakerProfile? TryLoadCompatibleProfile(string profilePath, out bool existingCorrupt)
    {
        existingCorrupt = false;
        if (!File.Exists(profilePath))
            return null;

        try
        {
            return SpeakerProfileStore.Load(_speaker, profilePath);
        }
        catch (Exception ex) when (ex is FileNotFoundException or DirectoryNotFoundException)
        {
            return null;
        }
        catch (Exception ex) when (ex is InvalidDataException or InvalidOperationException)
        {
            // Defer backup creation to SpeakerProfileStore.SaveAsync (single backup owner) so higher-version
            // profiles get .v{N}.bak cleanly and corrupt files are backed up once without duplication.
            existingCorrupt = !(SpeakerProfileStore.TryPeekProfileVersion(profilePath, out int ver, out _) && ver > SpeakerProfileStore.CurrentFormatVersion);
            _logger.LogWarning(ex, "Existing speaker profile '{Path}' cannot be merged; preserving backup and writing fresh profile.", profilePath);
            return null;
        }
    }

    private static double Percentile(List<float> values, double percentile)
    {
        if (values.Count == 0)
            return 0;
        float[] sorted = values.ToArray();
        Array.Sort(sorted);
        double position = (sorted.Length - 1) * percentile;
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(sorted.Length - 1, lower + 1);
        return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
    }

    internal sealed record SegmentEmbedding(
        SpeakerEnrollmentCondition Condition,
        int SegmentIndex,
        float[] Embedding,
        SpeakerEnrollmentSegmentQuality Quality,
        IReadOnlyList<float[]> SpeechRuns);

    internal sealed record BankBuildResult(
        SpeakerPrototypeBank Bank,
        IReadOnlyList<SegmentEmbedding> Retained,
        IReadOnlyList<SegmentEmbedding> Discarded,
        double PairwiseMedian,
        double PairwiseP10,
        double WithinSpeakerSpread);
}
