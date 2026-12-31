using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.Speaker.Profiles;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>
/// Builds prototype banks (MAD + LOOCV outlier removal, farthest-point prototype selection),
/// scores independent confirmation segments via <see cref="SpeakerOfflineEvaluator.ConfirmSpeechRuns"/>,
/// validates existing profiles, and atomically merges &amp; persists owner speaker profiles.
/// </summary>
internal sealed class SpeakerProfileBuilder
{
    private const float DuplicateDirectionDistanceTolerance = 1e-6f;

    private readonly IStreamingSpeakerService _speaker;
    private readonly SpeakerEnrollmentOptions _options;
    private readonly IdentityCaptureDescriptor? _descriptor;
    private readonly VoiceAssistantSpeakerOptions? _speakerOptions;
    private readonly TimeProvider _timeProvider;
    private readonly ILogger _logger;

    public SpeakerProfileBuilder(
        IStreamingSpeakerService speaker,
        SpeakerEnrollmentOptions options,
        IdentityCaptureDescriptor? descriptor = null,
        VoiceAssistantSpeakerOptions? speakerOptions = null,
        ILogger? logger = null,
        TimeProvider? timeProvider = null)
    {
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _descriptor = descriptor;
        _speakerOptions = speakerOptions;
        _timeProvider = timeProvider ?? TimeProvider.System;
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

    public bool HasUsableProfile(string registryDirectory, string userId, bool requireDoubleTalkBank)
    {
        if (_descriptor is null)
            throw new InvalidOperationException("IdentityCaptureDescriptor is required to check profile usability.");
        try
        {
            IReadOnlyList<AssistantUserProfile> users = SpeakerRegistryStore.LoadUsers(registryDirectory);
            if (!users.Any(u => u.IsEnabled && string.Equals(u.UserId, userId, StringComparison.Ordinal)))
                return false;

            string profilePath = SpeakerRegistryStore.ResolveUserProfilePath(registryDirectory, userId);
            SpeakerProfile profile = SpeakerProfileStore.Load(_speaker, profilePath, expectedSpeakerId: userId);
            var banks = new List<SpeakerPurposeBank> { SpeakerPurposeBank.CleanNearEnd };
            if (requireDoubleTalkBank)
                banks.Add(SpeakerPurposeBank.DoubleTalkNearEnd);
            _ = SpeakerProfileStore.RequireVariant(profile, _descriptor, banks, profilePath);
            return true;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or UnauthorizedAccessException or ArgumentException)
        {
            return false;
        }
    }

    public bool HasAnyUsableProfile(string registryDirectory, bool requireDoubleTalkBank)
    {
        if (_descriptor is null)
            throw new InvalidOperationException("IdentityCaptureDescriptor is required to check profile usability.");
        try
        {
            IReadOnlyList<AssistantUserProfile> users = SpeakerRegistryStore.LoadUsers(registryDirectory);
            foreach (AssistantUserProfile user in users)
            {
                if (user.IsEnabled && HasUsableProfile(registryDirectory, user.UserId, requireDoubleTalkBank))
                    return true;
            }
            return false;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or UnauthorizedAccessException or ArgumentException)
        {
            return false;
        }
    }

    public IReadOnlyList<AssistantUserProfile> ListRegisteredUsers(string registryDirectory) => SpeakerRegistryStore.LoadUsers(registryDirectory);

    public Task<bool> RemoveUserAsync(string registryDirectory, string userId, CancellationToken ct)
        => SpeakerRegistryStore.RemoveUserAsync(registryDirectory, userId, _timeProvider, ct);

    public IReadOnlyList<SpeakerCollisionWarning> CheckCrossUserCollisions(
        string registryDirectory,
        AssistantUserProfile user,
        SpeakerPrototypeBank cleanBank,
        SpeakerPrototypeBank? doubleTalkBank = null)
    {
        if (!_options.EnableCrossUserCollisionCheck || _descriptor is null || _speakerOptions is null)
            return Array.Empty<SpeakerCollisionWarning>();

        IReadOnlyList<EnrolledSpeakerRecord> peers = SpeakerRegistryStore.LoadCompatiblePeersForCollisionCheck(
            registryDirectory, _speaker, _descriptor, excludedUserId: user.UserId);
        if (peers.Count == 0)
            return Array.Empty<SpeakerCollisionWarning>();

        (_, _, float singleTalkThreshold) = SpeakerDecisionPolicy.ResolveThresholds(_speakerOptions.Thresholds);
        float blockThreshold = Math.Max(1.5f, singleTalkThreshold - _options.CollisionRejectMargin);
        float warnThreshold = blockThreshold - _options.CollisionWarningMargin;

        List<SpeakerCollisionWarning>? warnings = null;
        foreach (EnrolledSpeakerRecord peer in peers)
        {
            float crossZ = float.NegativeInfinity;
            if (peer.Variant.TryGetBank(SpeakerPurposeBank.CleanNearEnd, out SpeakerPrototypeBank? peerClean) && peerClean.IsUsable)
            {
                float cleanCrossZ = SpeakerOfflineEvaluator.ComputeCrossSpeakerSimilarityZ(_speaker, cleanBank, peerClean, _speakerOptions);
                if (float.IsFinite(cleanCrossZ))
                    crossZ = Math.Max(crossZ, cleanCrossZ);
            }

            if (doubleTalkBank is { IsUsable: true }
                && peer.Variant.TryGetBank(SpeakerPurposeBank.DoubleTalkNearEnd, out SpeakerPrototypeBank? peerDt)
                && peerDt.IsUsable)
            {
                float dtCrossZ = SpeakerOfflineEvaluator.ComputeCrossSpeakerSimilarityZ(_speaker, doubleTalkBank, peerDt, _speakerOptions);
                if (float.IsFinite(dtCrossZ))
                    crossZ = Math.Max(crossZ, dtCrossZ);
            }

            if (!float.IsFinite(crossZ))
                continue;

            if (crossZ >= blockThreshold)
            {
                throw new SpeakerEnrollmentException(
                    SpeakerEnrollmentReasonCode.SpeakerCollisionWithExistingUser,
                    $"用户 '{user.DisplayName}' ({user.UserId}) 的声纹与已注册用户 '{peer.User.DisplayName}' ({peer.User.UserId}) 过于接近 " +
                    $"(crossZ={crossZ:F2} >= {blockThreshold:F2})，已拦截注册以防线上串户。",
                    SpeakerEnrollmentStage.BuildingProfile,
                    0);
            }

            if (crossZ >= warnThreshold)
            {
                _logger.LogWarning(
                    "Cross-user voiceprint similarity warning: new={NewUserId}, peer={PeerUserId}, crossZ={CrossZ:F2}, warn={WarnZ:F2}, block={BlockZ:F2}.",
                    user.UserId, peer.User.UserId, crossZ, warnThreshold, blockThreshold);
                (warnings ??= []).Add(new SpeakerCollisionWarning(peer.User.UserId, peer.User.DisplayName, crossZ));
            }
        }

        return warnings is null ? Array.Empty<SpeakerCollisionWarning>() : warnings.AsReadOnly();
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
        VoiceAssistantSpeakerOptions speakerOptions = _speakerOptions
            ?? throw new InvalidOperationException("VoiceAssistantSpeakerOptions is required for confirmation.");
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
        SpeakerDecisionPolicy.ConfirmationEvaluation outcome = SpeakerOfflineEvaluator.ConfirmSpeechRuns(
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
        string registryDirectory,
        AssistantUserProfile user,
        BankBuildResult cleanBank,
        BankBuildResult? doubleTalkBank,
        double cleanConfirmation,
        double doubleTalkConfirmation,
        int retriedSegments,
        CancellationToken ct,
        BankBuildResult? wakeupPhraseBank = null)
    {
        ArgumentNullException.ThrowIfNull(user);
        IdentityCaptureDescriptor descriptor = _descriptor ?? throw new InvalidOperationException("IdentityCaptureDescriptor is required to save profile.");
        VoiceAssistantSpeakerOptions speakerOptions = _speakerOptions
            ?? throw new InvalidOperationException("VoiceAssistantSpeakerOptions is required to save profile.");

        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = cleanBank.Bank,
        };
        if (doubleTalkBank is not null)
            banks[SpeakerPurposeBank.DoubleTalkNearEnd] = doubleTalkBank.Bank;
        if (wakeupPhraseBank is not null && wakeupPhraseBank.Bank.IsUsable)
            banks[SpeakerPurposeBank.WakeupPhrase] = wakeupPhraseBank.Bank;

        SpeakerDecisionPolicy.ValidateBanksForCohort(_speaker, banks, speakerOptions);
        IReadOnlyList<SpeakerCollisionWarning> collisionWarnings = CheckCrossUserCollisions(registryDirectory, user, cleanBank.Bank, doubleTalkBank?.Bank);

        double confirmationMin = doubleTalkBank is null || !double.IsFinite(doubleTalkConfirmation)
            ? cleanConfirmation
            : Math.Min(cleanConfirmation, doubleTalkConfirmation);
        double maxSpread = Math.Max(cleanBank.WithinSpeakerSpread, doubleTalkBank?.WithinSpeakerSpread ?? 0);
        int retainedTotal = cleanBank.Retained.Count + (wakeupPhraseBank?.Retained.Count ?? 0) + (doubleTalkBank?.Retained.Count ?? 0);
        int discardedTotal = cleanBank.Discarded.Count + (wakeupPhraseBank?.Discarded.Count ?? 0) + (doubleTalkBank?.Discarded.Count ?? 0);

        DateTimeOffset now = _timeProvider.GetUtcNow();
        float[] isolatedConditioning = ComputeIsolatedConditioningEmbedding(cleanBank);
        var variant = new SpeakerProfileVariant(
            Guid.NewGuid().ToString("N"),
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            now,
            banks,
            new SpeakerProfileQuality(
                retainedTotal,
                doubleTalkBank is null ? 1 : 2,
                cleanBank.PairwiseP10,
                cleanBank.PairwiseMedian,
                confirmationMin,
                maxSpread),
            ConditioningEmbedding: isolatedConditioning);

        string profilePath = SpeakerRegistryStore.ResolveUserProfilePath(registryDirectory, user.UserId);
        if (SpeakerProfileStore.TryPeekProfileVersion(profilePath, out int existingFormat, out string? existingSchema)
            && existingFormat > SpeakerProfileStore.CurrentFormatVersion)
        {
            _logger.LogWarning(
                "Existing speaker profile '{Path}' uses newer format {FormatVersion} ('{Schema}'); preserving .bak before writing v{CurrentVersion}.",
                profilePath, existingFormat, existingSchema ?? "unknown", SpeakerProfileStore.CurrentFormatVersion);
        }

        SpeakerProfileProvider currentProvider = SpeakerProfileStore.DescribeProvider(_speaker);
        SpeakerProfile? existing = TryLoadCompatibleProfile(profilePath, user.UserId, out bool existingCorrupt);
        SpeakerProfile profile = existing is not null
            ? existing.WithVariant(variant, now, currentProvider)
            : new SpeakerProfile(user.UserId, now, currentProvider, [variant]);
        await SpeakerRegistryStore.UpsertUserAsync(
            registryDirectory,
            _speaker,
            user,
            profile,
            _timeProvider,
            ct,
            forceCorruptBackup: existingCorrupt).ConfigureAwait(false);

        _logger.LogInformation(
            "User speaker profile saved: userId={UserId}, path={Path}, fingerprint={Fingerprint}, clean={Clean}, doubleTalk={DoubleTalk}, " +
            "retried={Retried}, discarded={Discarded}, confirmationMin={ConfirmationMin:F4}, collisionWarnings={Warnings}.",
            user.UserId, profilePath, descriptor.FrontendFingerprint, cleanBank.Bank.Prototypes.Count,
            doubleTalkBank?.Bank.Prototypes.Count ?? 0, retriedSegments, discardedTotal, confirmationMin, collisionWarnings.Count);

        return new SpeakerEnrollmentResult(
            user.UserId,
            user.DisplayName,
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
            speakerOptions.Thresholds,
            wakeupPhraseBank?.Bank.Prototypes.Count ?? 0,
            wakeupPhraseBank?.Retained.Count ?? 0,
            collisionWarnings);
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

    private SpeakerProfile? TryLoadCompatibleProfile(string profilePath, string expectedUserId, out bool existingCorrupt)
    {
        existingCorrupt = false;
        if (!File.Exists(profilePath))
            return null;

        try
        {
            return SpeakerProfileStore.Load(_speaker, profilePath, expectedUserId);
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
