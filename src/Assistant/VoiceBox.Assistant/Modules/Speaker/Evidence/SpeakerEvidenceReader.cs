using System.Buffers;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Extensions;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Reads and validates timeline, cache, prior, active-job, and prefix facts for one evaluation
/// pass, invoking the purpose's window selection strategy without submitting any inference work.
/// </summary>
internal sealed class SpeakerEvidenceReader
{
    private const int StackWindowDescriptorLimit = 64;

    private readonly SpeakerVerificationPolicy _policy;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> _banks;
    private readonly SpeakerAudioTimelineBuffer _timeline;
    private readonly SpeakerEvidenceCache _cache;
    private readonly SpeakerEvidenceWindowSelector _windows;
    private readonly SpeakerInferenceScheduler _scheduler;
    private readonly RecentOwnerMatchState _recentOwnerMatch;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly ISpeakerWindowSelectionStrategy _wakeupStrategy;
    private readonly ISpeakerWindowSelectionStrategy _recentStrategy;

    public SpeakerEvidenceReader(
        SpeakerVerificationPolicy policy,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks,
        SpeakerAudioTimelineBuffer timeline,
        SpeakerEvidenceCache cache,
        SpeakerEvidenceWindowSelector windows,
        SpeakerInferenceScheduler scheduler,
        RecentOwnerMatchState recentOwnerMatch,
        SpeakerVerificationDiagnostics diagnostics,
        ISpeakerWindowSelectionStrategy wakeupStrategy,
        ISpeakerWindowSelectionStrategy recentStrategy)
    {
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        _banks = banks ?? throw new ArgumentNullException(nameof(banks));
        _timeline = timeline ?? throw new ArgumentNullException(nameof(timeline));
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        _windows = windows ?? throw new ArgumentNullException(nameof(windows));
        _scheduler = scheduler ?? throw new ArgumentNullException(nameof(scheduler));
        _recentOwnerMatch = recentOwnerMatch ?? throw new ArgumentNullException(nameof(recentOwnerMatch));
        _diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
        _wakeupStrategy = wakeupStrategy ?? throw new ArgumentNullException(nameof(wakeupStrategy));
        _recentStrategy = recentStrategy ?? throw new ArgumentNullException(nameof(recentStrategy));
    }

    public SpeakerEvidenceReadSnapshot Read(in SpeakerEvidenceQuery query, bool recordCacheDiagnostics)
    {
        SpeakerPurposePolicy purposePolicy = _policy.Get(query.Purpose);
        SpeakerPurposeCompletionMode completionMode = ResolveCompletionMode(query.Purpose);
        ISpeakerWindowSelectionStrategy strategy = ResolveStrategy(query.Purpose);

        if (!purposePolicy.Enabled)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.NotReady);
        if (!_banks.TryGetValue(query.Purpose.Bank(), out SpeakerPrototypeBank? bank) || bank is null)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.MissingPurposeBank);
        if (query.CandidateEndSampleExclusive <= query.CandidateStartSample)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.CandidateRangeInvalid);
        if (query.HasFocusInterval && (query.FocusStartSample < query.CandidateStartSample || query.FocusEndSampleExclusive > query.CandidateEndSampleExclusive))
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.CandidateRangeInvalid);

        if (!_timeline.TryGetBounds(out long epoch, out long segmentStart, out long retainedStart, out long retainedEnd))
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.NotReady);

        RecentOwnerMatchSnapshot prior = _recentOwnerMatch.CaptureSnapshot(epoch);
        if (query.StreamEpoch != epoch)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.StreamEpochMismatch);
        if (query.CandidateStartSample < retainedStart)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.AudioExpired);
        if (query.CandidateStartSample < segmentStart)
            return Failed(purposePolicy, completionMode, SpeakerVerificationReason.TimelineGap);

        long availableEnd = Math.Min(query.CandidateEndSampleExclusive, retainedEnd);
        bool ringCaughtUp = retainedEnd >= query.CandidateEndSampleExclusive;
        int speechSamples = 0;
        if (availableEnd > query.CandidateStartSample &&
            !_timeline.TryCountSpeechSamples(
                query.StreamEpoch,
                query.CandidateStartSample,
                availableEnd,
                _policy.MinFrameRms,
                out speechSamples,
                out SpeakerTimelineFailure speechFailure))
        {
            return Failed(purposePolicy, completionMode, SpeakerInferenceScheduler.MapTimelineFailure(speechFailure));
        }

        SpeakerWindowGeometry geometry = _windows.ComputeGeometry(
            in query,
            purposePolicy.WindowCount,
            segmentStart,
            retainedEnd,
            strategy.UsesFocusForRequiredEvidenceEnd);
        Span<SpeakerSampleRange> selectedWindows = stackalloc SpeakerSampleRange[Math.Max(1, purposePolicy.WindowCount)];
        int selectedCount = SelectWindows(
            in query,
            purposePolicy,
            strategy,
            in geometry,
            selectedWindows,
            out int skippedIneligible,
            out long latestEvaluatedWindowStart);

        SpeakerPurposeBank bankKind = query.Purpose.Bank();
        SpeakerEvidenceSummary summary = SummarizeEvidence(
            in query,
            purposePolicy,
            bankKind,
            completionMode,
            selectedWindows.Slice(0, selectedCount),
            skippedIneligible,
            latestEvaluatedWindowStart,
            recordCacheDiagnostics);
        _scheduler.TryGetPendingWindow(query.CandidateId, out SpeakerSampleRange activeCandidateJob);

        var progress = new SpeakerCandidateProgress(
            query.InputComplete,
            ringCaughtUp,
            speechSamples,
            speechSamples >= purposePolicy.MinimumSpeechSamples,
            selectedCount,
            purposePolicy.WindowCount,
            geometry.RequiredEvidenceEnd,
            query.HasFocusInterval,
            query.StrongUpstreamEvidence,
            prior.AppliesTo(in query, purposePolicy),
            activeCandidateJob);
        return new SpeakerEvidenceReadSnapshot(purposePolicy, completionMode, SpeakerVerificationReason.None, prior.RunGeneration, progress, summary);
    }

    private int SelectWindows(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy purposePolicy,
        ISpeakerWindowSelectionStrategy strategy,
        in SpeakerWindowGeometry geometry,
        Span<SpeakerSampleRange> destination,
        out int skippedIneligible,
        out long latestEvaluatedWindowStart)
    {
        skippedIneligible = 0;
        latestEvaluatedWindowStart = -1;
        int totalComplete = geometry.RetainedCandidateWindowCount;
        if (totalComplete <= 0)
            return 0;

        SpeakerWindowDescriptor[]? rented = null;
        Span<SpeakerWindowDescriptor> descriptors = totalComplete <= StackWindowDescriptorLimit
            ? stackalloc SpeakerWindowDescriptor[totalComplete]
            : (rented = ArrayPool<SpeakerWindowDescriptor>.Shared.Rent(totalComplete)).AsSpan(0, totalComplete);
        try
        {
            PopulateDescriptors(in query, in geometry, strategy.RequiresSpeechCoverage, descriptors, out latestEvaluatedWindowStart);
            var request = new SpeakerWindowSelectionRequest(
                query.CandidateStartSample,
                query.CandidateEndSampleExclusive,
                query.HasFocusInterval,
                query.FocusStartSample,
                query.FocusEndSampleExclusive,
                purposePolicy.WindowCount);
            int selectedCount = strategy.SelectWindows(in request, descriptors, destination);
            if (!strategy.RequiresSpeechCoverage)
                skippedIneligible = CountSkippedRecentIneligible(descriptors, destination.Slice(0, selectedCount), purposePolicy.WindowCount);
            return selectedCount;
        }
        finally
        {
            if (rented is not null)
                ArrayPool<SpeakerWindowDescriptor>.Shared.Return(rented);
        }
    }

    private static int CountSkippedRecentIneligible(
        ReadOnlySpan<SpeakerWindowDescriptor> descriptors,
        ReadOnlySpan<SpeakerSampleRange> selected,
        int targetWindowCount)
    {
        bool scannedAll = selected.Length < targetWindowCount || selected.IsEmpty;
        long oldestSelectedStart = scannedAll ? long.MinValue : selected[0].StartSample;
        int skipped = 0;
        for (int i = descriptors.Length - 1; i >= 0; i--)
        {
            ref readonly SpeakerWindowDescriptor descriptor = ref descriptors[i];
            if (!scannedAll && descriptor.StartSample <= oldestSelectedStart)
                break;
            if (descriptor.IsKnownIneligible)
                skipped++;
        }

        return skipped;
    }

    private void PopulateDescriptors(
        in SpeakerEvidenceQuery query,
        in SpeakerWindowGeometry geometry,
        bool computeSpeechCoverage,
        Span<SpeakerWindowDescriptor> descriptors,
        out long latestEvaluatedWindowStart)
    {
        latestEvaluatedWindowStart = -1;
        int windowSamples = _policy.WindowSamples;
        int hopSamples = _policy.HopSamples;
        for (int i = 0; i < descriptors.Length; i++)
        {
            long start = checked(geometry.EarliestWindowStart + (long)i * hopSamples);
            long end = checked(start + windowSamples);
            bool cachedHit = _cache.TryGet(query.StreamEpoch, start, end, out SpeakerWindowEvidence cached);
            if (cachedHit)
                latestEvaluatedWindowStart = start;
            bool knownIneligible = cachedHit && cached.Kind == SpeakerWindowEvidenceKind.Ineligible;
            if (!computeSpeechCoverage)
            {
                descriptors[i] = new SpeakerWindowDescriptor(start, end, 0, knownIneligible, false);
                continue;
            }

            if (cachedHit)
            {
                descriptors[i] = new SpeakerWindowDescriptor(start, end, cached.Quality.SpeechRatio, knownIneligible, true);
                continue;
            }

            if (_timeline.TryCountSpeechSamples(query.StreamEpoch, start, end, _policy.MinFrameRms, out int windowSpeech, out _))
            {
                descriptors[i] = new SpeakerWindowDescriptor(start, end, windowSpeech / (double)(end - start), false, true);
            }
            else
            {
                descriptors[i] = new SpeakerWindowDescriptor(start, end, -1, false, false);
            }
        }
    }

    private SpeakerEvidenceSummary SummarizeEvidence(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy policy,
        SpeakerPurposeBank bankKind,
        SpeakerPurposeCompletionMode completionMode,
        ReadOnlySpan<SpeakerSampleRange> selectedWindows,
        int skippedIneligible,
        long latestEvaluatedWindowStart,
        bool recordCacheDiagnostics)
    {
        int matched = 0, rejected = 0, ambiguous = 0, missing = 0, ineligible = skippedIneligible, failed = 0;
        bool hasBestScore = false;
        SpeakerWindowScore bestWindowScore = default;
        bool hasLatestScored = false;
        bool latestScoredMatched = false;
        bool latestScoredHighConfidence = false;
        SpeakerSampleRange latestScoredRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange firstMatchedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange latestMatchedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange firstRejectedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange latestRejectedRange = SpeakerSampleRange.Empty;
        SpeakerSampleRange nextMissingWindow = SpeakerSampleRange.Empty;
        SpeakerVerificationReason latestFailure = SpeakerVerificationReason.None;

        for (int i = 0; i < selectedWindows.Length; i++)
        {
            SpeakerSampleRange range = selectedWindows[i];
            if (!_cache.TryGet(query.StreamEpoch, range.StartSample, range.EndSampleExclusive, out SpeakerWindowEvidence evidence))
            {
                if (recordCacheDiagnostics)
                    _diagnostics.RecordCacheMiss();
                missing++;
                if (!nextMissingWindow.IsValid)
                    nextMissingWindow = range;
                continue;
            }

            if (recordCacheDiagnostics)
                _diagnostics.RecordCacheHit();

            switch (evidence.Kind)
            {
                case SpeakerWindowEvidenceKind.Scored when evidence.TryGetScore(bankKind, out SpeakerWindowScore score):
                    hasLatestScored = true;
                    latestScoredRange = range;
                    latestScoredMatched = false;
                    latestScoredHighConfidence = false;
                    if (!hasBestScore || score.Reported > bestWindowScore.Reported)
                    {
                        hasBestScore = true;
                        bestWindowScore = score;
                    }

                    if (SpeakerProfileMatcher.IsMatch(in score, policy.Threshold))
                    {
                        matched++;
                        if (!firstMatchedRange.IsValid)
                            firstMatchedRange = range;
                        latestMatchedRange = range;
                        latestScoredMatched = true;
                        latestScoredHighConfidence = SpeakerProfileMatcher.IsHighConfidence(in score, policy.Threshold, policy.HighConfidenceThreshold);
                    }
                    else if (SpeakerProfileMatcher.IsRejected(in score, policy.Threshold, policy.IndeterminateScoreMargin))
                    {
                        rejected++;
                        if (!firstRejectedRange.IsValid)
                            firstRejectedRange = range;
                        latestRejectedRange = range;
                    }
                    else
                    {
                        ambiguous++;
                    }
                    break;

                case SpeakerWindowEvidenceKind.Scored:
                    // Embedding exists, but the required purpose bank was not usable at scoring time.
                    failed++;
                    latestFailure = SpeakerVerificationReason.MissingPurposeBank;
                    break;

                case SpeakerWindowEvidenceKind.Ineligible:
                    // Silence or non-speech cannot prove another identity; it is excluded from votes.
                    ineligible++;
                    break;

                default:
                    failed++;
                    latestFailure = evidence.Reason;
                    break;
            }
        }

        SpeakerPrefixObservation prefix = ReadPrefixObservation(in query, policy, bankKind, completionMode);
        return new SpeakerEvidenceSummary(
            matched,
            rejected,
            ambiguous,
            missing,
            ineligible,
            failed,
            hasBestScore,
            bestWindowScore,
            hasLatestScored,
            latestScoredMatched,
            latestScoredHighConfidence,
            latestScoredRange,
            firstMatchedRange,
            latestMatchedRange,
            firstRejectedRange,
            latestRejectedRange,
            nextMissingWindow,
            latestFailure,
            prefix,
            latestEvaluatedWindowStart);
    }

    private SpeakerPrefixObservation ReadPrefixObservation(
        in SpeakerEvidenceQuery query,
        SpeakerPurposePolicy policy,
        SpeakerPurposeBank bankKind,
        SpeakerPurposeCompletionMode completionMode)
    {
        if (!_policy.PrefixHighConfidenceEnabled || completionMode == SpeakerPurposeCompletionMode.SlidingDeferred)
            return SpeakerPrefixObservation.NotApplicable;

        long speechStart = query.HasFocusInterval ? query.FocusStartSample : query.CandidateStartSample;
        long prefixEnd = checked(speechStart + _policy.PrefixHighConfidenceSamples);
        if (prefixEnd > query.CandidateEndSampleExclusive)
            return SpeakerPrefixObservation.NotApplicable;

        var range = new SpeakerSampleRange(speechStart, prefixEnd);
        SpeakerTimelineFailure timelineFailure = _timeline.Classify(query.StreamEpoch, speechStart, prefixEnd);
        if (timelineFailure == SpeakerTimelineFailure.NotYetAvailable)
            return new SpeakerPrefixObservation(SpeakerPrefixObservationState.WaitingForAudio, range, default, false, SpeakerVerificationReason.WaitingForEvidence);
        if (timelineFailure != SpeakerTimelineFailure.None)
            return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Unavailable, range, default, false, SpeakerInferenceScheduler.MapTimelineFailure(timelineFailure));

        if (!_cache.TryGet(query.StreamEpoch, speechStart, prefixEnd, out SpeakerWindowEvidence evidence))
            return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Missing, range, default, false, SpeakerVerificationReason.None);

        switch (evidence.Kind)
        {
            case SpeakerWindowEvidenceKind.Scored when evidence.TryGetScore(bankKind, out SpeakerWindowScore score):
                bool highConfidence = SpeakerProfileMatcher.IsHighConfidence(in score, policy.Threshold, policy.HighConfidenceThreshold);
                return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Scored, range, score, highConfidence, SpeakerVerificationReason.None);

            case SpeakerWindowEvidenceKind.Scored:
                return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Failed, range, default, false, SpeakerVerificationReason.MissingPurposeBank);

            case SpeakerWindowEvidenceKind.Ineligible:
                return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Ineligible, range, default, false, evidence.Reason);

            default:
                return new SpeakerPrefixObservation(SpeakerPrefixObservationState.Failed, range, default, false, evidence.Reason);
        }
    }

    private ISpeakerWindowSelectionStrategy ResolveStrategy(SpeakerVerificationPurpose purpose)
        => purpose == SpeakerVerificationPurpose.Wakeup ? _wakeupStrategy : _recentStrategy;

    internal static SpeakerPurposeCompletionMode ResolveCompletionMode(SpeakerVerificationPurpose purpose)
        => purpose switch
        {
            SpeakerVerificationPurpose.Wakeup => SpeakerPurposeCompletionMode.FixedCandidate,
            SpeakerVerificationPurpose.BargeInCommand => SpeakerPurposeCompletionMode.SlidingRealtime,
            SpeakerVerificationPurpose.SingleTalk => SpeakerPurposeCompletionMode.SlidingDeferred,
            _ => throw new ArgumentOutOfRangeException(nameof(purpose), purpose, null),
        };

    private static SpeakerEvidenceReadSnapshot Failed(SpeakerPurposePolicy policy, SpeakerPurposeCompletionMode completionMode, SpeakerVerificationReason reason)
        => new(policy, completionMode, reason, 0, default, default);
}
