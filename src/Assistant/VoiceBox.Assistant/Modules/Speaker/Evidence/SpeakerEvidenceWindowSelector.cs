using System.Buffers;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Shared hop-aligned window geometry and selection on the speaker identity timeline. Both
/// verification readers and speech-gated prefetch use this single geometry formula so every caller
/// names identical cache keys.
/// </summary>
internal sealed class SpeakerEvidenceWindowSelector
{
    private const int StackCandidateLimit = 64;

    private readonly SpeakerVerificationPolicy _policy;

    public SpeakerEvidenceWindowSelector(SpeakerVerificationPolicy policy) => _policy = policy ?? throw new ArgumentNullException(nameof(policy));

    public int WindowSamples => _policy.WindowSamples;

    public int HopSamples => _policy.HopSamples;

    public SpeakerWindowGeometry ComputeGeometry(
        in SpeakerEvidenceQuery query,
        int windowCount,
        long segmentOrigin,
        long retainedEnd,
        bool useFocusForRequiredEvidenceEnd)
    {
        long earliestWindowStart = AlignUp(query.CandidateStartSample, segmentOrigin, _policy.HopSamples);
        long availableEnd = Math.Min(query.CandidateEndSampleExclusive, retainedEnd);
        int retainedCandidateWindowCount = ComputeAvailableWindowCount(earliestWindowStart, availableEnd, int.MaxValue);
        long requiredEvidenceEnd = ComputeRequiredEvidenceEnd(in query, windowCount, segmentOrigin, useFocusForRequiredEvidenceEnd);
        return new SpeakerWindowGeometry(earliestWindowStart, retainedCandidateWindowCount, requiredEvidenceEnd);
    }

    public long ComputeRequiredEvidenceEnd(in SpeakerEvidenceQuery query, int windowCount, long segmentOrigin, bool useFocus)
    {
        long coverage = checked(_policy.WindowSamples + (long)(windowCount - 1) * _policy.HopSamples);
        long desiredStart = query.CandidateStartSample;
        if (useFocus && query.HasFocusInterval)
        {
            long focusCenter = checked(query.FocusStartSample + (query.FocusEndSampleExclusive - query.FocusStartSample) / 2);
            desiredStart = Math.Max(focusCenter - coverage / 2, query.CandidateStartSample);
        }

        long alignedStart = AlignUp(desiredStart, segmentOrigin, _policy.HopSamples);
        return checked(alignedStart + coverage);
    }

    /// <summary>All complete hop-aligned windows whose end lies in <c>(afterEnd, retainedEnd]</c>, newest last.</summary>
    public int EnumerateCompleteWindowEnds(long segmentOrigin, long afterEnd, long retainedEnd, Span<long> destination)
    {
        long firstEnd = checked(segmentOrigin + _policy.WindowSamples);
        if (retainedEnd < firstEnd)
            return 0;
        long lastEnd = firstEnd + (retainedEnd - firstEnd) / _policy.HopSamples * _policy.HopSamples;
        int count = 0;
        for (long end = lastEnd; end > afterEnd && end >= firstEnd && count < destination.Length; end -= _policy.HopSamples)
            destination[count++] = end;
        destination.Slice(0, count).Reverse();
        return count;
    }

    /// <summary>
    /// Selects candidate windows in chronological order: wakeup candidates rank by speech coverage
    /// (breaking ties by focus midpoint); recent candidates pick the newest non-ineligible windows.
    /// </summary>
    public int SelectWindows(
        in SpeakerEvidenceQuery query,
        int targetWindowCount,
        in SpeakerWindowGeometry geometry,
        SpeakerAudioTimelineBuffer timeline,
        SpeakerEvidenceCache cache,
        Span<SpeakerSampleRange> destination,
        out int skippedIneligible,
        out long latestEvaluatedWindowStart)
    {
        skippedIneligible = 0;
        latestEvaluatedWindowStart = -1;
        int totalComplete = geometry.RetainedCandidateWindowCount;
        int maxPick = Math.Min(targetWindowCount, destination.Length);
        if (totalComplete <= 0 || maxPick <= 0)
            return 0;

        bool isWakeup = query.Purpose == SpeakerVerificationPurpose.Wakeup;
        WindowCandidate[]? rented = null;
        Span<WindowCandidate> candidates = totalComplete <= StackCandidateLimit
            ? stackalloc WindowCandidate[totalComplete]
            : (rented = ArrayPool<WindowCandidate>.Shared.Rent(totalComplete)).AsSpan(0, totalComplete);
        try
        {
            PopulateCandidates(in query, in geometry, isWakeup, timeline, cache, candidates, out latestEvaluatedWindowStart);
            if (isWakeup)
                return SelectWakeupWindows(in query, maxPick, candidates, destination);

            int selectedCount = SelectRecentWindows(maxPick, candidates, destination);
            skippedIneligible = CountSkippedRecentIneligible(candidates, destination.Slice(0, selectedCount), targetWindowCount);
            return selectedCount;
        }
        finally
        {
            if (rented is not null)
                ArrayPool<WindowCandidate>.Shared.Return(rented);
        }
    }

    private void PopulateCandidates(
        in SpeakerEvidenceQuery query,
        in SpeakerWindowGeometry geometry,
        bool computeSpeechCoverage,
        SpeakerAudioTimelineBuffer timeline,
        SpeakerEvidenceCache cache,
        Span<WindowCandidate> candidates,
        out long latestEvaluatedWindowStart)
    {
        latestEvaluatedWindowStart = -1;
        int windowSamples = _policy.WindowSamples;
        int hopSamples = _policy.HopSamples;
        for (int i = 0; i < candidates.Length; i++)
        {
            long start = checked(geometry.EarliestWindowStart + (long)i * hopSamples);
            long end = checked(start + windowSamples);
            bool cachedHit = cache.TryGet(query.StreamEpoch, start, end, out SpeakerWindowEvidence cached);
            if (cachedHit)
                latestEvaluatedWindowStart = start;
            bool knownIneligible = cachedHit && cached.Kind == SpeakerWindowEvidenceKind.Ineligible;
            if (!computeSpeechCoverage)
            {
                candidates[i] = new WindowCandidate(start, end, 0, knownIneligible, false);
                continue;
            }

            if (cachedHit)
            {
                candidates[i] = new WindowCandidate(start, end, cached.Quality.SpeechRatio, knownIneligible, true);
                continue;
            }

            if (timeline.TryCountSpeechSamples(query.StreamEpoch, start, end, _policy.MinFrameRms, out int windowSpeech, out _))
                candidates[i] = new WindowCandidate(start, end, windowSpeech / (double)(end - start), false, true);
            else
                candidates[i] = new WindowCandidate(start, end, -1, false, false);
        }
    }

    private static int SelectWakeupWindows(
        in SpeakerEvidenceQuery query,
        int maxPick,
        ReadOnlySpan<WindowCandidate> candidates,
        Span<SpeakerSampleRange> destination)
    {
        long focusCenter = query.HasFocusInterval
            ? checked(query.FocusStartSample + (query.FocusEndSampleExclusive - query.FocusStartSample) / 2)
            : query.CandidateStartSample;
        Span<RankedCandidate> best = stackalloc RankedCandidate[maxPick];
        int bestCount = 0;

        for (int i = 0; i < candidates.Length; i++)
        {
            ref readonly WindowCandidate descriptor = ref candidates[i];
            if (!descriptor.IsSpeechRatioKnown || descriptor.SpeechRatio < 0)
                continue;

            var candidate = new RankedCandidate(
                new SpeakerSampleRange(descriptor.StartSample, descriptor.EndSampleExclusive),
                descriptor.SpeechRatio,
                Math.Abs(descriptor.EndSampleExclusive - focusCenter));
            int insert = 0;
            while (insert < bestCount && IsBetter(in best[insert], in candidate))
                insert++;

            if (insert >= best.Length)
                continue;

            int newCount = Math.Min(bestCount + 1, best.Length);
            for (int j = newCount - 1; j > insert; j--)
                best[j] = best[j - 1];
            best[insert] = candidate;
            bestCount = newCount;
        }

        for (int i = 0; i < bestCount; i++)
            destination[i] = best[i].Range;
        for (int i = 1; i < bestCount; i++)
        {
            SpeakerSampleRange value = destination[i];
            int j = i - 1;
            while (j >= 0 && destination[j].EndSampleExclusive > value.EndSampleExclusive)
            {
                destination[j + 1] = destination[j];
                j--;
            }
            destination[j + 1] = value;
        }

        return bestCount;
    }

    private static int SelectRecentWindows(int maxPick, ReadOnlySpan<WindowCandidate> candidates, Span<SpeakerSampleRange> destination)
    {
        int picked = 0;
        for (int i = candidates.Length - 1; i >= 0 && picked < maxPick; i--)
        {
            ref readonly WindowCandidate descriptor = ref candidates[i];
            if (descriptor.IsKnownIneligible)
                continue;
            destination[picked++] = new SpeakerSampleRange(descriptor.StartSample, descriptor.EndSampleExclusive);
        }

        destination.Slice(0, picked).Reverse();
        return picked;
    }

    private static int CountSkippedRecentIneligible(ReadOnlySpan<WindowCandidate> candidates, ReadOnlySpan<SpeakerSampleRange> selected, int targetWindowCount)
    {
        bool scannedAll = selected.Length < targetWindowCount || selected.IsEmpty;
        long oldestSelectedStart = scannedAll ? long.MinValue : selected[0].StartSample;
        int skipped = 0;
        for (int i = candidates.Length - 1; i >= 0; i--)
        {
            ref readonly WindowCandidate descriptor = ref candidates[i];
            if (!scannedAll && descriptor.StartSample <= oldestSelectedStart)
                break;
            if (descriptor.IsKnownIneligible)
                skipped++;
        }

        return skipped;
    }

    private int ComputeAvailableWindowCount(long firstWindowStart, long availableEnd, int maximum)
    {
        long firstWindowEnd = checked(firstWindowStart + _policy.WindowSamples);
        if (availableEnd < firstWindowEnd)
            return 0;

        long count = (availableEnd - firstWindowEnd) / _policy.HopSamples + 1;
        return checked((int)Math.Min(count, maximum));
    }

    internal static long AlignUp(long value, long origin, int step)
    {
        long relative = checked(value - origin);
        if (relative <= 0)
            return origin;
        long remainder = relative % step;
        return remainder == 0 ? value : checked(value + step - remainder);
    }

    private static bool IsBetter(in RankedCandidate left, in RankedCandidate right)
        => left.SpeechRatio > right.SpeechRatio || (left.SpeechRatio == right.SpeechRatio && left.FocusDistance <= right.FocusDistance);

    private readonly record struct WindowCandidate(long StartSample, long EndSampleExclusive, double SpeechRatio, bool IsKnownIneligible, bool IsSpeechRatioKnown);

    private readonly record struct RankedCandidate(SpeakerSampleRange Range, double SpeechRatio, long FocusDistance);
}
