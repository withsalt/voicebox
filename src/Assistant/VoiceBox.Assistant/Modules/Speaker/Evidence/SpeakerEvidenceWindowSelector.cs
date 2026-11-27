using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Shared hop-aligned window geometry on the speaker identity timeline. Both verification readers
/// and speech-gated prefetch use this single geometry formula so every caller names identical cache keys.
/// </summary>
internal sealed class SpeakerEvidenceWindowSelector
{
    private readonly SpeakerVerificationPolicy _policy;

    public SpeakerEvidenceWindowSelector(SpeakerVerificationPolicy policy) => _policy = policy ?? throw new ArgumentNullException(nameof(policy));

    public int WindowSamples => _policy.WindowSamples;

    public int HopSamples => _policy.HopSamples;

    /// <summary>
    /// Computes hop-aligned candidate window bounds and the target <see cref="SpeakerWindowGeometry.RequiredEvidenceEnd"/>
    /// position used by caller timing protocols (such as Wakeup). The target position is independent
    /// of actual ranked window selection.
    /// </summary>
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

    /// <summary>
    /// Target sample end at which <paramref name="windowCount"/> contiguous hop-aligned windows would
    /// be covered. Preserves the Wakeup focus-centered target formula and Recent candidate-start formula.
    /// </summary>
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
}
