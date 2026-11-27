using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Selects complete wakeup windows ranked by speech coverage, using distance from the focus
/// midpoint (or candidate start when no focus is present) as a stable tie-breaker, then emits
/// the chosen windows in chronological ascending order.
/// </summary>
internal sealed class WakeupSpeechWindowSelectionStrategy : ISpeakerWindowSelectionStrategy
{
    public bool RequiresSpeechCoverage => true;

    public bool UsesFocusForRequiredEvidenceEnd => true;

    public int SelectWindows(in SpeakerWindowSelectionRequest request, ReadOnlySpan<SpeakerWindowDescriptor> candidates, Span<SpeakerSampleRange> destination)
    {
        int maxPick = Math.Min(request.TargetWindowCount, destination.Length);
        if (maxPick <= 0 || candidates.IsEmpty)
            return 0;

        long focusCenter = request.HasFocusInterval
            ? checked(request.FocusStartSample + (request.FocusEndSampleExclusive - request.FocusStartSample) / 2)
            : request.CandidateStartSample;
        Span<RankedCandidate> best = stackalloc RankedCandidate[maxPick];
        int bestCount = 0;

        for (int i = 0; i < candidates.Length; i++)
        {
            ref readonly SpeakerWindowDescriptor descriptor = ref candidates[i];
            if (!descriptor.IsSpeechRatioKnown || descriptor.SpeechRatio < 0)
                continue;

            var candidate = new RankedCandidate(
                new SpeakerSampleRange(descriptor.StartSample, descriptor.EndSampleExclusive),
                descriptor.SpeechRatio,
                Distance(descriptor.EndSampleExclusive, focusCenter));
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

    private static bool IsBetter(in RankedCandidate left, in RankedCandidate right)
        => left.SpeechRatio > right.SpeechRatio || (left.SpeechRatio == right.SpeechRatio && left.FocusDistance <= right.FocusDistance);

    private static long Distance(long value, long target) => value >= target ? value - target : target - value;

    private readonly record struct RankedCandidate(SpeakerSampleRange Range, double SpeechRatio, long FocusDistance);
}
