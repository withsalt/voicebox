using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Selects the newest complete windows of a candidate while skipping only windows already cached
/// as <see cref="SpeakerWindowEvidenceKind.Ineligible"/>. Unknown windows are retained so the
/// caller can schedule them. Output is ordered chronologically (oldest first).
/// </summary>
internal sealed class RecentSpeechWindowSelectionStrategy : ISpeakerWindowSelectionStrategy
{
    public bool RequiresSpeechCoverage => false;

    public bool UsesFocusForRequiredEvidenceEnd => false;

    public int SelectWindows(in SpeakerWindowSelectionRequest request, ReadOnlySpan<SpeakerWindowDescriptor> candidates, Span<SpeakerSampleRange> destination)
    {
        int maxPick = Math.Min(request.TargetWindowCount, destination.Length);
        if (maxPick <= 0 || candidates.IsEmpty)
            return 0;

        int picked = 0;
        for (int i = candidates.Length - 1; i >= 0 && picked < maxPick; i--)
        {
            ref readonly SpeakerWindowDescriptor descriptor = ref candidates[i];
            if (descriptor.IsKnownIneligible)
                continue;

            destination[picked++] = new SpeakerSampleRange(descriptor.StartSample, descriptor.EndSampleExclusive);
        }

        destination.Slice(0, picked).Reverse();
        return picked;
    }
}
