using VoiceBox.Assistant.Modules.Speaker.Evidence;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// Pure tests for <see cref="WakeupSpeechWindowSelectionStrategy"/>,
/// <see cref="RecentSpeechWindowSelectionStrategy"/>, and shared hop-aligned geometry in
/// <see cref="SpeakerEvidenceWindowSelector"/>.
/// </summary>
public sealed class SpeakerWindowSelectionTests
{
    [Fact]
    public void WakeupStrategy_PrefersSpeechCoverageOverWideSilentFocus_AndEmitsChronologicalOrder()
    {
        var strategy = new WakeupSpeechWindowSelectionStrategy();
        // Wide KWS focus centered at 12800 is mostly silent; speech lives near start and end.
        SpeakerWindowDescriptor[] candidates =
        [
            new(0, 8000, SpeechRatio: 0.90, IsKnownIneligible: false, IsSpeechRatioKnown: true),
            new(1600, 9600, SpeechRatio: 0.10, IsKnownIneligible: false, IsSpeechRatioKnown: true),
            new(3200, 11200, SpeechRatio: 0.05, IsKnownIneligible: false, IsSpeechRatioKnown: true),
            new(4800, 12800, SpeechRatio: 0.05, IsKnownIneligible: false, IsSpeechRatioKnown: true),
            new(6400, 14400, SpeechRatio: 0.85, IsKnownIneligible: false, IsSpeechRatioKnown: true),
            new(8000, 16000, SpeechRatio: 0.95, IsKnownIneligible: false, IsSpeechRatioKnown: true),
        ];
        var request = new SpeakerWindowSelectionRequest(0, 16000, HasFocusInterval: true, FocusStartSample: 4800, FocusEndSampleExclusive: 20800, TargetWindowCount: 3);
        Span<SpeakerSampleRange> selected = stackalloc SpeakerSampleRange[3];

        int count = strategy.SelectWindows(in request, candidates, selected);

        Assert.Equal(3, count);
        Assert.Equal(new SpeakerSampleRange(0, 8000), selected[0]);
        Assert.Equal(new SpeakerSampleRange(6400, 14400), selected[1]);
        Assert.Equal(new SpeakerSampleRange(8000, 16000), selected[2]);
    }

    [Fact]
    public void WakeupStrategy_BreaksTiesByFocusDistanceAndPreservesStableOrder()
    {
        var strategy = new WakeupSpeechWindowSelectionStrategy();
        // Equal speech ratio: focus center is 11200, so windows ending at 9600 and 12800 tie at
        // distance 1600; stability keeps the earlier window (9600) ahead of 12800.
        SpeakerWindowDescriptor[] candidates =
        [
            new(0, 8000, SpeechRatio: 0.80, IsKnownIneligible: false, IsSpeechRatioKnown: true),
            new(1600, 9600, SpeechRatio: 0.80, IsKnownIneligible: false, IsSpeechRatioKnown: true),
            new(3200, 11200, SpeechRatio: 0.80, IsKnownIneligible: false, IsSpeechRatioKnown: true),
            new(4800, 12800, SpeechRatio: 0.80, IsKnownIneligible: false, IsSpeechRatioKnown: true),
        ];
        var withFocus = new SpeakerWindowSelectionRequest(0, 12800, HasFocusInterval: true, FocusStartSample: 9600, FocusEndSampleExclusive: 12800, TargetWindowCount: 2);
        Span<SpeakerSampleRange> pickedFocus = stackalloc SpeakerSampleRange[2];

        int focusCount = strategy.SelectWindows(in withFocus, candidates, pickedFocus);

        Assert.Equal(2, focusCount);
        Assert.Equal(new SpeakerSampleRange(1600, 9600), pickedFocus[0]);
        Assert.Equal(new SpeakerSampleRange(3200, 11200), pickedFocus[1]);

        // Without focus, reference is CandidateStartSample (0), preferring the earliest windows.
        var noFocus = new SpeakerWindowSelectionRequest(0, 12800, HasFocusInterval: false, 0, 0, TargetWindowCount: 2);
        Span<SpeakerSampleRange> pickedNoFocus = stackalloc SpeakerSampleRange[2];
        int noFocusCount = strategy.SelectWindows(in noFocus, candidates, pickedNoFocus);

        Assert.Equal(2, noFocusCount);
        Assert.Equal(new SpeakerSampleRange(0, 8000), pickedNoFocus[0]);
        Assert.Equal(new SpeakerSampleRange(1600, 9600), pickedNoFocus[1]);
    }

    [Fact]
    public void WakeupStrategy_SkipsUnknownSpeechRatioAndHandlesZeroCandidates()
    {
        var strategy = new WakeupSpeechWindowSelectionStrategy();
        SpeakerWindowDescriptor[] candidates =
        [
            new(0, 8000, SpeechRatio: -1, IsKnownIneligible: false, IsSpeechRatioKnown: false),
            new(1600, 9600, SpeechRatio: 0.5, IsKnownIneligible: false, IsSpeechRatioKnown: true),
        ];
        var request = new SpeakerWindowSelectionRequest(0, 9600, false, 0, 0, TargetWindowCount: 3);
        Span<SpeakerSampleRange> selected = stackalloc SpeakerSampleRange[3];

        Assert.Equal(1, strategy.SelectWindows(in request, candidates, selected));
        Assert.Equal(new SpeakerSampleRange(1600, 9600), selected[0]);
        Assert.Equal(0, strategy.SelectWindows(in request, ReadOnlySpan<SpeakerWindowDescriptor>.Empty, selected));
    }

    [Fact]
    public void RecentStrategy_SkipsOnlyKnownIneligibleAndKeepsUnknownWindowsInChronologicalOrder()
    {
        var strategy = new RecentSpeechWindowSelectionStrategy();
        SpeakerWindowDescriptor[] candidates =
        [
            new(0, 8000, 0, IsKnownIneligible: false, IsSpeechRatioKnown: false),
            new(1600, 9600, 0, IsKnownIneligible: false, IsSpeechRatioKnown: false),
            new(3200, 11200, 0, IsKnownIneligible: true, IsSpeechRatioKnown: false),
            new(4800, 12800, 0, IsKnownIneligible: false, IsSpeechRatioKnown: false), // unknown (uncached) must stay
            new(6400, 14400, 0, IsKnownIneligible: true, IsSpeechRatioKnown: false),  // trailing silence skipped
        ];
        var request = new SpeakerWindowSelectionRequest(0, 14400, false, 0, 0, TargetWindowCount: 3);
        Span<SpeakerSampleRange> selected = stackalloc SpeakerSampleRange[3];

        int count = strategy.SelectWindows(in request, candidates, selected);

        Assert.Equal(3, count);
        Assert.Equal(new SpeakerSampleRange(0, 8000), selected[0]);
        Assert.Equal(new SpeakerSampleRange(1600, 9600), selected[1]);
        Assert.Equal(new SpeakerSampleRange(4800, 12800), selected[2]);
    }

    [Fact]
    public void WindowSelector_ComputesHopAlignedGeometryAndTargetRequiredEvidenceEndForWakeupAndRecent()
    {
        var speaker = new ScriptedSpeakerService(windowSamples: 8000, hopSamples: 1600);
        SpeakerVerificationPolicy policy = SpeakerTestProfiles.Policy(speaker, SpeakerTestProfiles.Options("unused"));
        var selector = new SpeakerEvidenceWindowSelector(policy);

        // Segment starts at 500 (e.g., after a gap); W = 8000, H = 1600, N = 3 => C = 11200.
        var wakeupQuery = new SpeakerEvidenceQuery(
            SpeakerVerificationPurpose.Wakeup,
            StreamEpoch: 2,
            CandidateStartSample: 1000,
            CandidateEndSampleExclusive: 18000,
            FocusStartSample: 6000,
            FocusEndSampleExclusive: 14000);
        // focusCenter = 10000, desiredStart = max(10000 - 5600, 1000) = 4400, AlignUp(4400, 500, 1600) = 5300, RequiredEnd = 5300 + 11200 = 16500.
        SpeakerWindowGeometry wakeupGeometry = selector.ComputeGeometry(in wakeupQuery, windowCount: 3, segmentOrigin: 500, retainedEnd: 18000, useFocusForRequiredEvidenceEnd: true);
        Assert.Equal(2100, wakeupGeometry.EarliestWindowStart);
        Assert.Equal(16500, wakeupGeometry.RequiredEvidenceEnd);
        Assert.Equal(5, wakeupGeometry.RetainedCandidateWindowCount);

        // Recent: desiredStart = CandidateStartSample = 1000, AlignUp(1000, 500, 1600) = 2100, RequiredEnd = 2100 + 11200 = 13300.
        SpeakerWindowGeometry recentGeometry = selector.ComputeGeometry(in wakeupQuery, windowCount: 3, segmentOrigin: 500, retainedEnd: 18000, useFocusForRequiredEvidenceEnd: false);
        Assert.Equal(2100, recentGeometry.EarliestWindowStart);
        Assert.Equal(13300, recentGeometry.RequiredEvidenceEnd);
        Assert.Equal(5, recentGeometry.RetainedCandidateWindowCount);

        // Candidate with zero complete windows still reports exact target RequiredEvidenceEnd.
        var shortQuery = wakeupQuery with { CandidateEndSampleExclusive = 6000 };
        SpeakerWindowGeometry zeroGeometry = selector.ComputeGeometry(in shortQuery, windowCount: 3, segmentOrigin: 500, retainedEnd: 6000, useFocusForRequiredEvidenceEnd: true);
        Assert.Equal(0, zeroGeometry.RetainedCandidateWindowCount);
        Assert.Equal(16500, zeroGeometry.RequiredEvidenceEnd);
    }
}
