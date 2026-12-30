using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Core.Tests;

public sealed class AudioSegmentTests
{
    [Fact]
    public void From_ValidCaptureRange_ReturnsMatchingSegment()
    {
        var range = new CaptureRange(
            StreamEpoch: 3,
            StartSequenceNumber: 1,
            EndSequenceNumber: 2,
            StartSample: 320,
            EndSampleExclusive: 640,
            TimestampTicks: 100);

        AudioSegment segment = AudioSegment.From(in range);

        Assert.True(segment.IsValid);
        Assert.True(segment.IsNonEmpty);
        Assert.False(segment.IsEmpty);
        Assert.Equal(3, segment.StreamEpoch);
        Assert.Equal(320, segment.StartSample);
        Assert.Equal(640, segment.EndSampleExclusive);
        Assert.Equal(320, segment.Length);
    }

    [Theory]
    [InlineData(0, 0, 160)]
    [InlineData(-1, 0, 160)]
    [InlineData(1, -10, 160)]
    [InlineData(1, 200, 100)]
    public void From_InvalidCaptureRange_ReturnsEmpty(long epoch, long start, long end)
    {
        var range = new CaptureRange(epoch, 1, 1, start, end, 0);

        AudioSegment segment = AudioSegment.From(in range);

        Assert.Equal(AudioSegment.Empty, segment);
        Assert.False(segment.IsValid);
        Assert.True(segment.IsEmpty);
    }

    [Fact]
    public void AnchorAt_ValidInputs_CreatesValidEmptySegment()
    {
        AudioSegment anchor = AudioSegment.AnchorAt(2, 1600);

        Assert.True(anchor.IsValid);
        Assert.True(anchor.IsEmpty);
        Assert.False(anchor.IsNonEmpty);
        Assert.Equal(0, anchor.Length);
        Assert.Equal(2, anchor.StreamEpoch);
        Assert.Equal(1600, anchor.StartSample);
        Assert.Equal(1600, anchor.EndSampleExclusive);
    }

    [Theory]
    [InlineData(0, 0)]
    [InlineData(-1, 10)]
    [InlineData(1, -1)]
    public void AnchorAt_InvalidInputs_ReturnsEmpty(long epoch, long sample)
    {
        AudioSegment anchor = AudioSegment.AnchorAt(epoch, sample);

        Assert.Equal(AudioSegment.Empty, anchor);
    }

    [Fact]
    public void IsContiguousWith_ChecksEpochAndExactBoundary()
    {
        var first = new AudioSegment(1, 0, 160);
        var contiguous = new AudioSegment(1, 160, 320);
        var gap = new AudioSegment(1, 161, 320);
        var overlap = new AudioSegment(1, 159, 320);
        var differentEpoch = new AudioSegment(2, 160, 320);

        Assert.True(first.IsContiguousWith(in contiguous));
        Assert.False(first.IsContiguousWith(in gap));
        Assert.False(first.IsContiguousWith(in overlap));
        Assert.False(first.IsContiguousWith(in differentEpoch));
        Assert.False(AudioSegment.Empty.IsContiguousWith(in contiguous));
    }

    [Fact]
    public void ClampStartAndClampEnd_PreserveBoundsAndCollapsePastEdge()
    {
        var seg = new AudioSegment(1, 100, 300);

        Assert.Equal(seg, seg.ClampStart(50));
        Assert.Equal(new AudioSegment(1, 200, 300), seg.ClampStart(200));
        Assert.Equal(new AudioSegment(1, 300, 300), seg.ClampStart(400));

        Assert.Equal(seg, seg.ClampEnd(500));
        Assert.Equal(new AudioSegment(1, 100, 220), seg.ClampEnd(220));
        Assert.Equal(new AudioSegment(1, 100, 100), seg.ClampEnd(50));

        Assert.Equal(AudioSegment.Empty, AudioSegment.Empty.ClampStart(10));
        Assert.Equal(AudioSegment.Empty, AudioSegment.Empty.ClampEnd(10));
    }

    [Fact]
    public void TryMergeContiguousOrOverlapping_HandlesContiguousOverlapIdentityAndFailuresWithoutThrowing()
    {
        var a = new AudioSegment(1, 100, 200);
        var contiguous = new AudioSegment(1, 200, 350);
        var overlapping = new AudioSegment(1, 150, 250);
        var subset = new AudioSegment(1, 120, 180);
        var gap = new AudioSegment(1, 201, 300);
        var otherEpoch = new AudioSegment(2, 200, 300);
        var invalid = new AudioSegment(0, 100, 200);

        Assert.True(a.TryMergeContiguousOrOverlapping(in contiguous, out AudioSegment mergedContiguous));
        Assert.Equal(new AudioSegment(1, 100, 350), mergedContiguous);

        Assert.True(a.TryMergeContiguousOrOverlapping(in overlapping, out AudioSegment mergedOverlap));
        Assert.Equal(new AudioSegment(1, 100, 250), mergedOverlap);

        Assert.True(a.TryMergeContiguousOrOverlapping(in subset, out AudioSegment mergedSubset));
        Assert.Equal(a, mergedSubset);

        Assert.True(AudioSegment.Empty.TryMergeContiguousOrOverlapping(in a, out AudioSegment mergedLeftId));
        Assert.Equal(a, mergedLeftId);

        Assert.True(a.TryMergeContiguousOrOverlapping(AudioSegment.Empty, out AudioSegment mergedRightId));
        Assert.Equal(a, mergedRightId);

        Assert.False(AudioSegment.Empty.TryMergeContiguousOrOverlapping(AudioSegment.Empty, out AudioSegment mergedBothEmpty));
        Assert.Equal(AudioSegment.Empty, mergedBothEmpty);

        Assert.False(a.TryMergeContiguousOrOverlapping(in gap, out AudioSegment mergedGap));
        Assert.Equal(AudioSegment.Empty, mergedGap);

        Assert.False(a.TryMergeContiguousOrOverlapping(in otherEpoch, out AudioSegment mergedOtherEpoch));
        Assert.Equal(AudioSegment.Empty, mergedOtherEpoch);

        Assert.False(a.TryMergeContiguousOrOverlapping(in invalid, out AudioSegment mergedInvalid));
        Assert.Equal(AudioSegment.Empty, mergedInvalid);
    }

    [Fact]
    public void Length_InvalidNegativeStartOverflow_ReturnsZero()
    {
        var invalid = new AudioSegment(1, long.MinValue, 1);

        Assert.False(invalid.IsValid);
        Assert.Equal(0, invalid.Length);
        Assert.True(invalid.IsEmpty);
    }

    [Fact]
    public void TryMergeContiguousOrOverlapping_AnchorSegments_HandlesMatchingAndMismatchedEpochs()
    {
        AudioSegment anchor = AudioSegment.AnchorAt(1, 160);
        var next = new AudioSegment(1, 160, 320);
        var otherEpoch = new AudioSegment(2, 160, 320);

        Assert.True(anchor.TryMergeContiguousOrOverlapping(in next, out AudioSegment merged));
        Assert.Equal(next, merged);
        Assert.False(anchor.TryMergeContiguousOrOverlapping(in otherEpoch, out AudioSegment failed));
        Assert.Equal(AudioSegment.Empty, failed);
    }
}
