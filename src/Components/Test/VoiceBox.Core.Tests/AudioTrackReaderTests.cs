using VoiceBox.Core.Services.AudioService.Buffering;
using Xunit;

namespace VoiceBox.Core.Tests;

public sealed class AudioTrackReaderTests
{
    [Fact]
    public void Seek_OnEmptyWrongEpochOverrunAndPastTail_ReturnsExactStatusWithoutPositioning()
    {
        var track = new AudioTrack(200);
        var reader = new AudioTrackReader(track);

        Assert.Equal(AudioReadStatus.Empty, reader.Seek(1, 0, out long gen));
        Assert.Equal(0, gen);
        Assert.False(reader.IsPositioned);

        track.Write(CreateRamp(0, 200), new AudioSegment(1, 0, 200));
        track.Write(CreateRamp(200, 100), new AudioSegment(1, 200, 300));

        Assert.Equal(AudioReadStatus.EpochChanged, reader.Seek(2, 100, out _));
        Assert.Equal(AudioReadStatus.Overrun, reader.Seek(1, 50, out _));
        Assert.Equal(AudioReadStatus.OutOfRange, reader.Seek(1, 301, out _));
        Assert.False(reader.IsPositioned);

        // Seeking to exact tail (EndSampleExclusive) is valid.
        Assert.Equal(AudioReadStatus.Ok, reader.Seek(1, 300, out long boundGen));
        Assert.True(reader.IsPositioned);
        Assert.Equal(1, boundGen);
        Assert.Equal(1, reader.StreamEpoch);
        Assert.Equal(1, reader.TimelineGeneration);
        Assert.Equal(300, reader.NextSample);
    }

    [Fact]
    public void SeekToLatest_EmptyVsPopulated_SetsPositionCorrectly()
    {
        var track = new AudioTrack(128);
        var reader = new AudioTrackReader(track);

        AudioTrackBounds emptyBounds = reader.SeekToLatest();
        Assert.False(emptyBounds.HasData);
        Assert.False(reader.IsPositioned);
        Assert.Equal(0, reader.TimelineGeneration);

        track.Write(CreateRamp(0, 80), new AudioSegment(3, 0, 80));
        AudioTrackBounds populated = reader.SeekToLatest();

        Assert.True(populated.HasData);
        Assert.True(reader.IsPositioned);
        Assert.Equal(3, reader.StreamEpoch);
        Assert.Equal(80, reader.NextSample);

        // After Track.Reset(), SeekToLatest on empty track must also clear TimelineGeneration to 0.
        track.Reset();
        AudioTrackBounds resetBounds = reader.SeekToLatest();
        Assert.False(resetBounds.HasData);
        Assert.False(reader.IsPositioned);
        Assert.Equal(0, reader.TimelineGeneration);

        Assert.Throws<ArgumentException>(() => reader.TryReadUpTo(100, Span<float>.Empty, out _, out _));
    }

    [Fact]
    public void TryReadNextAndTryReadUpTo_AdvanceAtomicallyAndStopAtBound()
    {
        var track = new AudioTrack(512);
        track.Write(CreateRamp(0, 300), new AudioSegment(1, 0, 300));
        var reader = new AudioTrackReader(track);
        Assert.Equal(AudioReadStatus.Ok, reader.Seek(1, 0, out _));

        float[] buf = new float[120];
        Assert.Equal(AudioReadStatus.Ok, reader.TryReadUpTo(200, buf, out AudioSegment seg1, out int read1));
        Assert.Equal(new AudioSegment(1, 0, 120), seg1);
        Assert.Equal(120, read1);
        Assert.Equal(CreateRamp(0, 120), buf);

        // Second TryReadUpTo stops strictly at 200 even though track has 300 samples.
        Assert.Equal(AudioReadStatus.Ok, reader.TryReadUpTo(200, buf, out AudioSegment seg2, out int read2));
        Assert.Equal(new AudioSegment(1, 120, 200), seg2);
        Assert.Equal(80, read2);
        Assert.Equal(CreateRamp(120, 80), buf[..80]);

        // At bound -> Empty without advancing.
        Assert.Equal(AudioReadStatus.Empty, reader.TryReadUpTo(200, buf, out AudioSegment seg3, out int read3));
        Assert.Equal(AudioSegment.Empty, seg3);
        Assert.Equal(0, read3);
        Assert.Equal(200, reader.NextSample);

        // TryReadNext reads the remaining [200, 300), then returns Empty.
        Assert.Equal(AudioReadStatus.Ok, reader.TryReadNext(buf, out AudioSegment seg4, out int read4));
        Assert.Equal(new AudioSegment(1, 200, 300), seg4);
        Assert.Equal(100, read4);
        Assert.Equal(AudioReadStatus.Empty, reader.TryReadNext(buf, out _, out int read5));
        Assert.Equal(0, read5);
        Assert.Equal(300, reader.NextSample);
    }

    [Fact]
    public void TryReadNext_OnOverrunOrDiscontinuity_DoesNotAdvanceCursor()
    {
        var track = new AudioTrack(100);
        track.Write(CreateRamp(0, 100), new AudioSegment(1, 0, 100));
        var reader = new AudioTrackReader(track);
        Assert.Equal(AudioReadStatus.Ok, reader.Seek(1, 10, out _));

        // Overwrite past 10 continuously (same generation -> Overrun).
        track.Write(CreateRamp(100, 80), new AudioSegment(1, 100, 180));
        float[] buf = new float[32];
        Assert.Equal(AudioReadStatus.Overrun, reader.TryReadNext(buf, out _, out int readOverrun));
        Assert.Equal(0, readOverrun);
        Assert.Equal(10, reader.NextSample);

        // Re-anchor then trigger discontinuity -> Discontinuity without advancing.
        Assert.Equal(AudioReadStatus.Ok, reader.Seek(1, 100, out _));
        track.Write(CreateRamp(250, 50), new AudioSegment(1, 250, 300));
        Assert.Equal(AudioReadStatus.Discontinuity, reader.TryReadNext(buf, out _, out int readDis));
        Assert.Equal(0, readDis);
        Assert.Equal(100, reader.NextSample);
    }

    [Fact]
    public void TryReadExact_UpdatesCursorOnOkAndLeavesUnchangedOnFailure()
    {
        var track = new AudioTrack(256);
        AudioWriteResult w = track.Write(CreateRamp(100, 120), new AudioSegment(2, 100, 220));
        var reader = new AudioTrackReader(track);

        float[] dst = new float[60];
        Assert.Equal(AudioReadStatus.Ok, reader.TryReadExact(new AudioSegment(2, 120, 180), w.TimelineGeneration, dst, out int read));
        Assert.Equal(60, read);
        Assert.Equal(CreateRamp(120, 60), dst);
        Assert.True(reader.IsPositioned);
        Assert.Equal(2, reader.StreamEpoch);
        Assert.Equal(w.TimelineGeneration, reader.TimelineGeneration);
        Assert.Equal(180, reader.NextSample);

        // Failing exact read must NOT mutate cursor state.
        Assert.Equal(AudioReadStatus.OutOfRange, reader.TryReadExact(new AudioSegment(2, 200, 250), w.TimelineGeneration, dst, out int failRead));
        Assert.Equal(0, failRead);
        Assert.Equal(180, reader.NextSample);

        reader.Reset();
        Assert.False(reader.IsPositioned);
        Assert.Equal(AudioReadStatus.OutOfRange, reader.TryReadNext(dst, out _, out _));
    }

    private static float[] CreateRamp(long start, int count)
    {
        float[] data = new float[count];
        for (int i = 0; i < count; i++)
            data[i] = start + i;
        return data;
    }
}
