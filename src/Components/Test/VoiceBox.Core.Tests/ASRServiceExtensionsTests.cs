using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;
using Xunit;

namespace VoiceBox.Core.Tests;

public sealed class ASRServiceExtensionsTests
{
    [Fact]
    public void TryFeedAudio_MultiChunkSegment_FeedsExactSamplesInChunkOrder()
    {
        // Arrange
        var track = new AudioTrack(2048);
        float[] pcm = Enumerable.Range(0, 1000).Select(static i => i * 0.001f).ToArray();
        var segment = new AudioSegment(1, 0, 1000);
        track.Write(pcm, in segment);
        var asr = new RecordingAsrService();

        // Act
        bool ok = asr.TryFeedAudio("s-1", track, in segment, out AudioReadStatus status, out long skipped, chunkSize: 300);

        // Assert
        Assert.True(ok);
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(0, skipped);
        Assert.Equal([300, 300, 300, 100], asr.ChunkSizes);
        Assert.Equal(pcm, asr.FedSamples);
    }

    [Fact]
    public void TryFeedAudio_EmptyOrZeroLengthValidSegment_SucceedsWithoutCallingProvider()
    {
        // Arrange
        var track = new AudioTrack(256);
        var asr = new RecordingAsrService();
        AudioSegment empty = AudioSegment.Empty;
        AudioSegment anchor = AudioSegment.AnchorAt(1, 100);

        // Act
        bool okEmpty = asr.TryFeedAudio("s-1", track, in empty, out AudioReadStatus statusEmpty, out long skippedEmpty);
        bool okAnchor = asr.TryFeedAudio("s-1", track, in anchor, out AudioReadStatus statusAnchor, out long skippedAnchor);

        // Assert
        Assert.True(okEmpty);
        Assert.Equal(AudioReadStatus.Ok, statusEmpty);
        Assert.Equal(0, skippedEmpty);
        Assert.True(okAnchor);
        Assert.Equal(AudioReadStatus.Ok, statusAnchor);
        Assert.Equal(0, skippedAnchor);
        Assert.Empty(asr.ChunkSizes);
    }

    [Fact]
    public void TryFeedAudio_PartialOverrun_FailsWhenStrictAndSkipsEvictedPrefixWhenEnabled()
    {
        // Arrange: 400-sample track; write [0..600) so retained window is [200..600).
        var track = new AudioTrack(400);
        float[] pcm = Enumerable.Range(0, 600).Select(static i => (float)i).ToArray();
        var full = new AudioSegment(1, 0, 600);
        track.Write(pcm, in full);

        var strictAsr = new RecordingAsrService();
        var skipAsr = new RecordingAsrService();

        // Act
        bool strictOk = strictAsr.TryFeedAudio("s-strict", track, in full, out AudioReadStatus strictStatus, out long strictSkipped, skipPartialOverrun: false);
        bool skipOk = skipAsr.TryFeedAudio(
            "s-skip",
            track,
            in full,
            out AudioReadStatus skipStatus,
            out long skipSkipped,
            skipPartialOverrun: true,
            chunkSize: 150);

        // Assert
        Assert.False(strictOk);
        Assert.Equal(AudioReadStatus.Overrun, strictStatus);
        Assert.Equal(0, strictSkipped);
        Assert.Empty(strictAsr.FedSamples);
        Assert.Throws<InvalidOperationException>(() => strictAsr.FeedAudio("s-strict", track, in full));

        Assert.True(skipOk);
        Assert.Equal(AudioReadStatus.Ok, skipStatus);
        Assert.Equal(200, skipSkipped);
        Assert.Equal(pcm[200..], skipAsr.FedSamples);
    }

    [Fact]
    public void TryFeedAudio_CompleteOverrunWithSkipEnabled_ReturnsFalseOverrun()
    {
        // Arrange: 400-sample track; write [0..1000) so [0..300) is completely evicted.
        var track = new AudioTrack(400);
        var writeSeg = new AudioSegment(1, 0, 1000);
        track.Write(new float[1000], in writeSeg);
        var evicted = new AudioSegment(1, 0, 300);
        var asr = new RecordingAsrService();

        // Act
        bool ok = asr.TryFeedAudio("s-1", track, in evicted, out AudioReadStatus status, out long skipped, skipPartialOverrun: true);

        // Assert
        Assert.False(ok);
        Assert.Equal(AudioReadStatus.Overrun, status);
        Assert.Equal(0, skipped);
        Assert.Empty(asr.FedSamples);
    }

    [Fact]
    public void TryFeedAudio_MidSegmentDiscontinuity_DetectsGenerationChangeAndStops()
    {
        // Arrange: After chunk 1 feeds, writer triggers same-epoch discontinuity; chunk 2 must return Discontinuity.
        var track = new AudioTrack(1024);
        var seg = new AudioSegment(1, 0, 600);
        track.Write(Enumerable.Repeat(0.25f, 600).ToArray(), in seg);
        int calls = 0;
        var asr = new RecordingAsrService
        {
            OnFeed = () =>
            {
                if (++calls == 1)
                {
                    var disc = new AudioSegment(1, 600, 700);
                    track.Write(Enumerable.Repeat(0.9f, 100).ToArray(), in disc, hasDiscontinuity: true);
                }
            },
        };

        // Act
        bool ok = asr.TryFeedAudio("s-1", track, in seg, out AudioReadStatus status, chunkSize: 300);

        // Assert
        Assert.False(ok);
        Assert.Equal(AudioReadStatus.Discontinuity, status);
        Assert.Equal([300], asr.ChunkSizes);
    }

    [Fact]
    public void TryFeedAudio_ProviderException_PropagatesWithoutSwallowing()
    {
        // Arrange
        var track = new AudioTrack(512);
        var seg = new AudioSegment(1, 0, 128);
        track.Write(new float[128], in seg);
        var asr = new RecordingAsrService { OnFeed = static () => throw new InvalidOperationException("provider-boom") };

        // Act & Assert
        InvalidOperationException ex = Assert.Throws<InvalidOperationException>(() => asr.TryFeedAudio("s-1", track, in seg, out _));
        Assert.Equal("provider-boom", ex.Message);
    }

    [Fact]
    public void TryFeedAudio_InvalidArguments_ThrowFailFast()
    {
        // Arrange
        var track = new AudioTrack(256);
        var asr = new RecordingAsrService();
        var valid = new AudioSegment(1, 0, 10);
        var invalid = new AudioSegment(0, 0, 10);

        // Act & Assert
        Assert.Throws<ArgumentNullException>(() => ASRServiceExtensions.TryFeedAudio(null!, "s-1", track, in valid, out _));
        Assert.Throws<ArgumentException>(() => asr.TryFeedAudio(" ", track, in valid, out _));
        Assert.Throws<ArgumentNullException>(() => asr.TryFeedAudio("s-1", null!, in valid, out _));
        Assert.Throws<ArgumentOutOfRangeException>(() => asr.TryFeedAudio("s-1", track, in valid, out _, expectedGeneration: -1));
        Assert.Throws<ArgumentOutOfRangeException>(() => asr.TryFeedAudio("s-1", track, in valid, out _, chunkSize: 0));
        Assert.Throws<ArgumentException>(() => asr.TryFeedAudio("s-1", track, in invalid, out _));
    }

    private sealed class RecordingAsrService : IASRService
    {
        private readonly List<float> _samples = [];
        private readonly List<int> _chunkSizes = [];

        public Action? OnFeed { get; set; }
        public float[] FedSamples => _samples.ToArray();
        public int[] ChunkSizes => _chunkSizes.ToArray();

        public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default) => Task.FromResult(new SessionInfo("s-1"));

        public void FeedAudio(string sessionId, ReadOnlySpan<float> audioData)
        {
            OnFeed?.Invoke();
            _chunkSizes.Add(audioData.Length);
            for (int i = 0; i < audioData.Length; i++)
                _samples.Add(audioData[i]);
        }

        public Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default) => Task.FromResult<AsrResult?>(new AsrResult());

        public Task CancelSessionAsync(string sessionId, CancellationToken ct = default) => Task.CompletedTask;

        public void Dispose() { }
    }
}
