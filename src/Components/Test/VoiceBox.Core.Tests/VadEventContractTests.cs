using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;

namespace VoiceBox.Core.Tests;

public sealed class VadEventContractTests
{
    [Fact]
    public void VadSpeechEventArgs_ValidKinds_PreserveExactCoordinates()
    {
        var speech = new AudioSegment(1, 160, 640);
        var chunk = new AudioSegment(1, 480, 640);
        TimeSpan dur = TimeSpan.FromMilliseconds(30);

        var started = new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, speech, speech, dur);
        var speaking = new VadSpeechEventArgs(VadSpeechEventKind.Speaking, speech, chunk, dur);
        var ended = new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, speech, AudioSegment.Empty, dur);

        Assert.Equal(VadSpeechEventKind.SpeechStarted, started.Kind);
        Assert.Equal(speech, started.SpeechSegment);
        Assert.Equal(speech, started.ChunkSegment);

        Assert.Equal(VadSpeechEventKind.Speaking, speaking.Kind);
        Assert.Equal(chunk, speaking.ChunkSegment);

        Assert.Equal(VadSpeechEventKind.SpeechEnded, ended.Kind);
        Assert.Equal(AudioSegment.Empty, ended.ChunkSegment);
        Assert.Equal(dur, ended.Duration);
    }

    [Fact]
    public void VadSpeechEventArgs_InvalidContracts_ThrowFailFast()
    {
        var speech = new AudioSegment(1, 160, 640);
        var subChunk = new AudioSegment(1, 480, 640);
        var outOfBoundsChunk = new AudioSegment(1, 480, 800);
        TimeSpan dur = TimeSpan.FromMilliseconds(30);

        Assert.Throws<ArgumentException>(() => new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, speech, subChunk, dur));
        Assert.Throws<ArgumentException>(() => new VadSpeechEventArgs(VadSpeechEventKind.Speaking, speech, AudioSegment.Empty, dur));
        Assert.Throws<ArgumentException>(() => new VadSpeechEventArgs(VadSpeechEventKind.Speaking, speech, outOfBoundsChunk, dur));
        Assert.Throws<ArgumentException>(() => new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, speech, subChunk, dur));
        Assert.Throws<ArgumentException>(() => new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, speech, AudioSegment.AnchorAt(1, 640), dur));
        Assert.Throws<ArgumentException>(() => new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, speech, new AudioSegment(-1, 500, 100), dur));
        Assert.Throws<ArgumentException>(() => new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, AudioSegment.Empty, AudioSegment.Empty, dur));
        Assert.Throws<ArgumentOutOfRangeException>(
            () => new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, speech, AudioSegment.Empty, TimeSpan.FromMilliseconds(-1)));
    }

    [Fact]
    public void VadProbabilityEventArgs_NormalizesProbabilitiesAndValidatesSegment()
    {
        var seg = new AudioSegment(2, 320, 480);
        var args = new VadProbabilityEventArgs(float.NaN, 1.5f, true, 3, TimeSpan.FromMilliseconds(20), TimeSpan.FromMilliseconds(10), seg);

        Assert.Equal(0f, args.Probability);
        Assert.Equal(1f, args.SmoothedProbability);
        Assert.True(args.IsSpeech);
        Assert.Equal(3, args.FrameIndex);
        Assert.Equal(seg, args.Segment);

        var invalidSegment = new AudioSegment(0, 10, 20);
        Assert.Throws<ArgumentException>(
            () => new VadProbabilityEventArgs(0.5f, 0.5f, true, 1, TimeSpan.Zero, TimeSpan.FromMilliseconds(10), invalidSegment));
        Assert.Throws<ArgumentException>(
            () => new VadProbabilityEventArgs(0.5f, 0.5f, true, 1, TimeSpan.Zero, TimeSpan.FromMilliseconds(10), AudioSegment.Empty));
    }
}
