using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingAudioSegmentSink(int maxAccepted = int.MaxValue) : IAudioSegmentSink
{
    public List<AudioSegment> Segments { get; } = [];

    public bool TryWriteSegment(in AudioSegment segment, long expectedTrackGeneration = 0)
    {
        if (Segments.Count >= maxAccepted)
            return false;

        Segments.Add(segment);
        return true;
    }
}
