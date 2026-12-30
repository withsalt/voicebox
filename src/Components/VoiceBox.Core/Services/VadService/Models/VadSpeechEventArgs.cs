using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.Core.Services.VadService.Models;

/// <summary>
/// Segment-level VAD notification carrying timeline coordinates instead of copied PCM buffers.
/// </summary>
public sealed class VadSpeechEventArgs : EventArgs
{
    public VadSpeechEventArgs(VadSpeechEventKind kind, AudioSegment speechSegment, AudioSegment chunkSegment, TimeSpan duration)
    {
        if (!Enum.IsDefined(kind))
            throw new ArgumentOutOfRangeException(nameof(kind), kind, "Unsupported VAD speech event kind.");
        if (!speechSegment.IsNonEmpty)
            throw new ArgumentException("SpeechSegment must be valid and non-empty.", nameof(speechSegment));
        if (duration < TimeSpan.Zero)
            throw new ArgumentOutOfRangeException(nameof(duration), duration, "Duration must be >= 0.");

        switch (kind)
        {
            case VadSpeechEventKind.SpeechStarted:
                if (chunkSegment != speechSegment)
                    throw new ArgumentException("SpeechStarted must set ChunkSegment equal to SpeechSegment.", nameof(chunkSegment));
                break;
            case VadSpeechEventKind.Speaking:
                if (!chunkSegment.IsNonEmpty ||
                    chunkSegment.StreamEpoch != speechSegment.StreamEpoch ||
                    chunkSegment.StartSample < speechSegment.StartSample ||
                    chunkSegment.EndSampleExclusive > speechSegment.EndSampleExclusive)
                {
                    throw new ArgumentException("Speaking ChunkSegment must be a non-empty sub-range of SpeechSegment.", nameof(chunkSegment));
                }
                break;
            case VadSpeechEventKind.SpeechEnded:
                if (chunkSegment != AudioSegment.Empty)
                    throw new ArgumentException("SpeechEnded must use an empty ChunkSegment.", nameof(chunkSegment));
                break;
        }

        Kind = kind;
        SpeechSegment = speechSegment;
        ChunkSegment = chunkSegment;
        Duration = duration;
    }

    public VadSpeechEventKind Kind { get; }

    public AudioSegment SpeechSegment { get; }

    public AudioSegment ChunkSegment { get; }

    public TimeSpan Duration { get; }
}
