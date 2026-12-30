using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.Assistant.Realtime.Buffering;

/// <summary>
/// Runtime audio buffer container for <c>VoiceBox.Assistant</c>.
/// Owns the single-writer, multi-reader <see cref="Processed"/> capture track so audio frames
/// are written once at ingress and shared across Wakeup, VAD, Barge-In, NearEnd, and ASR by <see cref="AudioSegment"/>.
/// </summary>
internal sealed class AudioBuffer
{
    public AudioBuffer(int processedCapacitySamples)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(processedCapacitySamples);
        Processed = new AudioTrack(processedCapacitySamples);
    }

    public AudioTrack Processed { get; }

    public void Reset() => Processed.Reset();
}
