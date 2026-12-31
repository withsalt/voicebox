using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class NoopAudioOutput : IAssistantAudioOutput
{
    public long EnqueuedSamples { get; private set; }

    public uint SampleRate => 16000;

    public uint ChannelCount => 1;

    public SampleFormat SampleFormat => SampleFormat.Float32;

    public AudioServiceState State => AudioServiceState.Active;

    public bool IsPlaying => false;

    public int QueueSize => 0;

    public bool TryEnqueue(ReadOnlySpan<float> samples, out int droppedSamples)
    {
        EnqueuedSamples += samples.Length;
        droppedSamples = 0;
        return true;
    }

    public void ClearQueue() { }

    public void SetGain(float gain) { }
}
