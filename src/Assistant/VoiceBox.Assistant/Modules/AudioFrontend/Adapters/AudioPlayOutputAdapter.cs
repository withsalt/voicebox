using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.AudioFrontend.Adapters;

internal sealed class AudioPlayOutputAdapter(IAudioPlayService play) : IAssistantAudioOutput
{
    public uint SampleRate => play.Options.SampleRate;

    public uint ChannelCount => play.Options.ChannelCount;

    public SampleFormat SampleFormat => play.Options.SampleFormat;

    public bool IsPlaying => play.IsPlaying;

    public int CurrentQueueSize => play.CurrentQueueSize;

    public AudioServiceState State => play.State;

    public event EventHandler? OnPlaybackCompleted
    {
        add => play.OnPlaybackCompleted += value;
        remove => play.OnPlaybackCompleted -= value;
    }

    public bool TryEnqueue(ReadOnlySpan<float> samples, out int droppedSamples) => play.TryEnqueue(samples, out droppedSamples);

    public void ClearQueue() => play.ClearQueue();

    public void SetGain(float gain) => play.SetPlaybackGain(gain);
}
