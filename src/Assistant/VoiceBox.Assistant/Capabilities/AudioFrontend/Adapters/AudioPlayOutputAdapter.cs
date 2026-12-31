using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;

internal sealed class AudioPlayOutputAdapter(IAudioPlayService play) : IAssistantAudioOutput
{
    private readonly IAudioPlayService _play = play ?? throw new ArgumentNullException(nameof(play));

    public uint SampleRate => _play.Options.SampleRate;

    public uint ChannelCount => _play.Options.ChannelCount;

    public SampleFormat SampleFormat => _play.Options.SampleFormat;

    public bool IsPlaying => _play.IsPlaying;

    public int QueueSize => _play.QueueSize;

    public AudioServiceState State => _play.State;

    public event EventHandler? OnPlaybackCompleted
    {
        add => _play.PlaybackCompleted += value;
        remove => _play.PlaybackCompleted -= value;
    }

    public bool TryEnqueue(ReadOnlySpan<float> samples, out int droppedSamples) => _play.TryEnqueue(samples, out droppedSamples);

    public void ClearQueue() => _play.ClearQueue();

    public void SetGain(float gain) => _play.SetPlaybackGain(gain);
}
