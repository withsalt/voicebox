using VoiceBox.Assistant.Capabilities.AudioFrontend.Contracts;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;

internal sealed class AudioRecordInputAdapter(IAudioRecordService record) : IAssistantAudioInput
{
    private readonly IAudioRecordService _record = record ?? throw new ArgumentNullException(nameof(record));

    public uint SampleRate => _record.Options.SampleRate;

    public uint ChannelCount => _record.Options.ChannelCount;

    public SampleFormat SampleFormat => _record.Options.SampleFormat;
}
