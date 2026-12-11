using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.AudioFrontend.Adapters;

internal sealed class AudioRecordInputAdapter(IAudioRecordService record) : IAssistantAudioInput
{
    public uint SampleRate => record.Options.SampleRate;

    public uint ChannelCount => record.Options.ChannelCount;

    public SampleFormat SampleFormat => record.Options.SampleFormat;

    public bool IsCapturing => record.IsRecording;
}
