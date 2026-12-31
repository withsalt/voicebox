using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.AudioFrontend.Contracts;

/// <summary>强类型采集输入契约，向外暴露已协商的采集格式参数。</summary>
internal interface IAssistantAudioInput
{
    uint SampleRate { get; }

    uint ChannelCount { get; }

    SampleFormat SampleFormat { get; }
}
