using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.CoreDomain.Contracts;

/// <summary>
/// 助手播放输出契约：协商格式、有界入队、排空观察、清队与增益控制。
/// 置于 <c>CoreDomain.Contracts</c> 以隔离播放引擎与音频前端实现。
/// </summary>
internal interface IAssistantAudioOutput
{
    uint SampleRate { get; }

    uint ChannelCount { get; }

    SampleFormat SampleFormat { get; }

    bool IsPlaying { get; }

    int QueueSize { get; }

    AudioServiceState State { get; }

    event EventHandler? OnPlaybackCompleted
    {
        add { }
        remove { }
    }

    bool TryEnqueue(ReadOnlySpan<float> samples, out int droppedSamples);

    void ClearQueue();

    void SetGain(float gain);
}
