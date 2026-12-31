using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.AudioFrontend.Contracts;

/// <summary>
/// 组合期静态选定的音频前端契约，直接暴露采集/播放能力标志、身份抽头描述符及零拷贝帧事件。
/// </summary>
internal interface IAssistantAudioFrontend
{
    IAssistantAudioInput Input { get; }

    IAssistantAudioOutput Output { get; }

    /// <summary>冻结的身份识别抽头描述符；不支持身份抽头的前端返回 null。</summary>
    IdentityCaptureDescriptor? IdentityCapture { get; }

    bool SupportsSimultaneousCapturePlayback { get; }

    bool SupportsRenderReference { get; }

    bool SupportsProcessedCaptureTimeline { get; }

    bool SupportsIdentityCaptureTimeline { get; }

    event ProcessedCaptureSpanHandler? OnProcessedCaptureFrame;

    event DuplexAudioFrameHandler? OnDuplexAudioFrame;

    Task StartAsync(CancellationToken cancellationToken = default);

    Task StopAsync(CancellationToken cancellationToken = default);
}
