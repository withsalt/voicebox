using VoiceBox.Dtd.RenderAware.Models;

namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>播放期打断（Barge-In）公开配置。</summary>
public sealed class VoiceAssistantBargeInOptions
{
    /// <summary>触发播放期及思考期打断所需的最小持续近端说话时长（必须大于等于 1ms）。</summary>
    public TimeSpan MinDuration { get; set; } = TimeSpan.FromMilliseconds(180);

    /// <summary>触发播放期打断的最小参考 RMS 能量阈值；0 表示关闭固定 RMS 下限。</summary>
    public float MinRms { get; set; } = 0.03f;

    /// <summary>每次开始硬件播放后的初始回声保护窗时长；<see cref="TimeSpan.Zero"/> 关闭。</summary>
    public TimeSpan StartupGuard { get; set; } = TimeSpan.FromMilliseconds(500);

    /// <summary>是否在近端说话初现时启用推测性降音（Ducking）。</summary>
    public bool EnableSpeculativeDucking { get; set; }

    /// <summary>
    /// Render-aware DTD 模型配置。其中 <see cref="RenderAwareDtdOptions.EnableSpeakerConditioning"/>
    /// 由语音助手装配层根据是否同时启用声纹认证自动托管，无需调用方手动切换。
    /// </summary>
    public RenderAwareDtdOptions DtdModel { get; set; } = new();
}
