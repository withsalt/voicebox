using VoiceBox.DTD.RenderAware.Models;

namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>语音助手播放期打断（barge-in）参数。是否启用由 <c>AddBargeIn(...)</c> 决定。</summary>
public sealed class VoiceAssistantBargeInOptions
{
    /// <summary>打断前需要累计的候选语音时长（毫秒），0 使用默认值 180ms。</summary>
    public int MinDurationMs { get; set; } = 180;

    /// <summary>近端检测使用的最低 RMS 参考。设为 0 可关闭固定参考；默认 0.03。</summary>
    public float MinRms { get; set; } = 0.03f;

    /// <summary>TTS 开始播放后的打断保护时长（毫秒），给 AEC 留出收敛时间。0 表示关闭；默认 500ms。</summary>
    public int StartupGuardMs { get; set; } = 500;

    /// <summary>开启声纹确认时，是否在 DTD 检出近端后先试探性压低播放增益以加速双讲声纹认证。默认 false。</summary>
    public bool EnableSpeculativeDucking { get; set; }

    /// <summary>Render-aware DTD ONNX 模型与推理配置。</summary>
    public RenderAwareDtdOptions DtdModel { get; set; } = new();
}
