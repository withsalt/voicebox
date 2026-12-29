namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>
/// 本人说话人验证参数（全链路基于真因果流式编码 + AS-Norm Z-score）。在线身份认证由
/// <see cref="SpeakerConfirmationOptions.Enable"/> 统一开关：关闭时即使安装了 Speaker provider 也不创建
/// 在线 verifier、身份 feed 或身份门；独立注册仍可使用 provider。开启后，已安装的唤醒、播放期打断与
/// 连续对话单讲共用 <see cref="Confirmation"/> 的裁决参数。
/// </summary>
public sealed class VoiceAssistantSpeakerOptions
{
    /// <summary>本人 profile（owner-speaker-profile-v4）文件。相对路径以 <see cref="AppContext.BaseDirectory"/> 为基准。</summary>
    public string ProfilePath { get; set; } = Path.Combine("tmp", "owner-speaker-v4.json");

    /// <summary>流式帧特征与身份时间轴环形缓冲保留最近多少毫秒。默认 6000ms。</summary>
    public int AudioRetentionMs { get; set; } = 6000;

    /// <summary>身份 tap 上的短帧能量门。低于该 RMS 的 20ms 步长不计入有效语音。默认 0.005。</summary>
    public float MinFrameRms { get; set; } = 0.005f;

    /// <summary>唤醒候选在 KWS focus 之后最多再收集多少毫秒证据。默认 300。</summary>
    public int WakeupPostTriggerEvidenceMs { get; set; } = 300;

    /// <summary>KWS 分数至少比其触发阈值高多少个百分点评为强唤醒证据。默认 15。</summary>
    public int WakeupStrongScoreMargin { get; set; } = 15;

    /// <summary>
    /// 各 purpose 共用的后备本人判定 AS-Norm Z-score 阈值。null 表示采用
    /// <see cref="SpeakerConfirmationOptions.DefaultThreshold"/>。<see cref="SpeakerConfirmationOptions.Threshold"/> 优先于本项。
    /// </summary>
    public float? Threshold { get; set; }

    /// <summary>唤醒、播放期打断与连续对话单讲共用的本人确认参数。</summary>
    public SpeakerConfirmationOptions Confirmation { get; set; } = new();

    /// <summary>流式池化区间、双讲近端掩码与 AS-Norm 打分后端（背景库、TTS 正交去回声、QMF 校准）参数。</summary>
    public SpeakerScoringOptions Scoring { get; set; } = new();

    public string ResolveProfilePath()
    {
        if (string.IsNullOrWhiteSpace(ProfilePath))
            throw new InvalidOperationException("Speaker.ProfilePath cannot be null or whitespace.");
        return Path.GetFullPath(Path.IsPathRooted(ProfilePath) ? ProfilePath : Path.Combine(AppContext.BaseDirectory, ProfilePath));
    }

    internal VoiceAssistantSpeakerOptions Clone() => new()
    {
        ProfilePath = ProfilePath,
        AudioRetentionMs = AudioRetentionMs,
        MinFrameRms = MinFrameRms,
        WakeupPostTriggerEvidenceMs = WakeupPostTriggerEvidenceMs,
        WakeupStrongScoreMargin = WakeupStrongScoreMargin,
        Threshold = Threshold,
        Confirmation = Confirmation?.Clone()!,
        Scoring = Scoring?.Clone()!,
    };
}
