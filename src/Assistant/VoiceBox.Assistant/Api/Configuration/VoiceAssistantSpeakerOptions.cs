namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>在线声纹认证公开配置。</summary>
public sealed class VoiceAssistantSpeakerOptions
{
    public const float DefaultThreshold = 3.00f;
    public const float DefaultCompetitorMargin = 0.65f;

    /// <summary>已注册用户声纹档案与注册表存储目录（相对路径基于 <see cref="AppContext.BaseDirectory"/>）。</summary>
    public string RegistryDirectory { get; set; } = Path.Combine("tmp", "speakers");

    /// <summary>按场景（唤醒 / 打断 / 单讲）划分的声纹认证阈值。</summary>
    public VoiceAssistantSpeakerThresholds Thresholds { get; set; } = new(DefaultThreshold);

    /// <summary>多用户 1:N 认证中第一名领先第二名竞争者所需的最小分差边际。</summary>
    public float CompetitorMargin { get; set; } = DefaultCompetitorMargin;

    /// <summary>声纹认证要求的最小有效说话时长（有效范围 [240ms, 60s]）。</summary>
    public TimeSpan MinSpeechDuration { get; set; } = TimeSpan.FromMilliseconds(500);

    /// <summary>最近已认证说话人的先验窗口时长（有效范围 [0, 60s]；<see cref="TimeSpan.Zero"/> 关闭）。</summary>
    public TimeSpan RecentSpeakerPriorWindow { get; set; } = TimeSpan.FromSeconds(30);

    /// <summary>可选 AS-Norm 队列文件路径；为 null 时采用声纹服务默认队列。</summary>
    public string? AsNormCohortPath { get; set; }

    public string ResolveRegistryDirectory()
    {
        if (string.IsNullOrWhiteSpace(RegistryDirectory))
            throw new InvalidOperationException("Speaker.RegistryDirectory cannot be null or whitespace.");

        return Path.GetFullPath(Path.IsPathRooted(RegistryDirectory) ? RegistryDirectory : Path.Combine(AppContext.BaseDirectory, RegistryDirectory));
    }
}
