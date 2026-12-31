using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>多用户槽位与后台消息投递公开配置。</summary>
public sealed class VoiceAssistantUserOptions
{
    /// <summary>未启用声纹认证时使用的默认用户档案。</summary>
    public AssistantUserProfile DefaultUser { get; set; } = AssistantUserProfile.Default;

    /// <summary>连续对话期间是否允许切换到另一名已注册用户。</summary>
    public bool AllowContinuousConversationSwitch { get; set; } = true;

    /// <summary>在焦点并非消息归属用户时，是否暂缓播报私密后台消息直至其回到焦点。</summary>
    public bool DeferPrivateBackgroundMessages { get; set; } = true;

    /// <summary>热缓存用户会话槽的最大数量（0 表示不保留空闲槽）。</summary>
    public int MaxCachedSlots { get; set; } = 8;

    /// <summary>用户槽空闲淘汰时长（<see cref="TimeSpan.Zero"/> 表示禁用空闲淘汰）。</summary>
    public TimeSpan SlotIdleTimeout { get; set; } = TimeSpan.FromMinutes(15);

    /// <summary>单用户待播私密后台消息收件箱容量（必须 >= 1）。</summary>
    public int PendingBackgroundInboxCapacity { get; set; } = 16;
}
