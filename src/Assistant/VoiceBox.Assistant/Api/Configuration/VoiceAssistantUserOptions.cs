using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>多用户槽与会话隔离运行参数。</summary>
public sealed class VoiceAssistantUserOptions
{
    /// <summary>未开启声纹认证时使用的默认用户槽档案。默认 <c>UserId="default"</c>。</summary>
    public AssistantUserProfile DefaultUser { get; set; } = AssistantUserProfile.Default;

    /// <summary>
    /// 连续对话窗口内是否允许其他已注册用户直接开口接话并无缝切换用户槽。
    /// true（默认）：任意已注册用户可无缝切槽；false：锁定为唤醒该次会话的用户直到回到待唤醒。
    /// </summary>
    public bool AllowContinuousConversationUserSwitch { get; set; } = true;

    /// <summary>
    /// 隐私门控：当某用户的私密后台消息到达但当前焦点不是该用户（或已回到待唤醒状态）时，
    /// 是否暂存在该用户专属待播盒中，待本人下次上线认证后再播报。默认 true。
    /// </summary>
    public bool HoldPrivateBackgroundMessagesWhenInactive { get; set; } = true;

    /// <summary>内存中同时保持活跃（Warm）的用户会话槽上限；超限时按 LRU 休眠淘汰无活跃回合/后台任务的槽位。默认 8。</summary>
    public int MaxWarmUserSlots { get; set; } = 8;

    /// <summary>用户槽空闲多久后自动休眠释放会话资源（0 表示禁用空闲淘汰）。默认 15 分钟。</summary>
    public TimeSpan UserSlotIdleEvictTimeout { get; set; } = TimeSpan.FromMinutes(15);

    /// <summary>每用户槽待播私密后台消息队列容量上限。默认 16。</summary>
    public int PendingBackgroundInboxCapacity { get; set; } = 16;
}
