using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.CoreDomain.State;

/// <summary>
/// 统一多用户切换准入纯策略（根治 BUG-03）。
/// 被单讲监听、Thinking 打断、Speaking 播放期打断、会话内唤醒及唤醒随访超时 5 条入口统一调用。
/// </summary>
internal static class TurnAdmissionPolicy
{
    public static bool AllowsUserSwitch(
        bool identityRequired,
        bool allowContinuousConversationSwitch,
        AssistantWakeMode wakeMode,
        string? sessionFocusUserId,
        string? candidateUserId,
        bool isKnownUser)
    {
        if (!identityRequired)
            return true;

        if (string.IsNullOrEmpty(candidateUserId) || !isKnownUser)
            return false;

        if (allowContinuousConversationSwitch)
            return true;

        if (wakeMode == AssistantWakeMode.ContinuousConversation
            && !string.IsNullOrEmpty(sessionFocusUserId)
            && !string.Equals(sessionFocusUserId, candidateUserId, StringComparison.Ordinal))
        {
            return false;
        }

        return true;
    }
}
