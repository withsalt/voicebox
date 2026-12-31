using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.CoreDomain.Text;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>纯无状态唤醒随访归一化与对话触发类型裁决策略。</summary>
internal static class WakeupFollowUpPolicy
{
    public static bool TryNormalizeFollowUpText(
        in WakeupFollowUp activeWakeup,
        bool identityRequired,
        string effectiveUserId,
        string rawText,
        out bool isOwnWakeupFollowUp,
        out string normalizedText)
    {
        isOwnWakeupFollowUp = activeWakeup.IsValid
            && (!identityRequired || string.Equals(effectiveUserId, activeWakeup.UserId, StringComparison.Ordinal));
        if (isOwnWakeupFollowUp && TranscriptTextRules.ShouldNormalizeWakeupFollowUpText(rawText, activeWakeup.Keyword))
        {
            normalizedText = activeWakeup.Keyword;
            return true;
        }

        normalizedText = rawText;
        return false;
    }

    public static ConversationTurnTriggerKind ResolveTriggerKind(in TurnState previous, bool isOwnWakeupFollowUp)
        => previous.IsPlaybackBargeIn || previous.AuthSource is TurnUserAuthSource.BargeInFastDtd or TurnUserAuthSource.BargeInVoiceprint
            ? ConversationTurnTriggerKind.BargeIn
            : previous.AuthSource == TurnUserAuthSource.WakeupVoiceprint || isOwnWakeupFollowUp
                ? ConversationTurnTriggerKind.Wakeup
                : ConversationTurnTriggerKind.Normal;
}
