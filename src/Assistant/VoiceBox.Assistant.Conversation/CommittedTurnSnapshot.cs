using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 一轮已提交对话的不可变快照，供观察者、压缩器与会话快照持久化使用。
/// </summary>
/// <param name="ConversationId">业务会话身份。</param>
/// <param name="TurnId">会话内单调递增的轮次编号。</param>
/// <param name="RequestId">调用方为该轮生成的请求标识。</param>
/// <param name="UserText">用户原始输入（不含临时附加上下文）。</param>
/// <param name="AssistantText">本轮前台可见回答；空回复时为空字符串。</param>
/// <param name="ToolMessages">本轮前台工具交互消息副本（位于用户消息与前台回答之间）。</param>
/// <param name="BackgroundReplies">该轮后续产生的后台回复文字。</param>
/// <param name="CommittedAtUtc">前台提交时间（UTC）。</param>
/// <param name="IsBackgroundUpdate">true 表示本次回调由该轮后台工具结果回填触发，而非首次前台提交。</param>
/// <param name="BackgroundToolMessages">该轮后台工具交互消息副本（位于前台回答之后、后台回复之前）。</param>
public sealed record CommittedTurnSnapshot(
    string ConversationId,
    long TurnId,
    Guid RequestId,
    string UserText,
    string AssistantText,
    IReadOnlyList<ChatMessage> ToolMessages,
    IReadOnlyList<string> BackgroundReplies,
    DateTimeOffset CommittedAtUtc,
    bool IsBackgroundUpdate = false,
    IReadOnlyList<ChatMessage>? BackgroundToolMessages = null)
{
    public IReadOnlyList<ChatMessage> BackgroundToolMessages { get; init; } = BackgroundToolMessages ?? Array.Empty<ChatMessage>();
}
