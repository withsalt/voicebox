namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;

/// <summary>近端打断会话所需的只读会话视图（当前回合 ID、当前用户 ID 与是否处于无待决候选的播报态）。</summary>
internal interface INearEndConversationState
{
    long CurrentTurnId { get; }

    string? CurrentUserId { get; }

    bool IsSpeakingWithoutPendingCandidate { get; }
}