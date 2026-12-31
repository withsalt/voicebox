using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class MutableNearEndConversationState : INearEndConversationState
{
    public long CurrentTurnId { get; set; }
    public string? CurrentUserId { get; set; }
    public bool IsSpeakingWithoutPendingCandidate { get; set; }
}
