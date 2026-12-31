using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Models;

internal readonly record struct SpeakingDecision(
    SpeakingDecisionKind Kind,
    long InterruptedTurnId,
    AssistantState OldState,
    long TurnId,
    long CandidateSamples = 0);
