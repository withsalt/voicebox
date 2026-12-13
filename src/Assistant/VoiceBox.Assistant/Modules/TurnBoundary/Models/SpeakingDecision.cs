using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.Modules.TurnBoundary.Models;

internal readonly record struct SpeakingDecision(
    SpeakingDecisionKind Kind,
    string? AsrSessionId,
    long InterruptedTurnId,
    AssistantState OldState,
    long TurnId,
    long CandidateSamples = 0);
