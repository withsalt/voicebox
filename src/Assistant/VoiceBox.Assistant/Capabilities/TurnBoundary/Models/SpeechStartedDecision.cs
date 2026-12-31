using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Models;

internal readonly record struct SpeechStartedDecision(SpeechStartedDecisionKind Kind, AssistantState OldState, AssistantState CurrentState, long TurnId);
