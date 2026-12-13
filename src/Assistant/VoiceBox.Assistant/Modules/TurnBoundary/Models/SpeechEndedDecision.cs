namespace VoiceBox.Assistant.Modules.TurnBoundary.Models;

internal readonly record struct SpeechEndedDecision(
    SpeechEndedDecisionKind Kind,
    string? AsrSessionId,
    long TurnId,
    TimeSpan SpeechDuration,
    long DiscardedCandidateSamples = 0,
    double DiscardedCandidateRms = 0);
