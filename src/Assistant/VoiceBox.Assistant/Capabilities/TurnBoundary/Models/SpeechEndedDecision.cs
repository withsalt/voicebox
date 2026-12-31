namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Models;

internal readonly record struct SpeechEndedDecision(
    SpeechEndedDecisionKind Kind,
    long TurnId,
    TimeSpan SpeechDuration,
    long DiscardedCandidateSamples = 0,
    double DiscardedCandidateRms = 0);
