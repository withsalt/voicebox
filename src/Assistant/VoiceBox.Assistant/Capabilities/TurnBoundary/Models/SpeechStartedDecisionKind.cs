namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Models;

internal enum SpeechStartedDecisionKind
{
    StartListening,
    ListeningCandidate,
    BargeInCandidate,
    Ignored,
}
