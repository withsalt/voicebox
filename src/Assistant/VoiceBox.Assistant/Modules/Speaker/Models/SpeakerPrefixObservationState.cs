namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Explicit state of the optional prefix high-confidence window.</summary>
internal enum SpeakerPrefixObservationState
{
    NotApplicable,
    WaitingForAudio,
    Unavailable,
    Missing,
    Scored,
    Ineligible,
    Failed,
}
