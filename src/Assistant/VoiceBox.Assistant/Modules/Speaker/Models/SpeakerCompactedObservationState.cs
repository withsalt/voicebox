namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Lifecycle state of a candidate's compacted growing-window evaluation.</summary>
internal enum SpeakerCompactedObservationState : byte
{
    NotApplicable = 0,
    Missing = 1,
    Scored = 2,
    Ineligible = 3,
    Failed = 4,
}
