namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Explicit observation of the optional prefix high-confidence evidence window.</summary>
internal readonly record struct SpeakerPrefixObservation(
    SpeakerPrefixObservationState State,
    SpeakerSampleRange Range,
    SpeakerWindowScore Score,
    bool IsHighConfidence,
    SpeakerVerificationReason FailureReason)
{
    public static SpeakerPrefixObservation NotApplicable
        => new(SpeakerPrefixObservationState.NotApplicable, SpeakerSampleRange.Empty, default, false, SpeakerVerificationReason.None);
}
