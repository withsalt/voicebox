namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Observed state and calibrated score of the candidate's compacted growing-window segment.</summary>
internal readonly record struct SpeakerCompactedObservation(
    SpeakerCompactedObservationState State,
    SpeakerSampleRange Range,
    SpeakerInferenceMode Mode,
    int CompactedSpeechSamples,
    SpeakerWindowScore Score,
    bool IsMatch,
    bool IsHighConfidence,
    bool IsRejected,
    SpeakerVerificationReason FailureReason,
    bool HasEchoMasking = false,
    bool IsFullWindow = true)
{
    public static SpeakerCompactedObservation NotApplicable => new(
        SpeakerCompactedObservationState.NotApplicable,
        SpeakerSampleRange.Empty,
        SpeakerInferenceMode.RawWindow,
        0,
        default,
        false,
        false,
        false,
        SpeakerVerificationReason.None,
        false,
        false);
}
