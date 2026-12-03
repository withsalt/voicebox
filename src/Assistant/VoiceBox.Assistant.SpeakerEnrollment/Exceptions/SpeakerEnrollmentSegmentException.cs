namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>A segment attempt failed for a typed, retryable reason.</summary>
internal sealed class SpeakerEnrollmentSegmentException : Exception
{
    public SpeakerEnrollmentSegmentException(SpeakerEnrollmentReasonCode reason, string message) : base(message) => Reason = reason;

    public SpeakerEnrollmentReasonCode Reason { get; }
}
