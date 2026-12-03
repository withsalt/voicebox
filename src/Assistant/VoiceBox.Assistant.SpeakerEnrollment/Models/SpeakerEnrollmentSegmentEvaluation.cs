namespace VoiceBox.Assistant.SpeakerEnrollment;

internal readonly record struct SpeakerEnrollmentSegmentEvaluation(
    SpeakerEnrollmentReasonCode Reason,
    SpeakerEnrollmentSegmentQuality Quality,
    SpeakerEnrollmentSegmentEmbedding? Embedding)
{
    public bool Accepted => Reason == SpeakerEnrollmentReasonCode.SegmentAccepted;
}
