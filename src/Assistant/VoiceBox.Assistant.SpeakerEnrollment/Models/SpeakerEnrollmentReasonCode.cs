namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>Stable reason codes reported with progress and failures; applications map them to prompts.</summary>
public enum SpeakerEnrollmentReasonCode
{
    None,
    SegmentAccepted,
    LowEnergy,
    Clipping,
    DcOffset,
    InsufficientSpeech,
    TimelineGap,
    NoRenderDuringDoubleTalk,
    InvalidEmbedding,
    LowWithinSegmentConsistency,
    OutlierSegment,
    SegmentTimeout,
    TooManyRetries,
    NotEnoughSegments,
    ConfirmationFailed,
    NoSpeechDetected,
    TooNoisy,
    SpeakerCollisionWithExistingUser,
}
