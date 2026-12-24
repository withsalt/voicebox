namespace VoiceBox.Assistant.SpeakerEnrollment;

public enum SpeakerEnrollmentStage
{
    PreparingFrontend,
    CleanEnrollment,
    WakeupPhraseEnrollment,
    DoubleTalkEnrollment,
    CleanConfirmation,
    DoubleTalkConfirmation,
    BuildingProfile,
    SavingProfile,
    Completed,
    Failed,
}
