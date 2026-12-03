namespace VoiceBox.Assistant.SpeakerEnrollment;

public enum SpeakerEnrollmentStage
{
    PreparingFrontend,
    CleanEnrollment,
    DoubleTalkEnrollment,
    CleanConfirmation,
    DoubleTalkConfirmation,
    BuildingProfile,
    SavingProfile,
    Completed,
    Failed,
}
