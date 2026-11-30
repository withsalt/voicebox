namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Precomputed enrollment-side cohort top-K statistics for one owner prototype bank.</summary>
internal readonly record struct SpeakerBankCohortStats(bool IsValid, float CentroidMean, float CentroidStd)
{
    public static SpeakerBankCohortStats Empty => default;
}
