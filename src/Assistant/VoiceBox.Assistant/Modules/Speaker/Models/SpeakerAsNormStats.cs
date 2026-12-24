namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Top-K cohort mean and standard deviation for one L2-normalized speaker embedding.</summary>
internal readonly record struct SpeakerAsNormStats(float Mean, float Std, string CohortVersion)
{
    public bool IsValid => float.IsFinite(Mean) && float.IsFinite(Std) && Std > 0f && !string.IsNullOrEmpty(CohortVersion);
}
