namespace VoiceBox.Assistant.CoreDomain.Models;

internal readonly record struct WakeupFollowUp(
    long Id,
    long WakeupGeneration,
    long AdmissionEpoch,
    string Keyword,
    TimeSpan Duration,
    string? UserId,
    long StreamEpoch,
    long WakeEndSample,
    long DeadlineSample,
    long SeamlessAuthEndSample,
    long ReplayStartSample = 0)
{
    public bool IsValid => Id > 0 && WakeupGeneration > 0 && !string.IsNullOrWhiteSpace(Keyword) && StreamEpoch > 0;
}
