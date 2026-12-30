namespace VoiceBox.Assistant.Modules.Wakeup.Models;

/// <summary>
/// Per-wakeup follow-up window coordinates against the shared processed capture track.
/// Distinguishes a wake-word-only utterance (no confirmed post-wake speech before <see cref="DeadlineSample"/>)
/// from a continuous one-shot command starting after <see cref="WakeEndSample"/>.
/// </summary>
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
