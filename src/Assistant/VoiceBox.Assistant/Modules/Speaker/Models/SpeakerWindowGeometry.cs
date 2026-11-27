namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Hop-aligned candidate geometry on the identity timeline. <see cref="RequiredEvidenceEnd"/> is
/// the target sample position for Wakeup/caller timing and is never overwritten by window ranking.
/// </summary>
internal readonly record struct SpeakerWindowGeometry(long EarliestWindowStart, int RetainedCandidateWindowCount, long RequiredEvidenceEnd);
