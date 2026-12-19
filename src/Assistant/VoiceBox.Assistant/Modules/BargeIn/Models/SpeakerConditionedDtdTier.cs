namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// Three-tier playback double-talk gate produced by Speaker-Conditioned Render-Aware DTD (Contract v2.1).
/// </summary>
internal enum SpeakerConditionedDtdTier : byte
{
    /// <summary>Speaker conditioning is inactive (Contract v1 model or no enrolled owner profile).</summary>
    Unavailable = 0,

    /// <summary>Insufficient onset evidence yet to separate target owner from an impostor.</summary>
    Neutral = 1,

    /// <summary>Red tier: sustained near-end speech with low target probability — suppress ducking and barge-in.</summary>
    RejectImpostor = 2,

    /// <summary>Yellow tier: ambiguous/moderate target probability — engage speculative soft-ducking and Tier 2 WeSpeaker.</summary>
    SpeculativeDuck = 3,

    /// <summary>Green tier: high-confidence smoothed target probability — direct fast-path owner barge-in confirmation.</summary>
    FastConfirm = 4,
}
