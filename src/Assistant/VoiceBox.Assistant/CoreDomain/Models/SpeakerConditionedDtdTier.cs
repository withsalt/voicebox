namespace VoiceBox.Assistant.CoreDomain.Models;

internal enum SpeakerConditionedDtdTier : byte
{
    Unavailable = 0,
    Neutral = 1,
    RejectImpostor = 2,
    SpeculativeDuck = 3,
    FastConfirm = 4,
}
