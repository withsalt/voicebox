namespace VoiceBox.Assistant.CoreDomain.State;

internal enum TurnUserAuthSource : byte
{
    None = 0,
    DefaultSlot = 1,
    WakeupVoiceprint = 2,
    SingleTalkVoiceprint = 3,
    BargeInFastDtd = 4,
    BargeInVoiceprint = 5,
    BackgroundOwner = 6,
}
