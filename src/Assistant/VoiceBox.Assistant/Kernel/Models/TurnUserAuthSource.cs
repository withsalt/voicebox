namespace VoiceBox.Assistant.Kernel.Models;

/// <summary>本轮用户槽身份绑定的认证来源。</summary>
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
