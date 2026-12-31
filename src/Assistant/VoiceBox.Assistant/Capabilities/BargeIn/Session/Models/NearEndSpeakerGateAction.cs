namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;

/// <summary>说话人条件三层闸门在单帧上的无状态决策分类。</summary>
internal enum NearEndSpeakerGateAction
{
    Proceed,
    FastConfirm,
    SuppressImpostor,
    SuppressNeutral,
    AlreadyAuthorized,
}