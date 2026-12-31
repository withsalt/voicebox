using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.Wakeup.Contracts;

/// <summary>唤醒门控单向观测契约，替代裸委托回调。</summary>
internal interface IWakeupGateObserver
{
    void OnSpeakerRejected(in SpeakerVerificationResult result);
}
