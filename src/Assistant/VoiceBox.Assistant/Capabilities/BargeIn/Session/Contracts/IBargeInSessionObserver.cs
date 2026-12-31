using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;

/// <summary>
/// 主动近端打断会话向控制面发布的单向观察契约，替代对 ControlMailbox 与裸回调的直接依赖。
/// 所有通知均在锁外触发，且实现方必须保持无锁/非阻塞入队语义，严禁同步等待音频或控制环线程。
/// </summary>
internal interface IBargeInSessionObserver
{
    long NextOperationId();

    bool TrySubmitBargeInConfirmed(long operationId);

    void NotifyNearEndSpeechEnded(long turnId, TimeSpan speechDuration);

    void NotifyDataPlaneFault(AssistantFailure failure);

    void NotifySpeakerRejected(in SpeakerVerificationResult verdict);
}