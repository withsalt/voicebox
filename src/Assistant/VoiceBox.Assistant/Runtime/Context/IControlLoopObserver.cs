namespace VoiceBox.Assistant.Runtime.Context;

/// <summary>控制通道被动观测契约（用于离线基准测试探针跟踪打断准入排空进度），无锁、无回调副作用。</summary>
internal interface IControlLoopObserver
{
    void OnInterruptionAdmissionEnqueued();

    void OnInterruptionAdmissionSettled();
}
