namespace VoiceBox.Assistant.CoreDomain.State;

/// <summary>
/// 严格单调递增的运行期生命周期阶段（不允许任何倒退）。
/// 故障信息由 <see cref="AssistantSnapshot.Fault"/> 正交粘性字段记录，永不覆写 <see cref="Stopped"/> 或 <see cref="Disposed"/>。
/// </summary>
internal enum LifecyclePhase
{
    Created = 0,
    Starting = 1,
    Running = 2,
    Stopping = 3,
    Stopped = 4,
    Disposed = 5,
}
