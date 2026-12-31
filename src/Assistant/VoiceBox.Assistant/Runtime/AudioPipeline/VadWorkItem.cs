namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>VAD 串行执行器的值类型工作项，避免队列入队堆分配。</summary>
internal readonly record struct VadWorkItem(VadWorkKind Kind, VadReplayRequest Replay, VadLiveSegment Live)
{
    public static VadWorkItem ForResetOnly() => new(VadWorkKind.ResetOnly, default, default);

    public static VadWorkItem ForReplay(in VadReplayRequest replay) => new(VadWorkKind.Replay, replay, default);

    public static VadWorkItem ForLiveSegment(in VadLiveSegment live) => new(VadWorkKind.LiveSegment, default, live);
}
