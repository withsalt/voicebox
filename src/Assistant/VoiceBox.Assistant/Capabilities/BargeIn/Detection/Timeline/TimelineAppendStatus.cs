namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Timeline;

/// <summary><see cref="TimelineMonoResampler.TryAppend"/> 的非异常结果状态，支撑 post-AEC 局部自愈（BUG-07）。</summary>
internal enum TimelineAppendStatus : byte
{
    Empty = 0,
    Appended = 1,
    Discontinuous = 2,
}
