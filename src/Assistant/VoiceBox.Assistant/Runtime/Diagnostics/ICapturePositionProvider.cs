namespace VoiceBox.Assistant.Runtime.Diagnostics;

/// <summary>离线基准测试采集样本位置查询契约，替代裸 <c>Func&lt;long&gt;</c> 回调。</summary>
internal interface ICapturePositionProvider
{
    long CurrentCaptureSamplePosition { get; }
}
