namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>实时段送入 VAD 前的执行裁决（允许在独占 VAD 线程上对排队积压段实时施加抑制、复位与无主播报中断）。</summary>
internal enum VadLiveFeedDirective : byte
{
    Feed,
    SkipAndResetVad,
    SkipAndInterruptCapture,
    SkipAndDiscontinuityReset,
}
