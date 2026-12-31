namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Timeline;

/// <summary>双路重采样批量 Span 接收契约，消除每样本委托调用开销。</summary>
internal interface ITimelinePairChunkSink
{
    void OnResampledPairChunk(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render);
}
