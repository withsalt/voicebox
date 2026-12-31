namespace VoiceBox.Assistant.CoreDomain.Audio;

/// <summary>处理后采集帧零拷贝同步回调委托。</summary>
internal delegate void ProcessedCaptureSpanHandler(in ProcessedCaptureHeader header, ReadOnlySpan<float> audio);
