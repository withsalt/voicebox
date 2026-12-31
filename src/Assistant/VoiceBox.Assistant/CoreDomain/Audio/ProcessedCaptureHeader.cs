using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.CoreDomain.Audio;

/// <summary>
/// 零拷贝处理后采集帧头；音频样本通过 <see cref="ProcessedCaptureSpanHandler"/> 同步递送且仅在回调期间有效。
/// </summary>
internal readonly record struct ProcessedCaptureHeader(CaptureRange SourceRange, uint SampleRate, uint Channels, int DelaySamples, bool HasDiscontinuity);
