using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.CoreDomain.Contracts;

/// <summary>
/// 零拷贝音频段写入汇聚抽象（由 Recognition 会话实现，供 TurnBoundary 与 BargeIn 写入）。
/// 支持环形缓冲代次校验，并返回容量接受状态以供调用方感知有界通道溢出（VBX-CTRL-020）。
/// </summary>
internal interface IAudioSegmentSink
{
    bool TryWriteSegment(in AudioSegment segment, long expectedTrackGeneration = 0);
}
