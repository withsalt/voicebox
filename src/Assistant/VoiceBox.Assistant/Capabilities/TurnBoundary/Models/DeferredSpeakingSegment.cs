using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Models;

/// <summary>有界延迟语段缓冲环中的单条待投递音频坐标描述符（零 PCM 堆拷贝）。</summary>
internal readonly record struct DeferredSpeakingSegment(long AdmissionEpoch, long UtteranceId, AudioSegment Segment);
