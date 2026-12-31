using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>待串行送入 VAD 的实时音频段描述符（零拷贝指向 <c>AudioBuffer.Processed</c>）。</summary>
internal readonly record struct VadLiveSegment(AudioSegment Segment, long TrackGeneration, bool HasDiscontinuity);
