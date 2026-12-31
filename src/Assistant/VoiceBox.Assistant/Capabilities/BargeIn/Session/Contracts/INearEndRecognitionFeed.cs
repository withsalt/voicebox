using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;

/// <summary>
/// 近端直馈向识别管线推送音频段与重置音频的窄契约，消除 BargeIn 对 Recognition 的跨能力耦合。
/// <see cref="TryAdvanceAudio"/> 与 <see cref="HasAttachedSession"/> 可在直馈门锁下调用，实现方必须为无阻塞非重入热路径（如无界/有界通道 TryWrite）。
/// </summary>
internal interface INearEndRecognitionFeed
{
    bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration);

    bool HasAttachedSession(long turnId);

    void ResetAudio(long turnId);
}