using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>近端直馈识别通道薄适配器，保持 BargeIn 与 Recognition 能力间零直接引用。</summary>
internal sealed class RecognitionNearEndFeedAdapter(RecognitionPipeline recognition) : INearEndRecognitionFeed
{
    private readonly RecognitionPipeline _recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));

    public bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration)
        => _recognition.TryAdvanceAudio(turnId, in segment, expectedTrackGeneration);

    public bool HasAttachedSession(long turnId) => _recognition.HasAttachedSession(turnId);

    public void ResetAudio(long turnId) => _recognition.ResetAudio(turnId);
}
