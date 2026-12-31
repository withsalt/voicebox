using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecognitionPipelineNearEndFeedAdapter(RecognitionPipeline pipeline) : INearEndRecognitionFeed
{
    public bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration)
        => pipeline.TryAdvanceAudio(turnId, in segment, expectedTrackGeneration);

    public bool HasAttachedSession(long turnId) => pipeline.HasAttachedSession(turnId);

    public void ResetAudio(long turnId) => pipeline.ResetAudio(turnId);
}
