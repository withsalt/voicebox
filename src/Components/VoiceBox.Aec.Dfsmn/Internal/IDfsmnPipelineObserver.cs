using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Aec.Dfsmn.Internal;

internal interface IDfsmnPipelineObserver
{
    bool ShouldObserveHops { get; }

    void OnTimelineReset();

    void OnHopProcessed(float vadProbability, in AudioSegment hopSegment);
}
