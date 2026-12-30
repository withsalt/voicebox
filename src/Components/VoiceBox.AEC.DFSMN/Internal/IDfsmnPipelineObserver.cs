using VoiceBox.Core.Services.AudioService.Buffering;

namespace VoiceBox.AEC.DFSMN.Internal;

internal interface IDfsmnPipelineObserver
{
    bool ShouldObserveHops { get; }

    void OnTimelineReset();

    void OnHopProcessed(float vadProbability, in AudioSegment hopSegment);
}
