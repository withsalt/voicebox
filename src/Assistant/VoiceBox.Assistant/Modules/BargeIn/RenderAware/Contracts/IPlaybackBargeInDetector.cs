using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;

internal interface IPlaybackBargeInDetector : IDisposable
{
    DtdProcessBatch Push(
        in DuplexAudioFrame frame,
        RenderDelayHint? primaryAecDelay,
        bool decisionEnabled,
        bool echoLearningEnabled,
        bool qualityObservationEnabled = false);

    BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms);

    RenderAwareBargeInSnapshot GetSnapshot();

    int DrainResolvedQualities(Span<ResolvedNearEndQuality> destination) => 0;

    void ResetDecisionState();

    void ResetStream();
}
