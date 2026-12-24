using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;

internal interface IPlaybackBargeInDetector : IDisposable
{
    bool SupportsSpeakerConditioning => false;

    int SpeakerEmbeddingDimension => 0;

    string? ExpectedSpeakerEncoderSha256 => null;

    string? ExpectedSpeakerEncoderId => null;

    int? ExpectedEnrollmentWindowMs => null;

    DtdProcessBatch Push(
        in DuplexAudioFrame frame,
        RenderDelayHint? primaryAecDelay,
        bool decisionEnabled,
        bool echoLearningEnabled,
        bool qualityObservationEnabled = false);

    BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms);

    RenderAwareBargeInSnapshot GetSnapshot();

    int DrainResolvedQualities(Span<ResolvedNearEndQuality> destination) => 0;

    bool TryDequeueLinearAecHop(Span<float> sampleDestination, out long streamEpoch, out long startSample, out long endSampleExclusive, out bool isConverged)
    {
        streamEpoch = 0;
        startSample = 0;
        endSampleExclusive = 0;
        isConverged = false;
        return false;
    }

    void SetSpeakerEmbedding(ReadOnlySpan<float> embedding) { }

    void ClearSpeakerEmbedding() { }

    void ResetSpeakerState() { }

    void ResetDecisionState();

    void ResetStream();
}
