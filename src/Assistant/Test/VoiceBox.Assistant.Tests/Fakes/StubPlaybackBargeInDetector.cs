using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class StubPlaybackBargeInDetector : IPlaybackBargeInDetector
{
    public BargeInDecision Decision { get; set; }
    public bool SupportsSpeakerConditioning { get; set; }
    public int ResetDecisionCount { get; private set; }
    public int ResetSpeakerCount { get; private set; }
    public int ClearSpeakerCount { get; private set; }
    public int SetSpeakerCount { get; private set; }
    public float[]? LastSpeakerEmbedding { get; private set; }
    public Exception? ThrowOnSetSpeakerEmbedding { get; set; }
    public Exception? ThrowOnResetDecision { get; set; }

    public DtdProcessBatch Push(
        in DuplexAudioFrame frame,
        RenderDelayHint? primaryAecDelay,
        bool decisionEnabled,
        bool echoLearningEnabled,
        bool qualityObservationEnabled = false) => default;

    public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => Decision;

    public RenderAwareBargeInSnapshot GetSnapshot() => default;

    public void ApplySpeakerConditioning(ReadOnlySpan<float> embedding)
    {
        ResetDecisionState();
        ResetSpeakerCount++;
        if (ThrowOnSetSpeakerEmbedding is not null)
            throw ThrowOnSetSpeakerEmbedding;

        SetSpeakerCount++;
        LastSpeakerEmbedding = embedding.ToArray();
    }

    public void ResetSpeakerConditioningState()
    {
        ResetDecisionState();
        ResetSpeakerCount++;
    }

    public void ClearSpeakerConditioning()
    {
        ResetDecisionState();
        ClearSpeakerCount++;
        LastSpeakerEmbedding = null;
        ResetSpeakerCount++;
    }

    public void ResetDecisionState()
    {
        if (ThrowOnResetDecision is not null)
            throw ThrowOnResetDecision;

        ResetDecisionCount++;
    }

    public void ResetStream() { }

    public void Dispose() { }
}
