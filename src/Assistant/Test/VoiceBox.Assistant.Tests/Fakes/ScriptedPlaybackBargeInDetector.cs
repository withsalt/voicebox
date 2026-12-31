using System.Collections.Concurrent;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Dtd.RenderAware.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ScriptedPlaybackBargeInDetector : IPlaybackBargeInDetector
{
    private readonly ConcurrentQueue<ResolvedNearEndQuality> _qualities = new();
    private long _lastEpoch = 1;
    private long _lastStart;
    private long _lastEnd;
    private int _pushCount;
    private int _resetDecisionCount;
    private int _lastPushDecisionEnabled = -1;

    public bool SupportsSpeakerConditioning => false;
    public int SpeakerEmbeddingDimension => 0;
    public volatile bool TriggerInterrupt;
    public bool EmitSpeakerQuality { get; set; } = true;
    public int PushCount => Volatile.Read(ref _pushCount);
    public int ResetDecisionCount => Volatile.Read(ref _resetDecisionCount);
    public bool? LastPushDecisionEnabled => Volatile.Read(ref _lastPushDecisionEnabled) switch
    {
        0 => false,
        1 => true,
        _ => null,
    };

    public void ResetDecisionState() => Interlocked.Increment(ref _resetDecisionCount);
    public void ResetStream() { }
    public void Dispose() { }

    public int DrainResolvedQualities(Span<ResolvedNearEndQuality> destination)
    {
        int written = 0;
        while (written < destination.Length && _qualities.TryDequeue(out ResolvedNearEndQuality q))
            destination[written++] = q;
        return written;
    }

    public DtdProcessBatch Push(
        in DuplexAudioFrame frame,
        RenderDelayHint? primaryAecDelay,
        bool decisionEnabled,
        bool echoLearningEnabled,
        bool qualityObservationEnabled = false)
    {
        Interlocked.Increment(ref _pushCount);
        Volatile.Write(ref _lastPushDecisionEnabled, decisionEnabled ? 1 : 0);
        _lastEpoch = frame.StreamEpoch;
        _lastStart = frame.StartSample;
        _lastEnd = frame.EndSampleExclusive;
        if (!decisionEnabled || !TriggerInterrupt)
            return default;
        if (qualityObservationEnabled && EmitSpeakerQuality)
        {
            _qualities.Enqueue(new ResolvedNearEndQuality(
                frame.StreamEpoch,
                frame.StartSample,
                frame.EndSampleExclusive,
                NearEndProbability: 0.95f,
                IsNearEndSpeech: true,
                IsEchoLike: false));
        }

        return new DtdProcessBatch(1, 1, true, true, false, RenderTimelineStatus.Valid);
    }

    public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms)
    {
        if (!TriggerInterrupt)
            return default;
        return new BargeInDecision(
            Action: BargeInAction.Interrupt,
            FrameCount: 5,
            AcceptedFrameCount: 5,
            RejectedFrameCount: 0,
            EchoLikeFrameCount: 0,
            TotalDurationMs: 100,
            AcceptedDurationMs: 100,
            RequiredDurationMs: minDurationMs,
            ScoreDurationMs: 100,
            PeakScoreDurationMs: 100,
            LastFrameRms: 0.20,
            LastRequiredRms: minRms,
            MinRequiredRms: minRms,
            MaxRequiredRms: minRms,
            Reason: "scripted-bargein",
            StreamEpoch: _lastEpoch,
            StartSample: _lastStart,
            EndSampleExclusive: _lastEnd,
            HasDiscontinuity: false,
            LatestFrameAccepted: true,
            FirstAcceptedStartSample: _lastStart);
    }

    public RenderAwareBargeInSnapshot GetSnapshot() => default;
}
