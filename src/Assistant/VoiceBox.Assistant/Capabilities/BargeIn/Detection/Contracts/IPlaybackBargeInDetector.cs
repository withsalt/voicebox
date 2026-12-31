using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;

internal interface IPlaybackBargeInDetector : IDisposable
{
    bool SupportsSpeakerConditioning => false;

    int SpeakerEmbeddingDimension => 0;

    string? ExpectedSpeakerEncoderSha256 => null;

    string? ExpectedSpeakerEncoderId => null;

    int? ExpectedEnrollmentWindowMs => null;

    /// <summary>
    /// 单锁批处理：在一次锁持有内完成推帧、按需决策聚合、快照读取、已解析质量排空与线性 AEC 帧出队。
    /// </summary>
    DtdFrameResult ProcessFrame(
        in DuplexAudioFrame frame,
        in DtdFrameRequest request,
        Span<ResolvedNearEndQuality> qualityDestination = default,
        Span<float> linearAecSamplesDestination = default,
        Span<LinearAecHopMetadata> linearAecMetadataDestination = default)
    {
        DtdProcessBatch batch = Push(
            in frame,
            request.PrimaryAecDelay,
            request.DecisionEnabled,
            request.EchoLearningEnabled,
            request.QualityObservationEnabled);
        BargeInDecision decision = request.IncludeDecision
            ? GetRecentDecision(request.DecisionWindow, request.MinDurationMs, request.MinRms)
            : default;
        RenderAwareBargeInSnapshot snapshot = request.IncludeSnapshot ? GetSnapshot() : default;
        int qualityCount = qualityDestination.IsEmpty ? 0 : DrainResolvedQualities(qualityDestination);
        int linearCount = 0;
        int maxLinearHops = Math.Min(linearAecMetadataDestination.Length, linearAecSamplesDestination.Length / 320);
        while (linearCount < maxLinearHops
            && TryDequeueLinearAecHop(
                linearAecSamplesDestination.Slice(linearCount * 320, 320),
                out long epoch,
                out long start,
                out long end,
                out bool converged))
        {
            linearAecMetadataDestination[linearCount++] = new LinearAecHopMetadata(epoch, start, end, converged);
        }

        return new DtdFrameResult(batch, decision, snapshot, qualityCount, linearCount);
    }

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

    /// <summary>重置说话人状态、应用目标声纹嵌入并复位决策窗口（具体检测器覆写为单锁异常原子实现）。</summary>
    void ApplySpeakerConditioning(ReadOnlySpan<float> embedding) => ResetDecisionState();

    /// <summary>重置说话人状态与决策窗口（同说话人跨回合复用嵌入；具体检测器覆写为单锁原子实现）。</summary>
    void ResetSpeakerConditioningState() => ResetDecisionState();

    /// <summary>清除目标声纹嵌入、重置说话人状态并复位决策窗口（具体检测器覆写为单锁异常原子实现）。</summary>
    void ClearSpeakerConditioning() => ResetDecisionState();

    void ResetDecisionState();

    void ResetStream();
}
