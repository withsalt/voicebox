using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.State;

/// <summary>
/// 被动诊断计数与遥测汇集器，仅在检测器 <c>_sync</c> 锁下访问，不参与决策逻辑。
/// </summary>
internal sealed class RenderAwareDetectorMetrics
{
    private long _observationCount;
    private long _nearEndObservationCount;
    private long _postAecEvidenceCount;
    private long _echoLikeObservationCount;
    private double _peakCaptureRms;
    private double _peakPostAecRms;
    private double _minimumPostAecResidualRatio = double.PositiveInfinity;
    private double _maximumAbsoluteRenderCorrelation;
    private double _lastPostAecResidualRatio = double.NaN;
    private double _lastRenderCorrelation = double.NaN;
    private double _lastPostAecRenderCorrelation = double.NaN;
    private bool _lastObservationEchoLike;
    private long _localDelayEstimateCount;
    private long _localRefinedEstimateCount;
    private double _lastLocalDelayMs = double.NaN;
    private double _lastSelectedDelayMs = double.NaN;
    private bool _lastSelectedDelayWasLocal;
    private long _correlationFallbackCount;
    private double _lastCorrelationFallbackDelayMs = double.NaN;
    private double _minimumCorrelationFallbackDelayMs = double.PositiveInfinity;
    private double _maximumCorrelationFallbackDelayMs = double.NegativeInfinity;
    private double _lastEchoProfileRenderRms;
    private bool _hasEchoProfileSample;
    private long _trustedEchoObservationCount;
    private long _preservedNearEndObservationCount;
    private bool _lastObservationPreservedNearEnd;
    private long _postAecDiscontinuityRecoveryCount;

    public bool HasEchoProfileSample => _hasEchoProfileSample;

    public double LastEchoProfileRenderRms => _lastEchoProfileRenderRms;

    public void RecordPostAecDiscontinuityRecovery() => _postAecDiscontinuityRecoveryCount++;

    public void RecordDelaySelection(in RenderDelayEstimate localEstimate, in RenderDelayEstimate selectedEstimate)
    {
        if (localEstimate.HasEstimate)
        {
            _localDelayEstimateCount++;
            _lastLocalDelayMs = localEstimate.DelaySamples * 1000.0 / 16000.0;
            if (localEstimate.IsRefined)
            {
                _localRefinedEstimateCount++;
            }
            else if (localEstimate.IsCorrelationFallback)
            {
                _correlationFallbackCount++;
                _lastCorrelationFallbackDelayMs = localEstimate.DelaySamples * 1000.0 / 16000.0;
                _minimumCorrelationFallbackDelayMs = Math.Min(_minimumCorrelationFallbackDelayMs, _lastCorrelationFallbackDelayMs);
                _maximumCorrelationFallbackDelayMs = Math.Max(_maximumCorrelationFallbackDelayMs, _lastCorrelationFallbackDelayMs);
            }
        }

        _lastSelectedDelayMs = selectedEstimate.HasEstimate ? selectedEstimate.DelaySamples * 1000.0 / 16000.0 : double.NaN;
        _lastSelectedDelayWasLocal = selectedEstimate.HasEstimate && !selectedEstimate.IsExternalHint && localEstimate.HasEstimate;
    }

    public void RecordDtdObservation(bool isNearEndSpeech, double captureRms, double renderCorrelation)
    {
        _observationCount++;
        if (isNearEndSpeech)
            _nearEndObservationCount++;
        _peakCaptureRms = Math.Max(_peakCaptureRms, captureRms);
        _maximumAbsoluteRenderCorrelation = Math.Max(_maximumAbsoluteRenderCorrelation, Math.Abs(renderCorrelation));
    }

    public void RecordPostAecEvidence(double postAecRms, double residualRatio, double renderCorrelation, double postAecRenderCorrelation)
    {
        _postAecEvidenceCount++;
        _peakPostAecRms = Math.Max(_peakPostAecRms, postAecRms);
        _minimumPostAecResidualRatio = Math.Min(_minimumPostAecResidualRatio, residualRatio);
        _lastPostAecResidualRatio = residualRatio;
        _lastRenderCorrelation = renderCorrelation;
        _lastPostAecRenderCorrelation = postAecRenderCorrelation;
    }

    public void RecordMissingPostAecEvidence(double renderCorrelation)
    {
        _lastPostAecResidualRatio = double.NaN;
        _lastRenderCorrelation = renderCorrelation;
        _lastPostAecRenderCorrelation = double.NaN;
    }

    public void RecordEvidenceDecision(bool echoLike, bool preservedNearEnd)
    {
        _lastObservationEchoLike = echoLike;
        _lastObservationPreservedNearEnd = preservedNearEnd;
        if (echoLike)
            _echoLikeObservationCount++;
        if (preservedNearEnd)
            _preservedNearEndObservationCount++;
    }

    public void RecordEchoProfileSample(double renderRms, bool trustedEchoObserved)
    {
        if (trustedEchoObserved)
            _trustedEchoObservationCount++;
        _lastEchoProfileRenderRms = renderRms;
        _hasEchoProfileSample = true;
    }

    public void ResetEchoStats()
    {
        _lastEchoProfileRenderRms = 0d;
        _hasEchoProfileSample = false;
        _trustedEchoObservationCount = 0;
        _preservedNearEndObservationCount = 0;
        _lastObservationPreservedNearEnd = false;
    }

    public void Reset()
    {
        ResetEchoStats();
        _observationCount = 0L;
        _nearEndObservationCount = 0L;
        _postAecEvidenceCount = 0L;
        _echoLikeObservationCount = 0L;
        _peakCaptureRms = 0d;
        _peakPostAecRms = 0d;
        _minimumPostAecResidualRatio = double.PositiveInfinity;
        _maximumAbsoluteRenderCorrelation = 0d;
        _lastPostAecResidualRatio = double.NaN;
        _lastRenderCorrelation = double.NaN;
        _lastPostAecRenderCorrelation = double.NaN;
        _lastObservationEchoLike = false;
        _localDelayEstimateCount = 0L;
        _localRefinedEstimateCount = 0L;
        _lastLocalDelayMs = double.NaN;
        _lastSelectedDelayMs = double.NaN;
        _lastSelectedDelayWasLocal = false;
        _correlationFallbackCount = 0L;
        _lastCorrelationFallbackDelayMs = double.NaN;
        _minimumCorrelationFallbackDelayMs = double.PositiveInfinity;
        _maximumCorrelationFallbackDelayMs = double.NegativeInfinity;
        _postAecDiscontinuityRecoveryCount = 0L;
    }

    public RenderAwareBargeInSnapshot BuildSnapshot(
        bool hasObservation,
        float probability,
        float smoothedProbability,
        bool nearEndSpeech,
        in RenderAlignmentUpdate alignment,
        long streamEpoch,
        long lastStartSample,
        long lastEndSample,
        RenderTimelineStatus renderStatus,
        bool faulted,
        AcousticPathChangeGuard pathChangeGuard,
        long nextTargetSample,
        int targetSampleRate,
        bool speakerConditioningActive = false,
        float targetProbability = 0f,
        float smoothedTargetProbability = 0f,
        bool targetNearEndSpeech = false,
        bool linearAecMainActive = false,
        RuntimeEchoProfileSnapshot echoProfile = default)
    {
        long remainingGuardSamples = pathChangeGuard.RemainingSamplesAt(nextTargetSample);
        return new RenderAwareBargeInSnapshot(
            hasObservation,
            probability,
            smoothedProbability,
            nearEndSpeech,
            alignment.IsAligned,
            alignment.DelaySamples * 1000.0 / 16000.0,
            alignment.DriftPpm,
            alignment.Confidence,
            alignment.Generation,
            streamEpoch,
            lastStartSample,
            lastEndSample,
            renderStatus,
            faulted,
            _observationCount,
            _nearEndObservationCount,
            _postAecEvidenceCount,
            _echoLikeObservationCount,
            _peakCaptureRms,
            _peakPostAecRms,
            _minimumPostAecResidualRatio,
            _maximumAbsoluteRenderCorrelation,
            _lastPostAecResidualRatio,
            _lastRenderCorrelation,
            _lastPostAecRenderCorrelation,
            _lastObservationEchoLike,
            _localDelayEstimateCount,
            _localRefinedEstimateCount,
            _lastLocalDelayMs,
            _lastSelectedDelayMs,
            _lastSelectedDelayWasLocal,
            _correlationFallbackCount,
            _lastCorrelationFallbackDelayMs,
            double.IsFinite(_minimumCorrelationFallbackDelayMs) ? _minimumCorrelationFallbackDelayMs : double.NaN,
            double.IsFinite(_maximumCorrelationFallbackDelayMs) ? _maximumCorrelationFallbackDelayMs : double.NaN,
            echoProfile.Reliability,
            echoProfile.TrustedEchoDurationMs,
            echoProfile.RelevantEchoDurationMs,
            echoProfile.PredictedCaptureRms,
            echoProfile.PredictedPostAecRms,
            echoProfile.PredictedResidualRatio,
            _trustedEchoObservationCount,
            _preservedNearEndObservationCount,
            _lastObservationPreservedNearEnd,
            remainingGuardSamples > 0,
            remainingGuardSamples * 1000.0 / targetSampleRate,
            pathChangeGuard.ChangeCount,
            pathChangeGuard.LastObservationAcousticPathChange,
            pathChangeGuard.LastObservationPathChangeGuarded,
            pathChangeGuard.LastReason,
            speakerConditioningActive,
            targetProbability,
            smoothedTargetProbability,
            targetNearEndSpeech,
            linearAecMainActive,
            _postAecDiscontinuityRecoveryCount);
    }
}
