using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;

internal sealed class AdaptiveRenderDelayTracker
{
    internal const int SampleRate = 16000;

    private const int RequiredConsistentObservations = 3;
    private const double UnverifiedCorrectionThresholdSamples = 160;
    private const double PathChangeSamples = RenderAlignmentTuning.PathChangeThresholdMs * 16.0;
    private const long MinimumUpdateSamples = RenderAlignmentTuning.DelayUpdateIntervalMs * 16L;
    private const long HoldoverSamples = RenderAlignmentTuning.EstimateHoldoverMs * 16L;

    private readonly double _maximumDelaySamples;

    private bool _hasEstimate;
    private double _delaySamples;
    private double _driftPpm;
    private double _confidence;
    private long _estimatePosition;
    private long _lastObservationPosition;
    private long _lastCorrectionPosition;
    private double _lastObservedDelay;
    private long _generation;
    private bool _pathVerified;

    private DelayConsensusWindow _coarseCandidate;
    private DelayConsensusWindow _pathChangeCandidate;

    public AdaptiveRenderDelayTracker(RenderAlignmentTuning? tuning = null)
    {
        RenderAlignmentTuning effectiveTuning = tuning ?? RenderAlignmentTuning.Default;
        _maximumDelaySamples = (double)effectiveTuning.MaxTrackedDelayMs * 16.0;
    }

    public long Generation => _generation;

    public RenderAlignmentUpdate Advance(long samplePosition)
    {
        if (samplePosition < 0)
            throw new ArgumentOutOfRangeException(nameof(samplePosition));

        double delaySamples = PredictDelay(samplePosition);
        return Snapshot(delaySamples, samplePosition);
    }

    public RenderAlignmentUpdate Observe(long samplePosition, in RenderDelayEstimate estimate)
    {
        if (samplePosition < 0)
            throw new ArgumentOutOfRangeException(nameof(samplePosition));
        if (!estimate.HasEstimate)
            return Advance(samplePosition);
        if (!double.IsFinite(estimate.DelaySamples) || estimate.DelaySamples < 0.0)
            throw new ArgumentOutOfRangeException(nameof(estimate), "Delay estimate must be finite and non-negative.");
        if (!double.IsFinite(estimate.Confidence) || estimate.Confidence < 0.0 || estimate.Confidence > 1.0)
            throw new ArgumentOutOfRangeException(nameof(estimate), "Confidence must be finite and in [0, 1].");

        double promotedDelay = Math.Clamp(estimate.DelaySamples, 0.0, _maximumDelaySamples);
        double promotedConfidence = estimate.Confidence;
        bool refined = estimate.IsRefined;
        if (estimate.IsRefined || estimate.IsCorrelationFallback)
        {
            _coarseCandidate.Reset();
        }
        else
        {
            if (!_coarseCandidate.TryPromote(
                samplePosition,
                promotedDelay,
                promotedConfidence,
                HoldoverSamples,
                Math.Max(1.0, PathChangeSamples),
                out promotedDelay,
                out promotedConfidence))
            {
                return Advance(samplePosition);
            }
        }

        if (!_hasEstimate)
        {
            _hasEstimate = true;
            _delaySamples = promotedDelay;
            _estimatePosition = samplePosition;
            _lastObservationPosition = samplePosition;
            _lastCorrectionPosition = samplePosition;
            _lastObservedDelay = promotedDelay;
            _confidence = promotedConfidence;
            _pathVerified = refined;
            return Snapshot(_delaySamples, samplePosition);
        }

        double predictedDelay = PredictDelay(samplePosition);
        double delayError = promotedDelay - predictedDelay;
        if (!_pathVerified && refined)
        {
            bool materialJump = Math.Abs(delayError) >= UnverifiedCorrectionThresholdSamples;
            _delaySamples = promotedDelay;
            _estimatePosition = samplePosition;
            _lastObservationPosition = samplePosition;
            _lastCorrectionPosition = samplePosition;
            _lastObservedDelay = promotedDelay;
            _driftPpm = 0.0;
            _confidence = Math.Clamp(promotedConfidence, 0.0, 1.0);
            _pathVerified = true;
            _coarseCandidate.Reset();
            _pathChangeCandidate.Reset();
            if (materialJump)
            {
                checked { _generation++; }
                return Snapshot(_delaySamples, samplePosition) with
                {
                    PathChanged = true,
                };
            }

            return Snapshot(_delaySamples, samplePosition);
        }

        checked
        {
            if (promotedConfidence >= RenderAlignmentTuning.MinimumAlignmentConfidence && Math.Abs(delayError) >= PathChangeSamples)
            {
                if (!_pathChangeCandidate.TryPromote(
                    samplePosition,
                    promotedDelay,
                    promotedConfidence,
                    HoldoverSamples,
                    Math.Max(1.0, PathChangeSamples),
                    out double stableDelay,
                    out double stableConfidence))
                {
                    _delaySamples = predictedDelay;
                    _estimatePosition = samplePosition;
                    _lastObservationPosition = samplePosition;
                    _confidence = Math.Clamp(_confidence * 0.9 + promotedConfidence * 0.1, 0.0, 1.0);
                    return Snapshot(_delaySamples, samplePosition);
                }

                _delaySamples = stableDelay;
                _estimatePosition = samplePosition;
                _lastObservationPosition = samplePosition;
                _lastCorrectionPosition = samplePosition;
                _lastObservedDelay = stableDelay;
                _driftPpm = 0.0;
                _confidence = stableConfidence;
                _pathVerified = refined;
                _generation++;
                return Snapshot(_delaySamples, samplePosition) with
                {
                    PathChanged = true,
                };
            }
        }

        long observationDeltaSamples = samplePosition - _lastObservationPosition;
        if (observationDeltaSamples > 0)
        {
            double observedDriftPpm = (promotedDelay - _lastObservedDelay) / (double)observationDeltaSamples * 1000000.0;
            observedDriftPpm = Math.Clamp(observedDriftPpm, 0.0 - RenderAlignmentTuning.MaximumDriftPpm, RenderAlignmentTuning.MaximumDriftPpm);
            double driftAlpha = 0.08 + 0.22 * promotedConfidence;
            _driftPpm += (observedDriftPpm - _driftPpm) * driftAlpha;
        }

        if (samplePosition - _lastCorrectionPosition >= MinimumUpdateSamples || promotedConfidence > _confidence)
        {
            long elapsedSinceEstimate = Math.Max(1L, samplePosition - _estimatePosition);
            double maxSlewSamples = Math.Max(0.25, RenderAlignmentTuning.MaximumDelaySlewPerSecond * (double)elapsedSinceEstimate / 16000.0);
            double correctionAlpha = 0.15 + 0.35 * promotedConfidence;
            double clampedStep = Math.Clamp(delayError * correctionAlpha, 0.0 - maxSlewSamples, maxSlewSamples);
            _delaySamples = Math.Clamp(predictedDelay + clampedStep, 0.0, _maximumDelaySamples);
            _estimatePosition = samplePosition;
            _lastCorrectionPosition = samplePosition;
        }
        else
        {
            _delaySamples = predictedDelay;
            _estimatePosition = samplePosition;
        }

        _lastObservationPosition = samplePosition;
        _lastObservedDelay = promotedDelay;
        _confidence = Math.Clamp(_confidence * 0.8 + promotedConfidence * 0.2, 0.0, 1.0);
        if (refined)
            _pathVerified = true;
        _pathChangeCandidate.Reset();
        return Snapshot(_delaySamples, samplePosition);
    }

    public void Reset()
    {
        _hasEstimate = false;
        _delaySamples = 0.0;
        _driftPpm = 0.0;
        _confidence = 0.0;
        _estimatePosition = 0L;
        _lastObservationPosition = 0L;
        _lastCorrectionPosition = 0L;
        _lastObservedDelay = 0.0;
        _pathVerified = false;
        checked
        {
            _generation++;
            _coarseCandidate.Reset();
            _pathChangeCandidate.Reset();
        }
    }

    private double PredictDelay(long samplePosition)
    {
        if (!_hasEstimate)
            return 0.0;

        long elapsedSamples = Math.Max(0L, samplePosition - _estimatePosition);
        double predicted = _delaySamples + (double)elapsedSamples * _driftPpm / 1000000.0;
        return Math.Clamp(predicted, 0.0, _maximumDelaySamples);
    }

    private RenderAlignmentUpdate Snapshot(double delaySamples, long samplePosition)
    {
        double ageMs = _hasEstimate ? (double)Math.Max(0L, samplePosition - _lastObservationPosition) * 1000.0 / 16000.0 : double.PositiveInfinity;
        double effectiveConfidence = ageMs <= (double)RenderAlignmentTuning.EstimateHoldoverMs
            ? _confidence
            : _confidence * Math.Max(0.0, 1.0 - (ageMs - (double)RenderAlignmentTuning.EstimateHoldoverMs) / (double)RenderAlignmentTuning.EstimateHoldoverMs);
        return new RenderAlignmentUpdate(
            _hasEstimate && effectiveConfidence >= RenderAlignmentTuning.MinimumAlignmentConfidence,
            PathChanged: false,
            delaySamples,
            _driftPpm,
            effectiveConfidence,
            _generation);
    }

    private struct DelayConsensusWindow
    {
        private int _count;
        private double _meanDelay;
        private double _meanConfidence;
        private long _lastPosition;

        public bool TryPromote(long samplePosition, double measuredDelay, double confidence, long holdoverSamples, double maxSpreadSamples, out double promotedDelay, out double promotedConfidence)
        {
            if (_count == 0 || samplePosition <= _lastPosition || samplePosition - _lastPosition > holdoverSamples || Math.Abs(measuredDelay - _meanDelay) > maxSpreadSamples)
            {
                _count = 1;
                _meanDelay = measuredDelay;
                _meanConfidence = confidence;
            }
            else
            {
                _count++;
                double weight = 1.0 / (double)_count;
                _meanDelay += (measuredDelay - _meanDelay) * weight;
                _meanConfidence += (confidence - _meanConfidence) * weight;
            }

            _lastPosition = samplePosition;
            if (_count < RequiredConsistentObservations)
            {
                promotedDelay = 0.0;
                promotedConfidence = 0.0;
                return false;
            }

            promotedDelay = _meanDelay;
            promotedConfidence = _meanConfidence;
            Reset();
            return true;
        }

        public void Reset()
        {
            _count = 0;
            _meanDelay = 0.0;
            _meanConfidence = 0.0;
            _lastPosition = 0L;
        }
    }
}
