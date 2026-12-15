using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;

/// <summary>
/// Stream-local, render-conditioned echo statistics. The profile contains no device
/// identity or fixed transport delay and retains only bounded decaying histograms.
/// </summary>
internal sealed class RuntimeEchoProfile
{
    private const int RenderBucketCount = 6;
    private const double MinimumRenderDb = -72;
    private const double MaximumRenderDb = 0;
    private const double MinimumRenderRms = 1e-5;
    private const double HalfLifeMs = 60_000;
    private const double ReadyTrustedEchoMs = 320;
    private const double ReadyRelevantEchoMs = 160;
    private const double ShrinkagePriorWeightMs = 120;
    private const double UpperQuantile = 0.99;
    private const double EarlyReverbDecayMs = 35.0;
    private const double LateReverbDecayMs = 120.0;
    private const double LateReverbEnergyFraction = 0.16;

    // Store scale-invariant room coupling gains (Capture/R_eff and PostAec/R_eff in dB) alongside
    // AEC residual ratio so learned echo envelopes generalize immediately across playback levels.
    private readonly DecayingHistogram[] _captureGainDbByRender = CreateHistograms(180, -60, 30);
    private readonly DecayingHistogram[] _postAecGainDbByRender = CreateHistograms(200, -80, 20);
    private readonly DecayingHistogram[] _residualRatioDbByRender = CreateHistograms(160, -60, 20);
    private readonly DecayingHistogram _captureGainDbPrior = new(180, -60, 30);
    private readonly DecayingHistogram _postAecGainDbPrior = new(200, -80, 20);
    private readonly DecayingHistogram _residualRatioDbPrior = new(160, -60, 20);
    private readonly DecayingHistogram _smoothedProbability = new(100, 0, 1);

    private double _trustedEchoDurationMs;
    private double _effectiveRenderEarlyEnergy;
    private double _effectiveRenderLateEnergy;
    private double _cachedElapsedMs = double.NaN;
    private double _cachedRetention;
    private double _cachedEarlyDecay;
    private double _cachedLateDecay;

    public double EffectiveRenderRms => Math.Sqrt(Math.Max(_effectiveRenderEarlyEnergy, _effectiveRenderLateEnergy));

    public void Advance(double elapsedMs, double renderRms = 0)
    {
        if (!double.IsFinite(elapsedMs) || elapsedMs <= 0)
            return;

        if (elapsedMs != _cachedElapsedMs)
        {
            _cachedElapsedMs = elapsedMs;
            _cachedRetention = Math.Pow(0.5, elapsedMs / HalfLifeMs);
            _cachedEarlyDecay = Math.Exp(-elapsedMs / EarlyReverbDecayMs);
            _cachedLateDecay = Math.Exp(-elapsedMs / LateReverbDecayMs);
        }

        double retention = _cachedRetention;
        _trustedEchoDurationMs *= retention;
        _captureGainDbPrior.Decay(retention);
        _postAecGainDbPrior.Decay(retention);
        _residualRatioDbPrior.Decay(retention);
        _smoothedProbability.Decay(retention);
        for (int i = 0; i < RenderBucketCount; i++)
        {
            _captureGainDbByRender[i].Decay(retention);
            _postAecGainDbByRender[i].Decay(retention);
            _residualRatioDbByRender[i].Decay(retention);
        }

        double earlyDecay = _cachedEarlyDecay;
        double lateDecay = _cachedLateDecay;
        double renderEnergy = double.IsFinite(renderRms) && renderRms > 0 ? renderRms * renderRms : 0;
        _effectiveRenderEarlyEnergy = Math.Max(renderEnergy, _effectiveRenderEarlyEnergy * earlyDecay);
        _effectiveRenderLateEnergy = Math.Max(renderEnergy * LateReverbEnergyFraction, _effectiveRenderLateEnergy * lateDecay);
    }

    public void ObserveEcho(in RenderAwareDtdFrameEvidence evidence, bool trustedEcho, double frameDurationMs)
    {
        double effectiveRender = Math.Max(double.IsFinite(evidence.RenderRms) ? evidence.RenderRms : 0, EffectiveRenderRms);
        if (effectiveRender <= MinimumRenderRms ||
            !double.IsFinite(evidence.CaptureRms) ||
            evidence.CaptureRms <= 0 ||
            !double.IsFinite(evidence.PostAecRms) ||
            evidence.PostAecRms < 0 ||
            !double.IsFinite(evidence.PostAecResidualRatio) ||
            evidence.PostAecResidualRatio < 0 ||
            !float.IsFinite(evidence.Probability) ||
            !float.IsFinite(evidence.SmoothedProbability) ||
            !double.IsFinite(frameDurationMs) ||
            frameDurationMs <= 0)
        {
            return;
        }

        double weight = Math.Clamp(frameDurationMs, 1, 100);
        double position = RenderBucketPosition(RmsToDb(effectiveRender));
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, RenderBucketCount - 1);
        double upperWeight = position - lower;
        double lowerWeight = 1 - upperWeight;
        double captureGainDb = RmsToDb(evidence.CaptureRms / effectiveRender);
        double postAecGainDb = RmsToDb(evidence.PostAecRms / effectiveRender);
        double residualRatioDb = RmsToDb(evidence.PostAecResidualRatio);

        _trustedEchoDurationMs += weight;
        AddInterpolated(_captureGainDbByRender, lower, upper, captureGainDb, weight, lowerWeight, upperWeight);
        AddInterpolated(_postAecGainDbByRender, lower, upper, postAecGainDb, weight, lowerWeight, upperWeight);
        AddInterpolated(_residualRatioDbByRender, lower, upper, residualRatioDb, weight, lowerWeight, upperWeight);
        _captureGainDbPrior.Add(captureGainDb, weight);
        _postAecGainDbPrior.Add(postAecGainDb, weight);
        _residualRatioDbPrior.Add(residualRatioDb, weight);

        // Guarded path changes can include near-end speech. Only trusted echo can calibrate the model veto.
        if (trustedEcho)
        {
            _smoothedProbability.Add(Math.Clamp(evidence.SmoothedProbability, 0, 1), weight);
        }
    }

    public RuntimeEchoProfileSnapshot Snapshot(double renderRms)
    {
        if (_trustedEchoDurationMs <= 0)
            return default;

        double effectiveRender = Math.Max(Math.Max(double.IsFinite(renderRms) ? renderRms : 0, EffectiveRenderRms), MinimumRenderRms);
        double position = RenderBucketPosition(RmsToDb(effectiveRender));
        int lower = (int)Math.Floor(position);
        int upper = Math.Min(lower + 1, RenderBucketCount - 1);
        double upperWeight = position - lower;
        double lowerWeight = 1 - upperWeight;
        double relevantDurationMs =
            _captureGainDbByRender[lower].EffectiveWeight * lowerWeight +
            _captureGainDbByRender[upper].EffectiveWeight * upperWeight;
        double globalReliability = Math.Clamp(_trustedEchoDurationMs / ReadyTrustedEchoMs, 0, 1);
        double localCoverage = Math.Clamp(relevantDurationMs / ReadyRelevantEchoMs, 0, 1);
        double reliability = globalReliability * (0.80 + 0.20 * localCoverage);

        double captureGainDb = ShrunkInterpolatedQuantile(_captureGainDbByRender, _captureGainDbPrior, lower, upper, lowerWeight, upperWeight);
        double postAecGainDb = ShrunkInterpolatedQuantile(_postAecGainDbByRender, _postAecGainDbPrior, lower, upper, lowerWeight, upperWeight);
        double residualRatioDb = ShrunkInterpolatedQuantile(_residualRatioDbByRender, _residualRatioDbPrior, lower, upper, lowerWeight, upperWeight);

        return new RuntimeEchoProfileSnapshot(
            reliability,
            _trustedEchoDurationMs,
            relevantDurationMs,
            effectiveRender * DbToRatio(captureGainDb),
            effectiveRender * DbToRatio(postAecGainDb),
            DbToRatio(residualRatioDb),
            (float)Math.Clamp(_smoothedProbability.Quantile(UpperQuantile), 0, 1));
    }

    public void Reset()
    {
        _trustedEchoDurationMs = 0;
        _effectiveRenderEarlyEnergy = 0;
        _effectiveRenderLateEnergy = 0;
        _captureGainDbPrior.Reset();
        _postAecGainDbPrior.Reset();
        _residualRatioDbPrior.Reset();
        _smoothedProbability.Reset();
        for (int i = 0; i < RenderBucketCount; i++)
        {
            _captureGainDbByRender[i].Reset();
            _postAecGainDbByRender[i].Reset();
            _residualRatioDbByRender[i].Reset();
        }
    }

    private static DecayingHistogram[] CreateHistograms(int bins, double minimum, double maximum)
    {
        var histograms = new DecayingHistogram[RenderBucketCount];
        for (int i = 0; i < histograms.Length; i++)
            histograms[i] = new DecayingHistogram(bins, minimum, maximum);
        return histograms;
    }

    private static void AddInterpolated(
        DecayingHistogram[] histograms,
        int lower,
        int upper,
        double value,
        double weight,
        double lowerWeight,
        double upperWeight)
    {
        histograms[lower].Add(value, weight * lowerWeight);
        if (upper != lower)
            histograms[upper].Add(value, weight * upperWeight);
    }

    private static double ShrunkInterpolatedQuantile(
        DecayingHistogram[] histograms,
        DecayingHistogram prior,
        int lower,
        int upper,
        double lowerWeight,
        double upperWeight)
    {
        double priorValue = prior.Quantile(UpperQuantile);
        double lowerValue = ShrunkBucketQuantile(histograms[lower], priorValue);
        double upperValue = upper == lower ? lowerValue : ShrunkBucketQuantile(histograms[upper], priorValue);
        return lowerValue * lowerWeight + upperValue * upperWeight;
    }

    private static double ShrunkBucketQuantile(DecayingHistogram bucket, double priorValue)
    {
        double w = bucket.EffectiveWeight;
        if (w <= 0)
            return priorValue;

        double localShare = w / (w + ShrinkagePriorWeightMs);
        return localShare * bucket.Quantile(UpperQuantile) + (1.0 - localShare) * priorValue;
    }

    private static double RenderBucketPosition(double renderDb)
        => Math.Clamp(
            (renderDb - MinimumRenderDb) * (RenderBucketCount - 1) /
            (MaximumRenderDb - MinimumRenderDb),
            0,
            RenderBucketCount - 1);

    private static double RmsToDb(double rms)
        => 20 * Math.Log10(Math.Max(rms, 1e-8));

    private static double DbToRatio(double value)
        => Math.Pow(10, value / 20);

    /// <summary>
    /// Weighted histogram with deferred exponential decay. A shared scale factor avoids updating
    /// every bin on each frame; it cancels out when selecting a quantile.
    /// </summary>
    private sealed class DecayingHistogram
    {
        /// <summary>
        /// Lower bound for the carried scale before the deferred decay is materialized
        /// into the bins. At a 120 s half-life and a 20 ms frame the factor needs roughly
        /// 13 hours of uninterrupted playback to reach this, so rebasing is rare.
        /// </summary>
        private const double MinimumCarriedScale = 1e-12;

        private readonly double[] _weights;
        private readonly double _minimum;
        private readonly double _maximum;
        private readonly double _scale;
        private double _carriedScale = 1;
        private double _carriedEffectiveWeight;
        private int _minNonZeroBin;
        private bool _quantileCacheValid;
        private double _cachedQuantileArg;
        private double _cachedQuantileValue;

        public DecayingHistogram(int bins, double minimum, double maximum)
        {
            if (bins < 2)
                throw new ArgumentOutOfRangeException(nameof(bins));
            if (!double.IsFinite(minimum) || !double.IsFinite(maximum) || maximum <= minimum)
                throw new ArgumentOutOfRangeException(nameof(maximum));

            _weights = new double[bins];
            _minimum = minimum;
            _maximum = maximum;
            _scale = (bins - 1) / (maximum - minimum);
            _minNonZeroBin = bins;
        }

        public double EffectiveWeight => _carriedEffectiveWeight * _carriedScale;

        public void Add(double value, double weight)
        {
            if (!double.IsFinite(value) || !double.IsFinite(weight) || weight <= 0)
                return;

            int index = Math.Clamp((int)Math.Round((Math.Clamp(value, _minimum, _maximum) - _minimum) * _scale), 0, _weights.Length - 1);
            double carried = weight / _carriedScale;
            _weights[index] += carried;
            _carriedEffectiveWeight += carried;
            if (index < _minNonZeroBin)
                _minNonZeroBin = index;
            _quantileCacheValid = false;
        }

        public void Decay(double retention)
        {
            if (!double.IsFinite(retention) || retention is < 0 or > 1)
                return;

            // A zero retention is a full reset; rebasing immediately keeps the carried
            // scale strictly positive so Add never divides by zero.
            if (retention == 0)
            {
                Reset();
                return;
            }

            _carriedScale *= retention;
            if (_carriedScale < MinimumCarriedScale)
                Rebase();
        }

        /// <summary>Folds the carried scale back into the bins and restores it to one.</summary>
        private void Rebase()
        {
            double carriedScale = _carriedScale;
            for (int i = _minNonZeroBin; i < _weights.Length; i++)
                _weights[i] *= carriedScale;
            _carriedEffectiveWeight *= carriedScale;
            _carriedScale = 1;
            _quantileCacheValid = false;
        }

        public double Quantile(double quantile)
        {
            // Both the target and the running sum stay in the carried domain, where the
            // carried scale cancels. That keeps the selected bin identical to eager decay
            // and avoids scaling every bin on the way.
            if (_carriedEffectiveWeight <= 0)
                return _minimum;

            if (_quantileCacheValid && quantile == _cachedQuantileArg)
                return _cachedQuantileValue;

            double target = Math.Clamp(quantile, 0, 1) * _carriedEffectiveWeight;
            double cumulative = 0;
            double result = _maximum;
            for (int i = _minNonZeroBin; i < _weights.Length; i++)
            {
                cumulative += _weights[i];
                if (cumulative >= target)
                {
                    result = _minimum + i / _scale;
                    break;
                }
            }

            _cachedQuantileArg = quantile;
            _cachedQuantileValue = result;
            _quantileCacheValid = true;
            return result;
        }

        public void Reset()
        {
            Array.Clear(_weights);
            _carriedEffectiveWeight = 0;
            _carriedScale = 1;
            _minNonZeroBin = _weights.Length;
            _quantileCacheValid = false;
        }
    }
}
