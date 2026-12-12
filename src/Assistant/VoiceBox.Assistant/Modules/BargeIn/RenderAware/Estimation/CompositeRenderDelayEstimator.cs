using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Core.Services.AcousticProcessing;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;

internal sealed class CompositeRenderDelayEstimator : IRenderDelayEstimator
{
    // Band-limited regularized GCC-PHAT at 4x downsampled rate (4 kHz, 100-1850 Hz speech band)
    // using a symmetric 7-tap Bartlett anti-aliasing filter covers [0, maxDelayMs] in O(N log N)
    // time, including AEC3's <8 ms blind zone and >500 ms buffered paths while concentrating phase
    // weighting on the coherent low/mid speech band where acoustic echo dominates.
    private const int DownsampleFactor = 4;
    private const int DownsampledRateHz = 4000;
    private const int AntiAliasRadius16k = 3;
    private const int MinimumAnalysisWindow16k = 1024;
    private const int MaximumAnalysisWindow16k = 8192;
    private const int FallbackHopInterval = 3;
    private const double MinSignalRms = 1e-3;
    private const double PhatCompressionExponent = 0.75;
    private const double PhatFloorFraction = 0.05;
    private const double MinimumPeakZScore = 6.5;
    private const double MinimumSecondPeakRatio = 1.35;
    private const int RequiredConsistentFallbacks = 3;

    private readonly IAcousticPathDelayEstimator _primary;
    private readonly float[] _renderHistory;
    private readonly float[] _captureHistory;
    private readonly int _maxDelaySamples;
    private readonly int _correlationStabilityToleranceSamples;
    private readonly double _minimumCorrelationConfidence;
    private readonly Radix2Fft? _fft;
    private readonly double[] _captureReal;
    private readonly double[] _captureImag;
    private readonly double[] _renderReal;
    private readonly double[] _renderImag;
    private readonly double[] _crossReal;
    private readonly double[] _crossImag;

    private int _writeIndex;
    private int _count;
    private long _totalSamples;
    private int _fallbackCountdown;
    private int _correlationCandidateCount;
    private int _correlationCandidateAge;
    private double _correlationCandidateDelay;
    private double _correlationCandidateConfidence;

    public CompositeRenderDelayEstimator(IAcousticPathDelayEstimator primary, int maxDelayMs = 800, int stabilityToleranceMs = 8, double minimumCorrelationConfidence = 0.55)
    {
        _primary = primary ?? throw new ArgumentNullException(nameof(primary));
        if (maxDelayMs < 0 || maxDelayMs > 5000)
            throw new ArgumentOutOfRangeException(nameof(maxDelayMs));
        if (stabilityToleranceMs < 0 || stabilityToleranceMs > 5000)
            throw new ArgumentOutOfRangeException(nameof(stabilityToleranceMs));
        if (!double.IsFinite(minimumCorrelationConfidence) || minimumCorrelationConfidence < 0 || minimumCorrelationConfidence > 1)
            throw new ArgumentOutOfRangeException(nameof(minimumCorrelationConfidence));

        _maxDelaySamples = checked(maxDelayMs * 16);
        _correlationStabilityToleranceSamples = checked(stabilityToleranceMs * 16);
        _minimumCorrelationConfidence = minimumCorrelationConfidence;
        int capacity = checked(_maxDelaySamples + MaximumAnalysisWindow16k + 320);
        _renderHistory = new float[Math.Max(2048, capacity)];
        _captureHistory = new float[_renderHistory.Length];

        if (_maxDelaySamples > 0)
        {
            int maxWindowDownsampled = MaximumAnalysisWindow16k / DownsampleFactor;
            int maxDelayDownsampled = _maxDelaySamples / DownsampleFactor;
            int fftSize = Radix2Fft.NextPowerOfTwo(checked(maxWindowDownsampled + maxDelayDownsampled + 1));
            _fft = new Radix2Fft(fftSize);
            _captureReal = new double[fftSize];
            _captureImag = new double[fftSize];
            _renderReal = new double[fftSize];
            _renderImag = new double[fftSize];
            _crossReal = new double[fftSize];
            _crossImag = new double[fftSize];
        }
        else
        {
            _captureReal = [];
            _captureImag = [];
            _renderReal = [];
            _renderImag = [];
            _crossReal = [];
            _crossImag = [];
        }
    }

    public RenderDelayEstimate Process(ReadOnlySpan<float> render, ReadOnlySpan<float> microphone)
    {
        if (render.Length != microphone.Length)
            throw new ArgumentException("Render and capture hop lengths must match.", nameof(microphone));

        RenderDelayEstimate result = _primary.TryEstimate(render, microphone, out AcousticPathDelayEstimate primaryEstimate)
            ? new RenderDelayEstimate(
                HasEstimate: true,
                primaryEstimate.DelaySamples,
                primaryEstimate.IsRefined ? 0.95 : 0.65,
                primaryEstimate.IsRefined)
            : default;
        Append(render, microphone);
        if (result.IsRefined)
            return result;

        if (--_fallbackCountdown > 0)
            return result;
        _fallbackCountdown = FallbackHopInterval;
        RenderDelayEstimate correlation = TryEstimateGccPhat();
        return TryPromoteCorrelation(in correlation, out RenderDelayEstimate promoted) ? promoted : result;
    }

    public void Reset()
    {
        _primary.Reset();
        Array.Clear(_renderHistory);
        Array.Clear(_captureHistory);
        _writeIndex = 0;
        _count = 0;
        _totalSamples = 0;
        _fallbackCountdown = 0;
        ResetCorrelationCandidate();
    }

    public void Dispose()
    {
        _primary.Dispose();
    }

    private void Append(ReadOnlySpan<float> render, ReadOnlySpan<float> microphone)
    {
        int capacity = _renderHistory.Length;
        int offset = 0;
        int remaining = render.Length;
        while (remaining > 0)
        {
            int run = Math.Min(remaining, capacity - _writeIndex);
            Span<float> renderRun = _renderHistory.AsSpan(_writeIndex, run);
            Span<float> captureRun = _captureHistory.AsSpan(_writeIndex, run);
            for (int i = 0; i < run; i++)
            {
                float renderSample = render[offset + i];
                float captureSample = microphone[offset + i];
                renderRun[i] = float.IsFinite(renderSample) ? renderSample : 0;
                captureRun[i] = float.IsFinite(captureSample) ? captureSample : 0;
            }

            _writeIndex += run;
            if (_writeIndex == capacity)
                _writeIndex = 0;
            _count = Math.Min(capacity, _count + run);
            _totalSamples += run;
            offset += run;
            remaining -= run;
        }
    }

    private RenderDelayEstimate TryEstimateGccPhat()
    {
        if (_fft is null || _maxDelaySamples == 0 || _count < MinimumAnalysisWindow16k + DownsampleFactor * 16 + AntiAliasRadius16k)
            return default;

        int analysisWindow16k = (int)Math.Clamp(_count / 2, MinimumAnalysisWindow16k, MaximumAnalysisWindow16k);
        analysisWindow16k -= analysisWindow16k % DownsampleFactor;
        long historyStart = _totalSamples - _count;
        long captureStart = _totalSamples - analysisWindow16k;
        if (captureStart < historyStart + AntiAliasRadius16k)
            return default;

        int availableMaxDelay16k = (int)Math.Min(_maxDelaySamples, Math.Max(0, captureStart - (historyStart + AntiAliasRadius16k)));
        int availableMaxDelayDownsampled = availableMaxDelay16k / DownsampleFactor;
        int windowDownsampled = analysisWindow16k / DownsampleFactor;
        if (availableMaxDelayDownsampled < 16 || windowDownsampled < 256)
            return default;

        int renderLengthDownsampled = windowDownsampled + availableMaxDelayDownsampled;
        int n = _fft.Size;
        if (renderLengthDownsampled > n)
            return default;

        long renderSearchStart = captureStart - (long)availableMaxDelayDownsampled * DownsampleFactor;
        Array.Clear(_captureReal);
        Array.Clear(_captureImag);
        Array.Clear(_renderReal);
        Array.Clear(_renderImag);

        double captureMean = FillDownsampled(_captureHistory, captureStart, windowDownsampled, _captureReal);
        double renderMean = FillDownsampled(_renderHistory, renderSearchStart, renderLengthDownsampled, _renderReal);

        // Remove DC and apply a Hann window to the capture segment to suppress spectral leakage.
        double captureEnergy = 0;
        double angleStep = 2.0 * Math.PI / Math.Max(1, windowDownsampled - 1);
        double cosStep = Math.Cos(angleStep);
        double cosPrev = 1.0;
        double cosCurr = cosStep;
        for (int i = 0; i < windowDownsampled; i++)
        {
            double c;
            if (i == 0)
            {
                c = 1.0;
            }
            else if (i == 1)
            {
                c = cosStep;
            }
            else
            {
                c = 2.0 * cosStep * cosCurr - cosPrev;
                cosPrev = cosCurr;
                cosCurr = c;
            }
            double centered = _captureReal[i] - captureMean;
            captureEnergy += centered * centered;
            _captureReal[i] = centered * 0.5 * (1.0 - c);
        }

        double renderEnergy = 0;
        for (int i = 0; i < renderLengthDownsampled; i++)
        {
            double centered = _renderReal[i] - renderMean;
            renderEnergy += centered * centered;
            _renderReal[i] = centered;
        }

        if (captureEnergy < MinSignalRms * MinSignalRms * windowDownsampled || renderEnergy < MinSignalRms * MinSignalRms * renderLengthDownsampled)
            return default;

        _fft.Forward(_captureReal, _captureImag);
        _fft.Forward(_renderReal, _renderImag);

        Array.Clear(_crossReal);
        Array.Clear(_crossImag);

        int half = n >> 1;
        int minBin = Math.Max(1, (int)Math.Ceiling(100.0 * n / DownsampledRateHz));
        int maxBin = Math.Min(half - 1, (int)Math.Floor(1850.0 * n / DownsampledRateHz));

        double magSum = 0;
        int binCount = maxBin - minBin + 1;
        for (int m = minBin; m <= maxBin; m++)
        {
            double ar = _captureReal[m];
            double ai = _captureImag[m];
            double br = _renderReal[m];
            double bi = _renderImag[m];
            // conj(A) * B => IFFT index k equals lag d = availableMaxDelayDownsampled - k.
            double cr = ar * br + ai * bi;
            double ci = ar * bi - ai * br;
            _crossReal[m] = cr;
            _crossImag[m] = ci;
            magSum += Math.Sqrt(cr * cr + ci * ci);
        }

        double meanMag = binCount > 0 ? magSum / binCount : 0;
        if (meanMag <= 1e-12)
            return default;

        double floor = Math.Max(1e-12, meanMag * PhatFloorFraction);
        for (int m = minBin; m <= maxBin; m++)
        {
            double cr = _crossReal[m];
            double ci = _crossImag[m];
            double mag = Math.Sqrt(cr * cr + ci * ci);
            double weight = 1.0 / Math.Pow(mag + floor, PhatCompressionExponent);
            double wr = cr * weight;
            double wi = ci * weight;
            _crossReal[m] = wr;
            _crossImag[m] = wi;
            int mirror = n - m;
            _crossReal[mirror] = wr;
            _crossImag[mirror] = -wi;
        }

        _fft.Inverse(_crossReal, _crossImag);

        int lagCount = availableMaxDelayDownsampled + 1;
        int peakIndex = 0;
        double peakValue = 0;
        for (int k = 0; k < lagCount; k++)
        {
            double v = Math.Abs(_crossReal[k]);
            if (v > peakValue)
            {
                peakValue = v;
                peakIndex = k;
            }
        }

        if (peakValue <= 1e-12)
            return default;

        // Asymmetric room-acoustics guard: allow up to 30 ms of early reflections after the direct
        // path (smaller k = larger delay) and 8 ms before it (larger k = smaller delay), bounded so
        // at least half of the searched lag range contributes to the background noise floor.
        int preGuard = Math.Min(32, Math.Max(4, lagCount / 8));
        int postGuard = Math.Min(120, Math.Max(8, lagCount / 4));
        int excludeLow = Math.Max(0, peakIndex - postGuard);
        int excludeHigh = Math.Min(lagCount - 1, peakIndex + preGuard);

        double bgSqSum = 0;
        double secondPeak = 0;
        int bgCount = 0;
        for (int k = 0; k < lagCount; k++)
        {
            if (k >= excludeLow && k <= excludeHigh)
                continue;

            double raw = _crossReal[k];
            double v = Math.Abs(raw);
            bgSqSum += raw * raw;
            if (v > secondPeak)
                secondPeak = v;
            bgCount++;
        }

        if (bgCount < 16)
            return default;

        // Signed background RMS is the true standard deviation of zero-mean cross-correlation
        // sidelobes (whereas std(|g|) shrinks by sqrt(1 - 2/pi) ~= 0.603 and inflates Z-scores).
        double bgRms = Math.Sqrt(bgSqSum / bgCount);
        double zScore = peakValue / (bgRms + 1e-12);
        double secondPeakRatio = secondPeak > 1e-12 ? peakValue / secondPeak : double.PositiveInfinity;

        if (zScore < MinimumPeakZScore || secondPeakRatio < MinimumSecondPeakRatio)
            return default;

        // Causal direct-path (leading-edge) refinement: in reverberant rooms an early reflection
        // 2-30 ms after the direct path can exceed the direct-path peak. Overestimating delay
        // makes direct-path echo appear non-causal to downstream DTD/AEC, so select the earliest
        // strong local peak (largest k = smallest delay) within 30 ms ahead of the global peak.
        int selectedIndex = peakIndex;
        double selectedValue = peakValue;
        int leadStart = peakIndex + Math.Max(2, 2 * DownsampledRateHz / 1000);
        int leadEnd = Math.Min(lagCount - 1, peakIndex + Math.Min(120, Math.Max(8, lagCount / 4)));
        double directPathFloor = Math.Max(peakValue * 0.50, bgRms * 5.5);
        for (int k = leadEnd; k >= leadStart; k--)
        {
            double v = Math.Abs(_crossReal[k]);
            if (v < directPathFloor)
                continue;
            double prev = k > 0 ? Math.Abs(_crossReal[k - 1]) : 0;
            double next = k + 1 < lagCount ? Math.Abs(_crossReal[k + 1]) : 0;
            if (v >= prev && v >= next)
            {
                selectedIndex = k;
                selectedValue = v;
                break;
            }
        }

        // Parabolic sub-bin interpolation on the selected direct-path peak for sub-millisecond accuracy.
        double subBinOffset = 0;
        if (selectedIndex > 0 && selectedIndex < lagCount - 1)
        {
            double left = Math.Abs(_crossReal[selectedIndex - 1]);
            double right = Math.Abs(_crossReal[selectedIndex + 1]);
            double denominator = left - 2.0 * selectedValue + right;
            if (denominator < -1e-12)
                subBinOffset = Math.Clamp(0.5 * (left - right) / denominator, -0.5, 0.5);
        }

        double delay16k = Math.Clamp((availableMaxDelayDownsampled - (selectedIndex + subBinOffset)) * DownsampleFactor, 0.0, availableMaxDelay16k);
        double zNorm = Math.Clamp((zScore - MinimumPeakZScore) / 8.0, 0.0, 1.0);
        double ratioScore = Math.Clamp((Math.Min(secondPeakRatio, 4.0) - MinimumSecondPeakRatio) / 1.25, 0.0, 1.0);
        double confidence = Math.Clamp(0.58 + 0.25 * zNorm + 0.12 * ratioScore, 0.58, 0.95);
        return new RenderDelayEstimate(HasEstimate: true, delay16k, confidence, IsRefined: false, IsCorrelationFallback: true);
    }

    private double FillDownsampled(float[] ring, long startSample16k, int countDownsampled, double[] destination)
    {
        int capacity = ring.Length;
        double sum = 0;
        int spanLength = checked((countDownsampled - 1) * DownsampleFactor + 2 * AntiAliasRadius16k + 1);
        if (countDownsampled > 0 && TryResolveWindow(startSample16k - AntiAliasRadius16k, spanLength, out int baseIndex))
        {
            for (int i = 0; i < countDownsampled; i++)
            {
                int idx = baseIndex;
                double s0 = ring[idx];
                if (++idx == capacity) idx = 0;
                double s1 = ring[idx];
                if (++idx == capacity) idx = 0;
                double s2 = ring[idx];
                if (++idx == capacity) idx = 0;
                double s3 = ring[idx];
                if (++idx == capacity) idx = 0;
                double s4 = ring[idx];
                if (++idx == capacity) idx = 0;
                double s5 = ring[idx];
                if (++idx == capacity) idx = 0;
                double s6 = ring[idx];
                // Symmetric 7-tap Bartlett anti-aliasing kernel [1, 2, 3, 4, 3, 2, 1] / 16 (zero phase bias).
                double avg = (s0 + 2.0 * s1 + 3.0 * s2 + 4.0 * s3 + 3.0 * s4 + 2.0 * s5 + s6) * (1.0 / 16.0);
                destination[i] = avg;
                sum += avg;
                baseIndex += DownsampleFactor;
                if (baseIndex >= capacity)
                    baseIndex -= capacity;
            }
        }
        else
        {
            for (int i = 0; i < countDownsampled; i++)
            {
                long pos = startSample16k + (long)i * DownsampleFactor;
                double avg = (Read(ring, pos - 3) + 2.0 * Read(ring, pos - 2) + 3.0 * Read(ring, pos - 1) + 4.0 * Read(ring, pos) +
                    3.0 * Read(ring, pos + 1) + 2.0 * Read(ring, pos + 2) + Read(ring, pos + 3)) * (1.0 / 16.0);
                destination[i] = avg;
                sum += avg;
            }
        }
        return countDownsampled > 0 ? sum / countDownsampled : 0;
    }

    private bool TryPromoteCorrelation(in RenderDelayEstimate correlation, out RenderDelayEstimate promoted)
    {
        if (!correlation.HasEstimate || correlation.Confidence < _minimumCorrelationConfidence)
        {
            if (++_correlationCandidateAge > 3)
                ResetCorrelationCandidate();
            promoted = default;
            return false;
        }

        _correlationCandidateAge = 0;
        int toleranceSamples = Math.Max(16, _correlationStabilityToleranceSamples);
        if (_correlationCandidateCount == 0 || Math.Abs(correlation.DelaySamples - _correlationCandidateDelay) > toleranceSamples)
        {
            _correlationCandidateCount = 1;
            _correlationCandidateDelay = correlation.DelaySamples;
            _correlationCandidateConfidence = correlation.Confidence;
        }
        else
        {
            _correlationCandidateCount++;
            double weight = 1.0 / _correlationCandidateCount;
            _correlationCandidateDelay += (correlation.DelaySamples - _correlationCandidateDelay) * weight;
            _correlationCandidateConfidence += (correlation.Confidence - _correlationCandidateConfidence) * weight;
        }

        if (_correlationCandidateCount < RequiredConsistentFallbacks)
        {
            promoted = default;
            return false;
        }

        promoted = new RenderDelayEstimate(
            HasEstimate: true,
            DelaySamples: _correlationCandidateDelay,
            Confidence: _correlationCandidateConfidence,
            IsCorrelationFallback: true);
        ResetCorrelationCandidate();
        return true;
    }

    private void ResetCorrelationCandidate()
    {
        _correlationCandidateCount = 0;
        _correlationCandidateAge = 0;
        _correlationCandidateDelay = 0;
        _correlationCandidateConfidence = 0;
    }

    private bool TryResolveWindow(long absoluteStart, int length, out int startIndex)
    {
        startIndex = 0;
        long historyStart = _totalSamples - _count;
        long offset = absoluteStart - historyStart;
        if (length <= 0 || offset < 0 || offset + length > _count)
            return false;

        int oldestIndex = _writeIndex - _count;
        if (oldestIndex < 0)
            oldestIndex += _renderHistory.Length;
        int index = oldestIndex + checked((int)offset);
        if (index >= _renderHistory.Length)
            index -= _renderHistory.Length;
        startIndex = index;
        return true;
    }

    private float Read(float[] buffer, long absoluteSample)
    {
        long start = _totalSamples - _count;
        long offset = absoluteSample - start;
        if (offset < 0 || offset >= _count)
            return 0;
        int oldestIndex = _writeIndex - _count;
        if (oldestIndex < 0)
            oldestIndex += _renderHistory.Length;
        int index = oldestIndex + checked((int)offset);
        if (index >= _renderHistory.Length)
            index -= _renderHistory.Length;
        return buffer[index];
    }
}
