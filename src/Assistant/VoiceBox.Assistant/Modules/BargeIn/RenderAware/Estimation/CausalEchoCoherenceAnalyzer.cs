using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;

/// <summary>
/// Allocation-free causal acoustic feature extractor for playback barge-in detection:
/// 90 Hz high-pass RMS conditioning (DC/hum rejection) and pre-emphasized multi-lag
/// normalized cross-correlation over a causal neighborhood around the aligned render delay.
/// </summary>
internal sealed class CausalEchoCoherenceAnalyzer
{
    // 1-pole high-pass at ~90 Hz (16 kHz): alpha = 1 / (1 + 2*pi*90/16000) ~= 0.96586.
    private const double HighPassAlpha = 0.96586;
    // Standard speech pre-emphasis flattens glottal tilt and removes DC/hum and low-frequency
    // pitch periodicity so uncorrelated speakers do not align spuriously across multi-lag shifts.
    private const double PreEmphasisAlpha = 0.85;
    private const int DefaultMicrophoneWindowSamples = 960; // 60 ms @ 16 kHz
    private const int DefaultPreLagSamples = 32;            // -2 ms
    private const int DefaultPostLagSamples = 128;          // +8 ms
    private const int FftSize = 2048;

    private readonly Radix2Fft _fft = new(FftSize);
    private readonly float[] _micRing = new float[DefaultMicrophoneWindowSamples];
    private readonly float[] _micLinear = new float[DefaultMicrophoneWindowSamples];
    private readonly float[] _renderSlice = new float[FftSize];
    private readonly double[] _targetReal = new double[FftSize];
    private readonly double[] _targetImag = new double[FftSize];
    private readonly double[] _renderReal = new double[FftSize];
    private readonly double[] _renderImag = new double[FftSize];
    private readonly double[] _crossReal = new double[FftSize];
    private readonly double[] _crossImag = new double[FftSize];
    private readonly double[] _prefixRenderSq = new double[FftSize + 1];

    private int _micWriteIndex;
    private int _micCount;
    private double _micHpPrevIn;
    private double _micHpPrevOut;
    private bool _micHpInitialized;

    public int MicrophoneWindowCount => _micCount;

    public void AppendMicrophoneHop(ReadOnlySpan<float> rawMicrophoneHop, out double rawRms)
    {
        if (rawMicrophoneHop.IsEmpty)
        {
            rawRms = 0;
            return;
        }

        double rawEnergy = 0;
        int capacity = _micRing.Length;
        for (int i = 0; i < rawMicrophoneHop.Length; i++)
        {
            float raw = rawMicrophoneHop[i];
            float finite = float.IsFinite(raw) ? raw : 0f;
            rawEnergy += (double)(finite * finite);
            double sample = finite;
            double filtered;
            if (!_micHpInitialized)
            {
                _micHpInitialized = true;
                _micHpPrevIn = sample;
                _micHpPrevOut = 0.0;
                filtered = 0.0;
            }
            else
            {
                filtered = HighPassAlpha * (_micHpPrevOut + sample - _micHpPrevIn);
                _micHpPrevIn = sample;
                _micHpPrevOut = filtered;
            }

            _micRing[_micWriteIndex] = (float)filtered;
            if (++_micWriteIndex == capacity)
                _micWriteIndex = 0;
            if (_micCount < capacity)
                _micCount++;
        }

        rawRms = Math.Sqrt(rawEnergy / rawMicrophoneHop.Length);
    }

    public static double ComputeHighPassRms(ReadOnlySpan<float> hop)
    {
        if (hop.IsEmpty)
            return 0;

        double sum = 0;
        for (int i = 0; i < hop.Length; i++)
        {
            float s = hop[i];
            if (float.IsFinite(s))
                sum += s;
        }

        double mean = sum / hop.Length;
        double prevIn = (float.IsFinite(hop[0]) ? hop[0] : 0.0) - mean;
        double prevOut = prevIn;
        double energy = prevOut * prevOut;
        for (int i = 1; i < hop.Length; i++)
        {
            double currIn = (float.IsFinite(hop[i]) ? hop[i] : 0.0) - mean;
            double currOut = HighPassAlpha * (prevOut + currIn - prevIn);
            energy += currOut * currOut;
            prevIn = currIn;
            prevOut = currOut;
        }

        return Math.Sqrt(energy / hop.Length);
    }

    public double ComputeMicrophoneRenderCorrelation(
        BoundedFractionalRenderBuffer renderBuffer,
        double hopAlignedRenderStartSample,
        int hopLength = 320,
        int preLagSamples = DefaultPreLagSamples,
        int postLagSamples = DefaultPostLagSamples)
    {
        if (_micCount < 16)
            return 0;

        int w = _micCount;
        CopyMicrophoneWindow(w, _micLinear);
        double windowAlignedRenderStart = hopAlignedRenderStartSample - (w - hopLength);
        return ComputeSignalRenderCorrelation(_micLinear.AsSpan(0, w), renderBuffer, windowAlignedRenderStart, preLagSamples, postLagSamples);
    }

    public double ComputeSignalRenderCorrelation(
        ReadOnlySpan<float> targetWindow,
        BoundedFractionalRenderBuffer renderBuffer,
        double alignedRenderStartSample,
        int preLagSamples = DefaultPreLagSamples,
        int postLagSamples = DefaultPostLagSamples)
    {
        int w = targetWindow.Length;
        if (w < 16 || renderBuffer.Count < w || !double.IsFinite(alignedRenderStartSample))
            return 0;

        int maxLagSpan = FftSize - w;
        if (maxLagSpan < 0)
            return 0;

        int clampedPost = Math.Clamp(postLagSamples, 0, maxLagSpan);
        int clampedPre = Math.Clamp(preLagSamples, 0, Math.Max(0, maxLagSpan - clampedPost));

        int actualPost = Math.Clamp((int)Math.Floor(alignedRenderStartSample - renderBuffer.StartSample), 0, clampedPost);
        int actualPre = Math.Clamp((int)Math.Floor((renderBuffer.EndSampleExclusive - 1) - (alignedRenderStartSample + w)), 0, clampedPre);
        double renderReadStart = alignedRenderStartSample - actualPost;
        int renderLen = w + actualPost + actualPre;

        if (!renderBuffer.TryRead(renderReadStart, _renderSlice.AsSpan(0, renderLen)))
        {
            actualPost = 0;
            actualPre = 0;
            renderReadStart = alignedRenderStartSample;
            renderLen = w;
            if (!renderBuffer.TryRead(renderReadStart, _renderSlice.AsSpan(0, renderLen)))
                return 0;
        }

        return ComputePreEmphasizedCorrelation(targetWindow, _renderSlice.AsSpan(0, renderLen), actualPost + actualPre);
    }

    public double ComputePreEmphasizedCorrelation(ReadOnlySpan<float> targetWindow, ReadOnlySpan<float> renderWindow, int maxLagOffset)
    {
        int w = targetWindow.Length;
        int rLen = renderWindow.Length;
        if (w < 16 || rLen < w || rLen > FftSize)
            return 0;

        int lagCount = Math.Min(maxLagOffset, rLen - w) + 1;
        int wPe = w - 1;
        int rPe = rLen - 1;

        Array.Clear(_targetReal);
        Array.Clear(_targetImag);
        Array.Clear(_renderReal);
        Array.Clear(_renderImag);

        double targetEnergy = 0;
        double prevTarget = float.IsFinite(targetWindow[0]) ? targetWindow[0] : 0.0;
        for (int i = 0; i < wPe; i++)
        {
            double curr = float.IsFinite(targetWindow[i + 1]) ? targetWindow[i + 1] : 0.0;
            double pe = curr - PreEmphasisAlpha * prevTarget;
            prevTarget = curr;
            _targetReal[i] = pe;
            targetEnergy += pe * pe;
        }

        if (targetEnergy <= 1e-12)
            return 0;

        _prefixRenderSq[0] = 0;
        double prevRender = float.IsFinite(renderWindow[0]) ? renderWindow[0] : 0.0;
        for (int i = 0; i < rPe; i++)
        {
            double curr = float.IsFinite(renderWindow[i + 1]) ? renderWindow[i + 1] : 0.0;
            double pe = curr - PreEmphasisAlpha * prevRender;
            prevRender = curr;
            _renderReal[i] = pe;
            _prefixRenderSq[i + 1] = _prefixRenderSq[i] + pe * pe;
        }

        if (_prefixRenderSq[rPe] <= 1e-12)
            return 0;

        // Fast zero-lag path when lagCount == 1 avoids FFT overhead.
        if (lagCount == 1)
        {
            double dot = 0;
            for (int i = 0; i < wPe; i++)
                dot += _targetReal[i] * _renderReal[i];
            double denom = Math.Sqrt(targetEnergy * _prefixRenderSq[wPe]);
            return denom > 1e-12 ? Math.Clamp(dot / denom, -1.0, 1.0) : 0;
        }

        _fft.Forward(_targetReal, _targetImag);
        _fft.Forward(_renderReal, _renderImag);

        // conj(Target) * Render => IFFT[k] = sum_i peTarget[i] * peRender[i + k].
        for (int m = 0; m < FftSize; m++)
        {
            double tr = _targetReal[m];
            double ti = _targetImag[m];
            double rr = _renderReal[m];
            double ri = _renderImag[m];
            _crossReal[m] = tr * rr + ti * ri;
            _crossImag[m] = tr * ri - ti * rr;
        }

        _fft.Inverse(_crossReal, _crossImag);

        double bestSigned = 0;
        double bestAbs = 0;
        for (int k = 0; k < lagCount; k++)
        {
            double rEnergy = _prefixRenderSq[k + wPe] - _prefixRenderSq[k];
            if (rEnergy <= 1e-12)
                continue;

            double corr = _crossReal[k] / Math.Sqrt(targetEnergy * rEnergy);
            double absCorr = Math.Abs(corr);
            if (absCorr > bestAbs)
            {
                bestAbs = absCorr;
                bestSigned = corr;
            }
        }

        return Math.Clamp(bestSigned, -1.0, 1.0);
    }

    public void Reset()
    {
        Array.Clear(_micRing);
        _micWriteIndex = 0;
        _micCount = 0;
        _micHpPrevIn = 0;
        _micHpPrevOut = 0;
        _micHpInitialized = false;
    }

    private void CopyMicrophoneWindow(int length, float[] destination)
    {
        int capacity = _micRing.Length;
        int start = _micWriteIndex - length;
        if (start < 0)
            start += capacity;

        int firstRun = Math.Min(length, capacity - start);
        _micRing.AsSpan(start, firstRun).CopyTo(destination.AsSpan(0, firstRun));
        if (firstRun < length)
            _micRing.AsSpan(0, length - firstRun).CopyTo(destination.AsSpan(firstRun, length - firstRun));
    }
}
