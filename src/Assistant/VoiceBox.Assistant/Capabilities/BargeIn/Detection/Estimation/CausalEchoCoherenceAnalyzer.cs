using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Timeline;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Estimation;

/// <summary>
/// 零分配因果声学相干分析器：90 Hz 一阶高通 RMS 调理 + 预加重多滞后归一化互相关。
/// </summary>
internal sealed class CausalEchoCoherenceAnalyzer
{
    private const double HighPassAlpha = 0.96586;
    private const double PreEmphasisAlpha = 0.85;
    private const int DefaultMicrophoneWindowSamples = 960;
    private const int DefaultPreLagSamples = 32;
    private const int DefaultPostLagSamples = 128;
    private const int CompactFftSize = 1024;
    private const int FftSize = 2048;

    private readonly Radix2Fft _fftCompact = new(CompactFftSize);
    private readonly Radix2Fft _fft = new(FftSize);
    private readonly float[] _micRing = new float[DefaultMicrophoneWindowSamples];
    private readonly float[] _micLinear = new float[DefaultMicrophoneWindowSamples];
    private readonly float[] _renderSlice = new float[FftSize];
    private readonly double[] _targetReal = new double[FftSize];
    private readonly double[] _renderReal = new double[FftSize];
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
        int writeIndex = _micWriteIndex;
        int startIndex = 0;
        if (!_micHpInitialized)
        {
            float raw0 = rawMicrophoneHop[0];
            float finite0 = float.IsFinite(raw0) ? raw0 : 0f;
            rawEnergy += (double)(finite0 * finite0);
            _micHpInitialized = true;
            _micHpPrevIn = finite0;
            _micHpPrevOut = 0.0;
            _micRing[writeIndex] = 0f;
            if (++writeIndex == capacity)
                writeIndex = 0;
            startIndex = 1;
        }

        double prevIn = _micHpPrevIn;
        double prevOut = _micHpPrevOut;
        float[] micRing = _micRing;
        for (int i = startIndex; i < rawMicrophoneHop.Length; i++)
        {
            float raw = rawMicrophoneHop[i];
            float finite = float.IsFinite(raw) ? raw : 0f;
            rawEnergy += (double)(finite * finite);
            double sample = finite;
            double filtered = HighPassAlpha * (prevOut + sample - prevIn);
            prevIn = sample;
            prevOut = filtered;

            micRing[writeIndex] = (float)filtered;
            if (++writeIndex == capacity)
                writeIndex = 0;
        }

        _micHpPrevIn = prevIn;
        _micHpPrevOut = prevOut;
        _micWriteIndex = writeIndex;
        _micCount = Math.Min(capacity, _micCount + rawMicrophoneHop.Length);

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

        if (lagCount == 1)
        {
            double dot = 0;
            for (int i = 0; i < wPe; i++)
                dot += _targetReal[i] * _renderReal[i];
            double denom = Math.Sqrt(targetEnergy * _prefixRenderSq[wPe]);
            return denom > 1e-12 ? Math.Clamp(dot / denom, -1.0, 1.0) : 0;
        }

        Radix2Fft fft = rPe <= CompactFftSize ? _fftCompact : _fft;
        int n = fft.Size;
        int half = n >> 1;
        if (wPe < n)
            Array.Clear(_targetReal, wPe, n - wPe);
        if (rPe < n)
            Array.Clear(_renderReal, rPe, n - rPe);

        fft.Forward(_targetReal, _renderReal);

        _crossReal[0] = _targetReal[0] * _renderReal[0];
        _crossImag[0] = 0.0;
        _crossReal[half] = _targetReal[half] * _renderReal[half];
        _crossImag[half] = 0.0;
        for (int m = 1; m < half; m++)
        {
            int mirror = n - m;
            double a = _targetReal[m];
            double b = _renderReal[m];
            double c = _targetReal[mirror];
            double d = _renderReal[mirror];
            _crossReal[m] = 0.5 * (a * d + b * c);
            _crossImag[m] = 0.25 * ((c * c + d * d) - (a * a + b * b));
        }

        fft.InverseHermitianReal(_crossReal.AsSpan(0, half + 1), _crossImag.AsSpan(0, half + 1), _targetReal, _renderReal, _crossReal.AsSpan(0, lagCount));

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
