namespace VoiceBox.Speaker.Streaming.Internal;

/// <summary>
/// Thread-safe, zero-state 80-dim Povey Kaldi log-mel FBank frontend matching Python
/// <c>TorchKaldiFbank</c> and <c>kaldi_native_fbank</c> to &lt; 1e-4 max absolute error.
/// Applies zero-state per-frame gain removal (<c>r_t = x_t - mean_F(x_t)</c>) followed by fixed
/// anchor/global CMVN and <c>clamp(-5, 5)</c>, holding zero mutable state between frames.
/// </summary>
internal sealed class StatelessKaldiFbank
{
    public const int SampleRate = 16000;
    public const int FrameLength = 400;
    public const int FrameShift = 160;
    public const int StepSamples = 320;
    public const int FftSize = 512;
    public const int NumBins = 80;
    private const float LowFreqHz = 20f;
    private const float HighFreqHz = SampleRate / 2f;
    private const float PreemphCoef = 0.97f;
    private const float SampleScale = 32768f;
    private const float LogFloor = 1.1920929e-7f;

    private readonly float[] _window;
    private readonly int[] _melStart;
    private readonly float[][] _melWeights;
    private readonly float[] _twiddleRe;
    private readonly float[] _twiddleIm;
    private readonly int[] _bitReverse;

    public StatelessKaldiFbank()
    {
        _window = ComputePoveyWindow(FrameLength);
        (_melStart, _melWeights) = ComputeMelFilters(NumBins, FftSize, SampleRate, LowFreqHz, HighFreqHz);
        (_twiddleRe, _twiddleIm) = ComputeFftTwiddles(FftSize);
        _bitReverse = ComputeBitReverse(FftSize);
    }

    /// <summary>Number of complete 10ms FBank frames extractable from <paramref name="sampleCount"/> samples (snip_edges=true).</summary>
    public static int CountFrames(int sampleCount) => sampleCount < FrameLength ? 0 : (sampleCount - FrameLength) / FrameShift + 1;

    /// <summary>Number of complete 20ms steps (each consuming 2 FBank frames) extractable from <paramref name="sampleCount"/> samples.</summary>
    public static int CountSteps(int sampleCount) => CountFrames(sampleCount) / 2;

    /// <summary>
    /// Computes normalized stateless FBank frames <c>[frameCount, 80]</c> and per-20ms-step RMS
    /// <c>[frameCount / 2]</c> from raw float32 PCM in <c>[-1, 1]</c>. Zero heap allocations.
    /// </summary>
    public void ComputeNormalizedFrames(
        ReadOnlySpan<float> pcmSamples,
        int frameCount,
        ReadOnlySpan<float> anchorMean,
        ReadOnlySpan<float> globalStd,
        float stdFloor,
        float clampVal,
        Span<float> dstNormalizedFbank,
        Span<float> dstStepRms)
    {
        if (frameCount <= 0)
            return;

        int stepCount = frameCount / 2;
        Span<float> rawFrame = stackalloc float[NumBins];
        Span<float> invStd = stackalloc float[NumBins];
        for (int b = 0; b < NumBins; b++)
            invStd[b] = 1f / MathF.Max(globalStd[b], stdFloor);

        float prevRmsSq = 0f;
        for (int f = 0; f < frameCount; f++)
        {
            ComputeRawFrame(pcmSamples.Slice(f * FrameShift, FrameLength), rawFrame, out float frameRms);

            float frameMean = 0f;
            for (int b = 0; b < NumBins; b++)
                frameMean += rawFrame[b];
            frameMean /= NumBins;

            Span<float> dst = dstNormalizedFbank.Slice(f * NumBins, NumBins);
            for (int b = 0; b < NumBins; b++)
            {
                float val = (rawFrame[b] - frameMean - anchorMean[b]) * invStd[b];
                dst[b] = float.IsFinite(val) ? Math.Clamp(val, -clampVal, clampVal) : 0f;
            }

            if ((f & 1) == 0)
            {
                prevRmsSq = frameRms * frameRms;
            }
            else
            {
                int stepIdx = f >> 1;
                if (stepIdx < stepCount && !dstStepRms.IsEmpty)
                    dstStepRms[stepIdx] = MathF.Sqrt(0.5f * (prevRmsSq + frameRms * frameRms));
            }
        }
    }

    /// <summary>Accumulates gain-removed FBank residuals <c>r_t = x_t - mean_F(x_t)</c> on active frames.</summary>
    public bool TryAccumulateDeviceResidual(ReadOnlySpan<float> pcmSamples, float minFrameRms, Span<double> dstResidualSum, out int activeFrames)
    {
        activeFrames = 0;
        if (dstResidualSum.Length < NumBins)
            return false;
        int totalFrames = CountFrames(pcmSamples.Length);
        if (totalFrames <= 0)
            return false;

        Span<float> rawFrame = stackalloc float[NumBins];
        for (int f = 0; f < totalFrames; f++)
        {
            ComputeRawFrame(pcmSamples.Slice(f * FrameShift, FrameLength), rawFrame, out float rms);
            if (!float.IsFinite(rms) || rms < minFrameRms)
                continue;

            double mean = 0;
            bool finite = true;
            for (int b = 0; b < NumBins; b++)
            {
                if (!float.IsFinite(rawFrame[b]))
                {
                    finite = false;
                    break;
                }
                mean += rawFrame[b];
            }
            if (!finite)
                continue;

            mean /= NumBins;
            for (int b = 0; b < NumBins; b++)
                dstResidualSum[b] += rawFrame[b] - mean;
            activeFrames++;
        }

        return activeFrames > 0;
    }

    /// <summary>Computes a single raw 80-dim log-mel FBank frame and its raw [-1, 1] RMS (zero allocations).</summary>
    internal void ComputeRawFrame(ReadOnlySpan<float> frameSamples, Span<float> dstMel, out float rms)
    {
        Span<float> re = stackalloc float[FftSize];
        double sumSq = 0;
        double dcSum = 0;
        for (int j = 0; j < FrameLength; j++)
        {
            float sample = frameSamples[j];
            float raw = float.IsFinite(sample) ? sample : 0f;
            sumSq += (double)raw * raw;
            float scaled = raw * SampleScale;
            re[j] = scaled;
            dcSum += scaled;
        }
        rms = (float)Math.Sqrt(sumSq / FrameLength);

        float dcMean = (float)(dcSum / FrameLength);
        for (int j = 0; j < FrameLength; j++)
            re[j] -= dcMean;

        for (int j = FrameLength - 1; j >= 1; j--)
            re[j] -= PreemphCoef * re[j - 1];
        re[0] -= PreemphCoef * re[0];

        for (int j = 0; j < FrameLength; j++)
            re[j] *= _window[j];
        re[FrameLength..].Clear();

        Span<float> im = stackalloc float[FftSize];
        im.Clear();
        Fft(re, im);

        int numFftBins = FftSize / 2;
        Span<float> power = stackalloc float[numFftBins];
        for (int j = 0; j < numFftBins; j++)
        {
            float r = re[j];
            float ii = im[j];
            power[j] = r * r + ii * ii;
        }

        for (int b = 0; b < NumBins; b++)
        {
            float[] w = _melWeights[b];
            int start = _melStart[b];
            float sum = 0f;
            for (int j = 0; j < w.Length; j++)
                sum += w[j] * power[start + j];
            dstMel[b] = MathF.Log(float.IsFinite(sum) && sum > LogFloor ? sum : LogFloor);
        }
    }

    private void Fft(Span<float> re, Span<float> im)
    {
        int n = re.Length;
        for (int i = 0; i < n; i++)
        {
            int j = _bitReverse[i];
            if (i < j)
            {
                (re[i], re[j]) = (re[j], re[i]);
                (im[i], im[j]) = (im[j], im[i]);
            }
        }

        int twPos = 0;
        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            for (int i = 0; i < n; i += len)
            {
                for (int k = 0; k < half; k++)
                {
                    float wRe = _twiddleRe[twPos + k];
                    float wIm = _twiddleIm[twPos + k];
                    float aRe = re[i + k];
                    float aIm = im[i + k];
                    float bRe = re[i + k + half];
                    float bIm = im[i + k + half];
                    float tRe = bRe * wRe - bIm * wIm;
                    float tIm = bRe * wIm + bIm * wRe;
                    re[i + k] = aRe + tRe;
                    im[i + k] = aIm + tIm;
                    re[i + k + half] = aRe - tRe;
                    im[i + k + half] = aIm - tIm;
                }
            }
            twPos += half;
        }
    }

    private static float[] ComputePoveyWindow(int n)
    {
        var w = new float[n];
        double a = 2.0 * Math.PI / (n - 1);
        for (int i = 0; i < n; i++)
            w[i] = (float)Math.Pow(0.5 - 0.5 * Math.Cos(a * i), 0.85);
        return w;
    }

    private static float MelScale(float freq) => 1127f * MathF.Log(1f + freq / 700f);

    private static (int[] Starts, float[][] Weights) ComputeMelFilters(int numBins, int fftSize, int sampleRate, float lowFreq, float highFreq)
    {
        int numFftBins = fftSize / 2;
        float fftBinWidth = sampleRate / (float)fftSize;
        float melLow = MelScale(lowFreq);
        float melHigh = MelScale(highFreq);
        float melDelta = (melHigh - melLow) / (numBins + 1);

        var starts = new int[numBins];
        var weights = new float[numBins][];
        var dense = new float[numFftBins];
        for (int b = 0; b < numBins; b++)
        {
            float left = melLow + b * melDelta;
            float center = melLow + (b + 1) * melDelta;
            float right = melLow + (b + 2) * melDelta;
            int first = -1;
            int last = -1;
            for (int j = 0; j < numFftBins; j++)
            {
                float mel = MelScale(fftBinWidth * j);
                if (mel <= left || mel >= right)
                {
                    dense[j] = 0f;
                    continue;
                }
                dense[j] = mel <= center ? (mel - left) / (center - left) : (right - mel) / (right - center);
                if (first < 0)
                    first = j;
                last = j;
            }

            if (first < 0)
            {
                starts[b] = 0;
                weights[b] = [];
            }
            else
            {
                starts[b] = first;
                weights[b] = dense.AsSpan(first, last - first + 1).ToArray();
            }
        }
        return (starts, weights);
    }

    private static (float[] Re, float[] Im) ComputeFftTwiddles(int n)
    {
        int totalSize = 0;
        for (int len = 2; len <= n; len <<= 1)
            totalSize += len >> 1;
        var re = new float[totalSize];
        var im = new float[totalSize];
        int pos = 0;
        for (int len = 2; len <= n; len <<= 1)
        {
            int half = len >> 1;
            double baseAngle = -2.0 * Math.PI / len;
            for (int k = 0; k < half; k++)
            {
                re[pos + k] = (float)Math.Cos(baseAngle * k);
                im[pos + k] = (float)Math.Sin(baseAngle * k);
            }
            pos += half;
        }
        return (re, im);
    }

    private static int[] ComputeBitReverse(int n)
    {
        var table = new int[n];
        int j = 0;
        for (int i = 1; i < n; i++)
        {
            int bit = n >> 1;
            for (; (j & bit) != 0; bit >>= 1)
                j ^= bit;
            j ^= bit;
            table[i] = j;
        }
        return table;
    }
}
