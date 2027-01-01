using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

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
    private const int HalfFftSize = FftSize / 2;
    private const int QuarterFftSize = FftSize / 4;
    private const int PackedFramePairs = FrameLength / 2;
    private const float LowFreqHz = 20f;
    private const float HighFreqHz = SampleRate / 2f;
    private const float PreemphCoef = 0.97f;
    private const float SampleScale = 32768f;
    private const float LogFloor = 1.1920929e-7f;
    private const int FloatExponentMask = 0x7F800000;

    private readonly float[] _window;
    private readonly int[] _melStart;
    private readonly int[] _melWeightOffsets;
    private readonly int[] _melWeightLengths;
    private readonly float[] _melWeightsFlat;
    private readonly float[] _twiddleRe256;
    private readonly float[] _twiddleIm256;
    private readonly int[] _bitReverse256;
    private readonly float[] _rfftUnpackRe;
    private readonly float[] _rfftUnpackIm;

    public StatelessKaldiFbank()
    {
        _window = ComputePoveyWindow(FrameLength);
        (_melStart, _melWeightOffsets, _melWeightLengths, _melWeightsFlat) = ComputeMelFilters(NumBins, FftSize, SampleRate, LowFreqHz, HighFreqHz);
        (_twiddleRe256, _twiddleIm256) = ComputeFftTwiddles(HalfFftSize);
        _bitReverse256 = ComputeBitReverse(HalfFftSize);
        (_rfftUnpackRe, _rfftUnpackIm) = ComputeRfftUnpackTwiddles(FftSize);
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
        if (globalStd.Length < NumBins)
            throw new ArgumentOutOfRangeException(nameof(globalStd));

        Span<float> invStd = stackalloc float[NumBins];
        for (int b = 0; b < NumBins; b++)
            invStd[b] = 1f / MathF.Max(globalStd[b], stdFloor);

        ComputeNormalizedFramesWithInvStd(pcmSamples, frameCount, anchorMean, invStd, clampVal, dstNormalizedFbank, dstStepRms);
    }

    /// <summary>
    /// Computes normalized stateless FBank frames using precomputed <paramref name="invGlobalStd"/>
    /// (<c>1 / max(globalStd, stdFloor)</c>) to avoid repeated per-call float divisions. Zero heap allocations.
    /// </summary>
    public void ComputeNormalizedFramesWithInvStd(
        ReadOnlySpan<float> pcmSamples,
        int frameCount,
        ReadOnlySpan<float> anchorMean,
        ReadOnlySpan<float> invGlobalStd,
        float clampVal,
        Span<float> dstNormalizedFbank,
        Span<float> dstStepRms)
    {
        if (frameCount <= 0)
            return;

        int requiredSamples = checked((frameCount - 1) * FrameShift + FrameLength);
        if (pcmSamples.Length < requiredSamples)
            throw new ArgumentOutOfRangeException(nameof(pcmSamples));
        if (anchorMean.Length < NumBins)
            throw new ArgumentOutOfRangeException(nameof(anchorMean));
        if (invGlobalStd.Length < NumBins)
            throw new ArgumentOutOfRangeException(nameof(invGlobalStd));
        if (dstNormalizedFbank.Length < checked(frameCount * NumBins))
            throw new ArgumentOutOfRangeException(nameof(dstNormalizedFbank));

        int stepCount = frameCount / 2;
        bool writeRms = !dstStepRms.IsEmpty;
        if (writeRms && dstStepRms.Length < stepCount)
            throw new ArgumentOutOfRangeException(nameof(dstStepRms));

        Span<float> rawFrame = stackalloc float[NumBins];
        double prevRmsSq = 0;
        for (int f = 0; f < frameCount; f++)
        {
            ComputeRawFrame(pcmSamples.Slice(f * FrameShift, FrameLength), rawFrame, out float frameRms);
            NormalizeFrame(rawFrame, anchorMean, invGlobalStd, clampVal, dstNormalizedFbank.Slice(f * NumBins, NumBins));

            if ((f & 1) == 0)
            {
                prevRmsSq = (double)frameRms * frameRms;
            }
            else if (writeRms)
            {
                dstStepRms[f >> 1] = (float)Math.Sqrt(0.5 * (prevRmsSq + (double)frameRms * frameRms));
            }
        }
    }

    /// <summary>Accumulates gain-removed FBank residuals <c>r_t = x_t - mean_F(x_t)</c> on active frames.</summary>
    public bool TryAccumulateDeviceResidual(ReadOnlySpan<float> pcmSamples, float minFrameRms, Span<double> dstResidualSum, out int activeFrames)
    {
        activeFrames = 0;
        if (dstResidualSum.Length < NumBins || float.IsNaN(minFrameRms) || float.IsPositiveInfinity(minFrameRms))
            return false;
        int totalFrames = CountFrames(pcmSamples.Length);
        if (totalFrames <= 0)
            return false;

        Span<float> rawFrame = stackalloc float[NumBins];
        Span<float> sanitized = stackalloc float[FrameLength];
        for (int f = 0; f < totalFrames; f++)
        {
            ReadOnlySpan<float> frame = pcmSamples.Slice(f * FrameShift, FrameLength);
            bool allFinite = ComputeFrameStats(frame, sanitized, out float rms, out float dcMean);
            // Gate on RMS before running FFT/Mel/Log so silent frames skip all spectral work.
            if (!float.IsFinite(rms) || !(rms >= minFrameRms))
                continue;

            ComputeRawFrameFromStats(allFinite ? frame : sanitized, dcMean, rawFrame);

            double mean = 0;
            bool finite = true;
            for (int b = 0; b < NumBins; b++)
            {
                float v = rawFrame[b];
                if (!float.IsFinite(v))
                {
                    finite = false;
                    break;
                }
                mean += v;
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
        if (frameSamples.Length < FrameLength)
            throw new ArgumentOutOfRangeException(nameof(frameSamples));
        if (dstMel.Length < NumBins)
            throw new ArgumentOutOfRangeException(nameof(dstMel));

        Span<float> sanitized = stackalloc float[FrameLength];
        bool allFinite = ComputeFrameStats(frameSamples, sanitized, out rms, out float dcMean);
        ComputeRawFrameFromStats(allFinite ? frameSamples : sanitized, dcMean, dstMel);
    }

    private static bool ComputeFrameStats(ReadOnlySpan<float> frameSamples, Span<float> sanitized, out float rms, out float dcMean)
    {
        ref float srcRef = ref MemoryMarshal.GetReference(frameSamples);
        double sumSq = 0;
        double sumRaw = 0;

        if (Avx512F.IsSupported)
        {
            Vector512<int> expMask = Vector512.Create(FloatExponentMask);
            Vector512<int> nonFinite = Vector512<int>.Zero;
            Vector512<double> vSumSq0 = Vector512<double>.Zero;
            Vector512<double> vSumSq1 = Vector512<double>.Zero;
            Vector512<double> vSumRaw0 = Vector512<double>.Zero;
            Vector512<double> vSumRaw1 = Vector512<double>.Zero;

            // FrameLength (400) is an exact multiple of 16.
            for (int j = 0; j < FrameLength; j += 16)
            {
                Vector512<float> v = Vector512.LoadUnsafe(ref srcRef, (nuint)j);
                nonFinite |= Vector512.Equals(v.AsInt32() & expMask, expMask);
                Vector512<double> d0 = Avx512F.ConvertToVector512Double(v.GetLower());
                Vector512<double> d1 = Avx512F.ConvertToVector512Double(v.GetUpper());
                vSumRaw0 += d0;
                vSumRaw1 += d1;
                vSumSq0 = Avx512F.FusedMultiplyAdd(d0, d0, vSumSq0);
                vSumSq1 = Avx512F.FusedMultiplyAdd(d1, d1, vSumSq1);
            }

            if (nonFinite == Vector512<int>.Zero)
            {
                sumSq = Vector512.Sum(vSumSq0 + vSumSq1);
                sumRaw = Vector512.Sum(vSumRaw0 + vSumRaw1);
                rms = (float)Math.Sqrt(sumSq / FrameLength);
                dcMean = (float)(sumRaw * SampleScale / FrameLength);
                return true;
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported)
        {
            Vector256<int> expMask = Vector256.Create(FloatExponentMask);
            Vector256<int> nonFinite = Vector256<int>.Zero;
            Vector256<double> vSumSq0 = Vector256<double>.Zero;
            Vector256<double> vSumSq1 = Vector256<double>.Zero;
            Vector256<double> vSumRaw0 = Vector256<double>.Zero;
            Vector256<double> vSumRaw1 = Vector256<double>.Zero;

            // FrameLength (400) is an exact multiple of 8.
            for (int j = 0; j < FrameLength; j += 8)
            {
                Vector256<float> v = Vector256.LoadUnsafe(ref srcRef, (nuint)j);
                nonFinite |= Vector256.Equals(v.AsInt32() & expMask, expMask);
                Vector256<double> d0 = Avx.ConvertToVector256Double(v.GetLower());
                Vector256<double> d1 = Avx.ConvertToVector256Double(v.GetUpper());
                vSumRaw0 += d0;
                vSumRaw1 += d1;
                vSumSq0 = Fma.MultiplyAdd(d0, d0, vSumSq0);
                vSumSq1 = Fma.MultiplyAdd(d1, d1, vSumSq1);
            }

            if (nonFinite == Vector256<int>.Zero)
            {
                sumSq = Vector256.Sum(vSumSq0 + vSumSq1);
                sumRaw = Vector256.Sum(vSumRaw0 + vSumRaw1);
                rms = (float)Math.Sqrt(sumSq / FrameLength);
                dcMean = (float)(sumRaw * SampleScale / FrameLength);
                return true;
            }
        }
        else
        {
            bool allFinite = true;
            for (int j = 0; j < FrameLength; j++)
            {
                float sample = Unsafe.Add(ref srcRef, j);
                if (!float.IsFinite(sample))
                {
                    allFinite = false;
                    break;
                }
                sumSq += (double)sample * sample;
                sumRaw += sample;
            }

            if (allFinite)
            {
                rms = (float)Math.Sqrt(sumSq / FrameLength);
                dcMean = (float)(sumRaw * SampleScale / FrameLength);
                return true;
            }
        }

        // Rare fallback when the frame contains NaN/Infinity: sanitize to 0 without poisoning.
        sumSq = 0;
        double dcSum = 0;
        ref float dstRef = ref MemoryMarshal.GetReference(sanitized);
        for (int j = 0; j < FrameLength; j++)
        {
            float sample = Unsafe.Add(ref srcRef, j);
            float raw = float.IsFinite(sample) ? sample : 0f;
            Unsafe.Add(ref dstRef, j) = raw;
            sumSq += (double)raw * raw;
            dcSum += raw * SampleScale;
        }
        rms = (float)Math.Sqrt(sumSq / FrameLength);
        dcMean = (float)(dcSum / FrameLength);
        return false;
    }

    private void ComputeRawFrameFromStats(ReadOnlySpan<float> finiteSamples, float dcMean, Span<float> dstMel)
    {
        Span<float> windowed = stackalloc float[FrameLength];
        ApplyDcPreemphWindow(finiteSamples, dcMean, windowed);

        Span<float> power = stackalloc float[HalfFftSize];
        ComputeRfft512Power(windowed, power);

        ref float powRef = ref MemoryMarshal.GetReference(power);
        ref float weightsRef = ref MemoryMarshal.GetArrayDataReference(_melWeightsFlat);
        ref int startsRef = ref MemoryMarshal.GetArrayDataReference(_melStart);
        ref int offsetsRef = ref MemoryMarshal.GetArrayDataReference(_melWeightOffsets);
        ref int lengthsRef = ref MemoryMarshal.GetArrayDataReference(_melWeightLengths);
        ref float dstRef = ref MemoryMarshal.GetReference(dstMel);

        for (int b = 0; b < NumBins; b++)
        {
            int len = Unsafe.Add(ref lengthsRef, b);
            if (len == 0)
            {
                Unsafe.Add(ref dstRef, b) = MathF.Log(LogFloor);
                continue;
            }
            int start = Unsafe.Add(ref startsRef, b);
            int offset = Unsafe.Add(ref offsetsRef, b);
            float sum = 0f;
            ref float wRef = ref Unsafe.Add(ref weightsRef, offset);
            ref float pRef = ref Unsafe.Add(ref powRef, start);
            int j = 0;
            if (Avx2.IsSupported && Fma.IsSupported && len >= 8)
            {
                Vector256<float> acc = Vector256<float>.Zero;
                for (; j + 8 <= len; j += 8)
                    acc = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref wRef, (nuint)j), Vector256.LoadUnsafe(ref pRef, (nuint)j), acc);
                sum = Vector256.Sum(acc);
            }
            for (; j < len; j++)
                sum += Unsafe.Add(ref wRef, j) * Unsafe.Add(ref pRef, j);
            Unsafe.Add(ref dstRef, b) = MathF.Log(float.IsFinite(sum) && sum > LogFloor ? sum : LogFloor);
        }
    }

    private void ApplyDcPreemphWindow(ReadOnlySpan<float> finiteSamples, float dcMean, Span<float> dstWindowed)
    {
        ref float srcRef = ref MemoryMarshal.GetReference(finiteSamples);
        ref float winRef = ref MemoryMarshal.GetArrayDataReference(_window);
        ref float dstRef = ref MemoryMarshal.GetReference(dstWindowed);

        float y0 = srcRef * SampleScale - dcMean;
        dstRef = (y0 - PreemphCoef * y0) * winRef;

        int j = 1;
        if (Avx512F.IsSupported)
        {
            Vector512<float> vScale = Vector512.Create(SampleScale);
            Vector512<float> vDc = Vector512.Create(dcMean);
            Vector512<float> vPre = Vector512.Create(PreemphCoef);
            for (; j + 16 <= FrameLength; j += 16)
            {
                Vector512<float> yCurr = Avx512F.FusedMultiplySubtract(Vector512.LoadUnsafe(ref srcRef, (nuint)j), vScale, vDc);
                Vector512<float> yPrev = Avx512F.FusedMultiplySubtract(Vector512.LoadUnsafe(ref srcRef, (nuint)(j - 1)), vScale, vDc);
                Vector512<float> pre = Avx512F.FusedMultiplyAddNegated(vPre, yPrev, yCurr);
                Vector512.StoreUnsafe(pre * Vector512.LoadUnsafe(ref winRef, (nuint)j), ref dstRef, (nuint)j);
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported)
        {
            Vector256<float> vScale = Vector256.Create(SampleScale);
            Vector256<float> vDc = Vector256.Create(dcMean);
            Vector256<float> vPre = Vector256.Create(PreemphCoef);
            for (; j + 8 <= FrameLength; j += 8)
            {
                Vector256<float> yCurr = Fma.MultiplySubtract(Vector256.LoadUnsafe(ref srcRef, (nuint)j), vScale, vDc);
                Vector256<float> yPrev = Fma.MultiplySubtract(Vector256.LoadUnsafe(ref srcRef, (nuint)(j - 1)), vScale, vDc);
                Vector256<float> pre = Fma.MultiplyAddNegated(vPre, yPrev, yCurr);
                Vector256.StoreUnsafe(pre * Vector256.LoadUnsafe(ref winRef, (nuint)j), ref dstRef, (nuint)j);
            }
        }
        else if (Vector.IsHardwareAccelerated)
        {
            Vector<float> vScale = new(SampleScale);
            Vector<float> vDc = new(dcMean);
            Vector<float> vPre = new(PreemphCoef);
            int step = Vector<float>.Count;
            for (; j + step <= FrameLength; j += step)
            {
                Vector<float> yCurr = Vector.LoadUnsafe(ref srcRef, (nuint)j) * vScale - vDc;
                Vector<float> yPrev = Vector.LoadUnsafe(ref srcRef, (nuint)(j - 1)) * vScale - vDc;
                Vector<float> pre = yCurr - vPre * yPrev;
                Vector.StoreUnsafe(pre * Vector.LoadUnsafe(ref winRef, (nuint)j), ref dstRef, (nuint)j);
            }
        }

        for (; j < FrameLength; j++)
        {
            float yCurr = Unsafe.Add(ref srcRef, j) * SampleScale - dcMean;
            float yPrev = Unsafe.Add(ref srcRef, j - 1) * SampleScale - dcMean;
            Unsafe.Add(ref dstRef, j) = (yCurr - PreemphCoef * yPrev) * Unsafe.Add(ref winRef, j);
        }
    }

    /// <summary>
    /// Computes the first 256 power spectrum bins of a 512-point zero-padded real signal
    /// (<paramref name="windowed400"/>) via a 256-point complex SIMD FFT and exact RFFT unpack.
    /// </summary>
    private void ComputeRfft512Power(ReadOnlySpan<float> windowed400, Span<float> power)
    {
        Span<float> re = stackalloc float[HalfFftSize];
        Span<float> im = stackalloc float[HalfFftSize];
        re.Clear();
        im.Clear();

        // Pack real even/odd samples directly into bit-reversed positions for the 256-point complex FFT.
        // Indices [200..255] are zero-padded and stay zero after Clear().
        ref float inRef = ref MemoryMarshal.GetReference(windowed400);
        ref int revRef = ref MemoryMarshal.GetArrayDataReference(_bitReverse256);
        ref float reRef = ref MemoryMarshal.GetReference(re);
        ref float imRef = ref MemoryMarshal.GetReference(im);
        for (int k = 0; k < PackedFramePairs; k++)
        {
            int r = Unsafe.Add(ref revRef, k);
            Unsafe.Add(ref reRef, r) = Unsafe.Add(ref inRef, k * 2);
            Unsafe.Add(ref imRef, r) = Unsafe.Add(ref inRef, k * 2 + 1);
        }

        // Combined multiply-free radix-4 pass for len=2 and len=4 (twiddles are 1 and -i).
        for (int i = 0; i < HalfFftSize; i += 4)
        {
            float r0 = Unsafe.Add(ref reRef, i);
            float i0 = Unsafe.Add(ref imRef, i);
            float r1 = Unsafe.Add(ref reRef, i + 1);
            float i1 = Unsafe.Add(ref imRef, i + 1);
            float r2 = Unsafe.Add(ref reRef, i + 2);
            float i2 = Unsafe.Add(ref imRef, i + 2);
            float r3 = Unsafe.Add(ref reRef, i + 3);
            float i3 = Unsafe.Add(ref imRef, i + 3);

            float t0r = r0 + r1;
            float t0i = i0 + i1;
            float t1r = r0 - r1;
            float t1i = i0 - i1;
            float t2r = r2 + r3;
            float t2i = i2 + i3;
            float t3r = r2 - r3;
            float t3i = i2 - i3;

            Unsafe.Add(ref reRef, i) = t0r + t2r;
            Unsafe.Add(ref imRef, i) = t0i + t2i;
            Unsafe.Add(ref reRef, i + 2) = t0r - t2r;
            Unsafe.Add(ref imRef, i + 2) = t0i - t2i;
            Unsafe.Add(ref reRef, i + 1) = t1r + t3i;
            Unsafe.Add(ref imRef, i + 1) = t1i - t3r;
            Unsafe.Add(ref reRef, i + 3) = t1r - t3i;
            Unsafe.Add(ref imRef, i + 3) = t1i + t3r;
        }

        ref float twReRef = ref MemoryMarshal.GetArrayDataReference(_twiddleRe256);
        ref float twImRef = ref MemoryMarshal.GetArrayDataReference(_twiddleIm256);

        // Stage len=8 (half=4).
        const int len8TwPos = 1 + 2;
        if (Fma.IsSupported)
        {
            Vector128<float> wR = Vector128.LoadUnsafe(ref twReRef, len8TwPos);
            Vector128<float> wI = Vector128.LoadUnsafe(ref twImRef, len8TwPos);
            for (int i = 0; i < HalfFftSize; i += 8)
            {
                Vector128<float> aR = Vector128.LoadUnsafe(ref reRef, (nuint)i);
                Vector128<float> aI = Vector128.LoadUnsafe(ref imRef, (nuint)i);
                Vector128<float> bR = Vector128.LoadUnsafe(ref reRef, (nuint)(i + 4));
                Vector128<float> bI = Vector128.LoadUnsafe(ref imRef, (nuint)(i + 4));
                Vector128<float> tR = Fma.MultiplySubtract(bR, wR, bI * wI);
                Vector128<float> tI = Fma.MultiplyAdd(bR, wI, bI * wR);
                Vector128.StoreUnsafe(aR + tR, ref reRef, (nuint)i);
                Vector128.StoreUnsafe(aI + tI, ref imRef, (nuint)i);
                Vector128.StoreUnsafe(aR - tR, ref reRef, (nuint)(i + 4));
                Vector128.StoreUnsafe(aI - tI, ref imRef, (nuint)(i + 4));
            }
        }
        else
        {
            for (int i = 0; i < HalfFftSize; i += 8)
            {
                for (int k = 0; k < 4; k++)
                {
                    float wR = Unsafe.Add(ref twReRef, len8TwPos + k);
                    float wI = Unsafe.Add(ref twImRef, len8TwPos + k);
                    int aIdx = i + k;
                    int bIdx = aIdx + 4;
                    float aR = Unsafe.Add(ref reRef, aIdx);
                    float aI = Unsafe.Add(ref imRef, aIdx);
                    float bR = Unsafe.Add(ref reRef, bIdx);
                    float bI = Unsafe.Add(ref imRef, bIdx);
                    float tR = bR * wR - bI * wI;
                    float tI = bR * wI + bI * wR;
                    Unsafe.Add(ref reRef, aIdx) = aR + tR;
                    Unsafe.Add(ref imRef, aIdx) = aI + tI;
                    Unsafe.Add(ref reRef, bIdx) = aR - tR;
                    Unsafe.Add(ref imRef, bIdx) = aI - tI;
                }
            }
        }

        // Stages len=16..256 (half = 8, 16, 32, 64, 128).
        int twPos = 1 + 2 + 4;
        for (int len = 16; len <= HalfFftSize; len <<= 1)
        {
            int half = len >> 1;
            if (Avx512F.IsSupported && half >= 16)
            {
                for (int i = 0; i < HalfFftSize; i += len)
                {
                    for (int k = 0; k < half; k += 16)
                    {
                        Vector512<float> wR = Vector512.LoadUnsafe(ref twReRef, (nuint)(twPos + k));
                        Vector512<float> wI = Vector512.LoadUnsafe(ref twImRef, (nuint)(twPos + k));
                        nuint aIdx = (nuint)(i + k);
                        nuint bIdx = (nuint)(i + k + half);
                        Vector512<float> aR = Vector512.LoadUnsafe(ref reRef, aIdx);
                        Vector512<float> aI = Vector512.LoadUnsafe(ref imRef, aIdx);
                        Vector512<float> bR = Vector512.LoadUnsafe(ref reRef, bIdx);
                        Vector512<float> bI = Vector512.LoadUnsafe(ref imRef, bIdx);
                        Vector512<float> tR = Avx512F.FusedMultiplySubtract(bR, wR, bI * wI);
                        Vector512<float> tI = Avx512F.FusedMultiplyAdd(bR, wI, bI * wR);
                        Vector512.StoreUnsafe(aR + tR, ref reRef, aIdx);
                        Vector512.StoreUnsafe(aI + tI, ref imRef, aIdx);
                        Vector512.StoreUnsafe(aR - tR, ref reRef, bIdx);
                        Vector512.StoreUnsafe(aI - tI, ref imRef, bIdx);
                    }
                }
            }
            else if (Avx2.IsSupported && Fma.IsSupported)
            {
                for (int i = 0; i < HalfFftSize; i += len)
                {
                    for (int k = 0; k < half; k += 8)
                    {
                        Vector256<float> wR = Vector256.LoadUnsafe(ref twReRef, (nuint)(twPos + k));
                        Vector256<float> wI = Vector256.LoadUnsafe(ref twImRef, (nuint)(twPos + k));
                        nuint aIdx = (nuint)(i + k);
                        nuint bIdx = (nuint)(i + k + half);
                        Vector256<float> aR = Vector256.LoadUnsafe(ref reRef, aIdx);
                        Vector256<float> aI = Vector256.LoadUnsafe(ref imRef, aIdx);
                        Vector256<float> bR = Vector256.LoadUnsafe(ref reRef, bIdx);
                        Vector256<float> bI = Vector256.LoadUnsafe(ref imRef, bIdx);
                        Vector256<float> tR = Fma.MultiplySubtract(bR, wR, bI * wI);
                        Vector256<float> tI = Fma.MultiplyAdd(bR, wI, bI * wR);
                        Vector256.StoreUnsafe(aR + tR, ref reRef, aIdx);
                        Vector256.StoreUnsafe(aI + tI, ref imRef, aIdx);
                        Vector256.StoreUnsafe(aR - tR, ref reRef, bIdx);
                        Vector256.StoreUnsafe(aI - tI, ref imRef, bIdx);
                    }
                }
            }
            else if (Vector.IsHardwareAccelerated && half >= Vector<float>.Count)
            {
                int step = Vector<float>.Count;
                for (int i = 0; i < HalfFftSize; i += len)
                {
                    for (int k = 0; k < half; k += step)
                    {
                        Vector<float> wR = Vector.LoadUnsafe(ref twReRef, (nuint)(twPos + k));
                        Vector<float> wI = Vector.LoadUnsafe(ref twImRef, (nuint)(twPos + k));
                        nuint aIdx = (nuint)(i + k);
                        nuint bIdx = (nuint)(i + k + half);
                        Vector<float> aR = Vector.LoadUnsafe(ref reRef, aIdx);
                        Vector<float> aI = Vector.LoadUnsafe(ref imRef, aIdx);
                        Vector<float> bR = Vector.LoadUnsafe(ref reRef, bIdx);
                        Vector<float> bI = Vector.LoadUnsafe(ref imRef, bIdx);
                        Vector<float> tR = bR * wR - bI * wI;
                        Vector<float> tI = bR * wI + bI * wR;
                        Vector.StoreUnsafe(aR + tR, ref reRef, aIdx);
                        Vector.StoreUnsafe(aI + tI, ref imRef, aIdx);
                        Vector.StoreUnsafe(aR - tR, ref reRef, bIdx);
                        Vector.StoreUnsafe(aI - tI, ref imRef, bIdx);
                    }
                }
            }
            else
            {
                for (int i = 0; i < HalfFftSize; i += len)
                {
                    for (int k = 0; k < half; k++)
                    {
                        float wR = Unsafe.Add(ref twReRef, twPos + k);
                        float wI = Unsafe.Add(ref twImRef, twPos + k);
                        int aIdx = i + k;
                        int bIdx = aIdx + half;
                        float aR = Unsafe.Add(ref reRef, aIdx);
                        float aI = Unsafe.Add(ref imRef, aIdx);
                        float bR = Unsafe.Add(ref reRef, bIdx);
                        float bI = Unsafe.Add(ref imRef, bIdx);
                        float tR = bR * wR - bI * wI;
                        float tI = bR * wI + bI * wR;
                        Unsafe.Add(ref reRef, aIdx) = aR + tR;
                        Unsafe.Add(ref imRef, aIdx) = aI + tI;
                        Unsafe.Add(ref reRef, bIdx) = aR - tR;
                        Unsafe.Add(ref imRef, bIdx) = aI - tI;
                    }
                }
            }
            twPos += half;
        }

        // Exact RFFT unpack into power spectrum bins [0..255].
        ref float powRef = ref MemoryMarshal.GetReference(power);
        float dc = reRef + imRef;
        powRef = dc * dc;
        float midR = Unsafe.Add(ref reRef, QuarterFftSize);
        float midI = Unsafe.Add(ref imRef, QuarterFftSize);
        Unsafe.Add(ref powRef, QuarterFftSize) = midR * midR + midI * midI;

        ref float uReRef = ref MemoryMarshal.GetArrayDataReference(_rfftUnpackRe);
        ref float uImRef = ref MemoryMarshal.GetArrayDataReference(_rfftUnpackIm);
        int u = 1;
        if (Avx2.IsSupported && Fma.IsSupported)
        {
            Vector256<float> vHalf = Vector256.Create(0.5f);
            Vector256<int> revIdx = Vector256.Create(7, 6, 5, 4, 3, 2, 1, 0);
            for (; u + 8 <= QuarterFftSize; u += 8)
            {
                int mBase = HalfFftSize - u - 7;
                Vector256<float> aR = Vector256.LoadUnsafe(ref reRef, (nuint)u);
                Vector256<float> aI = Vector256.LoadUnsafe(ref imRef, (nuint)u);
                Vector256<float> bR = Avx2.PermuteVar8x32(Vector256.LoadUnsafe(ref reRef, (nuint)mBase), revIdx);
                Vector256<float> bI = Avx2.PermuteVar8x32(Vector256.LoadUnsafe(ref imRef, (nuint)mBase), revIdx);

                Vector256<float> eR = vHalf * (aR + bR);
                Vector256<float> eI = vHalf * (aI - bI);
                Vector256<float> oR = vHalf * (aI + bI);
                Vector256<float> oI = vHalf * (bR - aR);

                Vector256<float> wR = Vector256.LoadUnsafe(ref uReRef, (nuint)u);
                Vector256<float> wI = Vector256.LoadUnsafe(ref uImRef, (nuint)u);
                Vector256<float> tR = Fma.MultiplySubtract(oR, wR, oI * wI);
                Vector256<float> tI = Fma.MultiplyAdd(oR, wI, oI * wR);

                Vector256<float> x1R = eR + tR;
                Vector256<float> x1I = eI + tI;
                Vector256<float> x2R = eR - tR;
                Vector256<float> x2I = eI - tI;

                Vector256.StoreUnsafe(Fma.MultiplyAdd(x1R, x1R, x1I * x1I), ref powRef, (nuint)u);
                Vector256<float> p2 = Avx2.PermuteVar8x32(Fma.MultiplyAdd(x2R, x2R, x2I * x2I), revIdx);
                Vector256.StoreUnsafe(p2, ref powRef, (nuint)mBase);
            }
        }

        for (; u < QuarterFftSize; u++)
        {
            int m = HalfFftSize - u;
            float aR = Unsafe.Add(ref reRef, u);
            float aI = Unsafe.Add(ref imRef, u);
            float bR = Unsafe.Add(ref reRef, m);
            float bI = Unsafe.Add(ref imRef, m);
            float eR = 0.5f * (aR + bR);
            float eI = 0.5f * (aI - bI);
            float oR = 0.5f * (aI + bI);
            float oI = 0.5f * (bR - aR);
            float wR = Unsafe.Add(ref uReRef, u);
            float wI = Unsafe.Add(ref uImRef, u);
            float tR = oR * wR - oI * wI;
            float tI = oR * wI + oI * wR;
            float x1R = eR + tR;
            float x1I = eI + tI;
            float x2R = eR - tR;
            float x2I = eI - tI;
            Unsafe.Add(ref powRef, u) = x1R * x1R + x1I * x1I;
            Unsafe.Add(ref powRef, m) = x2R * x2R + x2I * x2I;
        }
    }

    private static void NormalizeFrame(
        ReadOnlySpan<float> rawFrame,
        ReadOnlySpan<float> anchorMean,
        ReadOnlySpan<float> invStd,
        float clampVal,
        Span<float> dst)
    {
        ref float rawRef = ref MemoryMarshal.GetReference(rawFrame);
        ref float anchorRef = ref MemoryMarshal.GetReference(anchorMean);
        ref float invRef = ref MemoryMarshal.GetReference(invStd);
        ref float dstRef = ref MemoryMarshal.GetReference(dst);

        if (Avx512F.IsSupported)
        {
            // NumBins (80) is an exact multiple of 16.
            Vector512<float> sum = Vector512<float>.Zero;
            for (int b = 0; b < NumBins; b += 16)
                sum += Vector512.LoadUnsafe(ref rawRef, (nuint)b);
            Vector512<float> vMean = Vector512.Create(Vector512.Sum(sum) / NumBins);
            Vector512<float> vLo = Vector512.Create(-clampVal);
            Vector512<float> vHi = Vector512.Create(clampVal);
            Vector512<int> expMask = Vector512.Create(FloatExponentMask);

            for (int b = 0; b < NumBins; b += 16)
            {
                Vector512<float> centered = Vector512.LoadUnsafe(ref rawRef, (nuint)b) - vMean - Vector512.LoadUnsafe(ref anchorRef, (nuint)b);
                Vector512<float> val = centered * Vector512.LoadUnsafe(ref invRef, (nuint)b);
                Vector512<float> isNonFinite = Vector512.Equals(val.AsInt32() & expMask, expMask).AsSingle();
                Vector512<float> clamped = Vector512.Min(Vector512.Max(val, vLo), vHi);
                Vector512.StoreUnsafe(Vector512.ConditionalSelect(isNonFinite, Vector512<float>.Zero, clamped), ref dstRef, (nuint)b);
            }
            return;
        }

        if (Avx2.IsSupported)
        {
            // NumBins (80) is an exact multiple of 8.
            Vector256<float> sum = Vector256<float>.Zero;
            for (int b = 0; b < NumBins; b += 8)
                sum += Vector256.LoadUnsafe(ref rawRef, (nuint)b);
            Vector256<float> vMean = Vector256.Create(Vector256.Sum(sum) / NumBins);
            Vector256<float> vLo = Vector256.Create(-clampVal);
            Vector256<float> vHi = Vector256.Create(clampVal);
            Vector256<int> expMask = Vector256.Create(FloatExponentMask);

            for (int b = 0; b < NumBins; b += 8)
            {
                Vector256<float> centered = Vector256.LoadUnsafe(ref rawRef, (nuint)b) - vMean - Vector256.LoadUnsafe(ref anchorRef, (nuint)b);
                Vector256<float> val = centered * Vector256.LoadUnsafe(ref invRef, (nuint)b);
                Vector256<float> isNonFinite = Vector256.Equals(val.AsInt32() & expMask, expMask).AsSingle();
                Vector256<float> clamped = Vector256.Min(Vector256.Max(val, vLo), vHi);
                Vector256.StoreUnsafe(Vector256.ConditionalSelect(isNonFinite, Vector256<float>.Zero, clamped), ref dstRef, (nuint)b);
            }
            return;
        }

        float frameMean = 0f;
        for (int b = 0; b < NumBins; b++)
            frameMean += Unsafe.Add(ref rawRef, b);
        frameMean /= NumBins;

        for (int b = 0; b < NumBins; b++)
        {
            float val = (Unsafe.Add(ref rawRef, b) - frameMean - Unsafe.Add(ref anchorRef, b)) * Unsafe.Add(ref invRef, b);
            Unsafe.Add(ref dstRef, b) = float.IsFinite(val) ? Math.Clamp(val, -clampVal, clampVal) : 0f;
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

    private static (int[] Starts, int[] Offsets, int[] Lengths, float[] FlatWeights) ComputeMelFilters(
        int numBins,
        int fftSize,
        int sampleRate,
        float lowFreq,
        float highFreq)
    {
        int numFftBins = fftSize / 2;
        float fftBinWidth = sampleRate / (float)fftSize;
        float melLow = MelScale(lowFreq);
        float melHigh = MelScale(highFreq);
        float melDelta = (melHigh - melLow) / (numBins + 1);

        var starts = new int[numBins];
        var offsets = new int[numBins];
        var lengths = new int[numBins];
        var flatList = new List<float>(numFftBins * 2);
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

            offsets[b] = flatList.Count;
            if (first < 0)
            {
                starts[b] = 0;
                lengths[b] = 0;
            }
            else
            {
                starts[b] = first;
                int len = last - first + 1;
                lengths[b] = len;
                for (int j = 0; j < len; j++)
                    flatList.Add(dense[first + j]);
            }
        }
        return (starts, offsets, lengths, flatList.ToArray());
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

    private static (float[] Re, float[] Im) ComputeRfftUnpackTwiddles(int fullFftSize)
    {
        int count = fullFftSize / 4;
        var re = new float[count];
        var im = new float[count];
        double baseAngle = -2.0 * Math.PI / fullFftSize;
        for (int k = 0; k < count; k++)
        {
            re[k] = (float)Math.Cos(baseAngle * k);
            im[k] = (float)Math.Sin(baseAngle * k);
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
