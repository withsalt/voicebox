using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;

/// <summary>
/// Zero-latency, zero-allocation Two-Path (Shadow + Main) Pure Linear Partitioned-Block Frequency-Domain
/// Adaptive Filter (PBFDAF) at 16 kHz mono. Performs strictly linear echo subtraction with zero NLP/NS
/// voiceprint distortion, gated by causal previous-hop near-end DTD probability and coarse delay hints.
/// </summary>
internal sealed class TwoPathLinearEchoCanceller
{
    public const int BlockSize = 256;
    public const int FftSize = BlockSize * 2;
    public const int FrequencyBins = BlockSize + 1;
    public const int PartitionCount = 8;
    public const int MaxDelaySamples = 6400;
    public const int DelayHeadroomSamples = 128;
    public const int DelayShiftThresholdSamples = 192;
    public const double DefaultShadowStepSize = 0.65;

    private const int RenderRingSize = 8192;
    private const int RenderRingMask = RenderRingSize - 1;
    private const int PartitionMask = PartitionCount - 1;

    private readonly double _muShadow;
    private readonly Radix2Fft _fft = new(FftSize);

    // Monotonic raw render circular history covering [0, MaxDelaySamples] + overlap.
    private readonly float[] _renderRing = new float[RenderRingSize];
    private long _totalRenderWritten;
    private long _totalCommittedSamples;

    // Partial-block accumulator bridging arbitrary/320-sample DTD hops to 256-sample PBFDAF blocks.
    private readonly float[] _pendingMic = new float[BlockSize];
    private readonly float[] _pendingRender = new float[BlockSize];
    private readonly float[] _blockOut = new float[BlockSize];
    private int _pendingFill;

    // Main filter state (frozen during double-talk and immune to delay jitter).
    private readonly double[] _wMainRe = new double[PartitionCount * FrequencyBins];
    private readonly double[] _wMainIm = new double[PartitionCount * FrequencyBins];
    private readonly double[] _xbMainRe = new double[PartitionCount * FrequencyBins];
    private readonly double[] _xbMainIm = new double[PartitionCount * FrequencyBins];
    private readonly float[] _xpMain = new float[BlockSize];
    private int _mainHead;
    private int _delayMain;
    private bool _mainActive;

    // Shadow filter state (adapts continuously on confirmed far-end-only frames).
    private readonly double[] _wShRe = new double[PartitionCount * FrequencyBins];
    private readonly double[] _wShIm = new double[PartitionCount * FrequencyBins];
    private readonly double[] _xbShRe = new double[PartitionCount * FrequencyBins];
    private readonly double[] _xbShIm = new double[PartitionCount * FrequencyBins];
    private readonly float[] _xpSh = new float[BlockSize];
    private readonly double[] _pSh = new double[FrequencyBins];
    private int _shHead;
    private int _delaySh;

    // Power / energy trackers and promotion streak.
    private double _eMainEma = 1e-4;
    private double _eShEma = 1e-4;
    private double _dEma = 1e-4;
    private int _cleanFarStreak;

    // Pre-allocated FFT and DSP scratch buffers.
    private readonly double[] _fftReal = new double[FftSize];
    private readonly double[] _fftImag = new double[FftSize];
    private readonly double[] _halfScratchRe = new double[BlockSize];
    private readonly double[] _halfScratchIm = new double[BlockSize];
    private readonly double[] _timeOut = new double[FftSize];
    private readonly double[] _accRe = new double[FrequencyBins];
    private readonly double[] _accIm = new double[FrequencyBins];
    private readonly double[] _errRe = new double[FrequencyBins];
    private readonly double[] _errIm = new double[FrequencyBins];
    private readonly double[] _gfRe = new double[FrequencyBins];
    private readonly double[] _gfIm = new double[FrequencyBins];
    private readonly double[] _previewXRe = new double[FrequencyBins];
    private readonly double[] _previewXIm = new double[FrequencyBins];
    private readonly float[] _xcMain = new float[BlockSize];
    private readonly float[] _xcSh = new float[BlockSize];
    private readonly float[] _eMain = new float[BlockSize];
    private readonly float[] _eSh = new float[BlockSize];

    public TwoPathLinearEchoCanceller(double shadowStepSize = DefaultShadowStepSize)
    {
        if (!double.IsFinite(shadowStepSize) || shadowStepSize <= 0.0 || shadowStepSize > 2.0)
            throw new ArgumentOutOfRangeException(nameof(shadowStepSize), shadowStepSize, "Shadow step size must be finite and in (0, 2].");

        _muShadow = shadowStepSize;
        Reset();
    }

    public bool IsMainFilterActive => _mainActive;
    public int MainDelaySamples => _delayMain;
    public int ShadowDelaySamples => _delaySh;
    public double MainErrorEma => _eMainEma;
    public double CaptureEnergyEma => _dEma;

    /// <summary>
    /// Processes synchronized 16 kHz mono raw capture and raw render spans with zero added latency,
    /// writing the pure-linear echo-cancelled residual to <paramref name="output"/>.
    /// </summary>
    public void Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, Span<float> output, float previousNearEndProbability, int? delayEstimateSamples = null)
    {
        if (microphone.Length != render.Length)
            throw new ArgumentException("Microphone and render lengths must match.", nameof(render));
        if (output.Length < microphone.Length)
            throw new ArgumentException("Output span is shorter than input span.", nameof(output));
        if (microphone.IsEmpty)
            return;

        float pn = float.IsFinite(previousNearEndProbability) ? Math.Clamp(previousNearEndProbability, 0f, 1f) : 0f;
        int total = microphone.Length;
        int consumed = 0;
        while (consumed < total)
        {
            int prevFill = _pendingFill;
            int take = Math.Min(total - consumed, BlockSize - prevFill);
            for (int i = 0; i < take; i++)
            {
                float m = microphone[consumed + i];
                float r = render[consumed + i];
                float mSafe = float.IsFinite(m) ? m : 0f;
                float rSafe = float.IsFinite(r) ? r : 0f;
                _pendingMic[prevFill + i] = mSafe;
                _pendingRender[prevFill + i] = rSafe;
                _renderRing[(int)(_totalRenderWritten & RenderRingMask)] = rSafe;
                _totalRenderWritten++;
            }

            _pendingFill = prevFill + take;
            if (_pendingFill == BlockSize)
            {
                ProcessFullBlock(_pendingMic, _blockOut, pn, delayEstimateSamples);
                _blockOut.AsSpan(prevFill, take).CopyTo(output.Slice(consumed, take));
                _pendingFill = 0;
                _totalCommittedSamples += BlockSize;
            }
            else
            {
                ComputePartialMainPreview(_pendingMic, _pendingFill, prevFill, take, pn, output.Slice(consumed, take));
            }

            consumed += take;
        }
    }

    public void Reset()
    {
        Array.Clear(_renderRing);
        _totalRenderWritten = 0;
        _totalCommittedSamples = 0;
        Array.Clear(_pendingMic);
        Array.Clear(_pendingRender);
        Array.Clear(_blockOut);
        _pendingFill = 0;

        Array.Clear(_wMainRe);
        Array.Clear(_wMainIm);
        Array.Clear(_xbMainRe);
        Array.Clear(_xbMainIm);
        Array.Clear(_xpMain);
        _mainHead = 0;
        _delayMain = 0;
        _mainActive = false;

        Array.Clear(_wShRe);
        Array.Clear(_wShIm);
        Array.Clear(_xbShRe);
        Array.Clear(_xbShIm);
        Array.Clear(_xpSh);
        Array.Fill(_pSh, 1e-2);
        _shHead = 0;
        _delaySh = 0;

        _eMainEma = 1e-4;
        _eShEma = 1e-4;
        _dEma = 1e-4;
        _cleanFarStreak = 0;
    }

    private void ProcessFullBlock(ReadOnlySpan<float> dc, Span<float> output, float pn, int? delayEstimateSamples)
    {
        double dp = MeanSquare(dc);

        // 1. Update coarse delay estimate on shadow path ONLY (never wipes W_main).
        if (delayEstimateSamples is int dSamp)
        {
            int candD = Math.Clamp(dSamp - DelayHeadroomSamples, 0, MaxDelaySamples);
            if (Math.Abs(candD - _delaySh) >= DelayShiftThresholdSamples && pn < 0.25f)
            {
                _delaySh = candD;
                Array.Clear(_wShRe);
                Array.Clear(_wShIm);
                Array.Clear(_xbShRe);
                Array.Clear(_xbShIm);
                Array.Clear(_xpSh);
                Array.Fill(_pSh, 1e-2);
                _shHead = 0;
                _cleanFarStreak = 0;
            }
        }

        // 2. Run Main filter (pure linear subtraction, locked during double-talk).
        ReadRenderDelayed(_totalCommittedSamples - _delayMain, _xcMain);
        _mainHead = (_mainHead + PartitionCount - 1) & PartitionMask;
        ComputeOverlapRealFft(_xpMain, _xcMain, _xbMainRe, _xbMainIm, _mainHead * FrequencyBins);
        _xcMain.CopyTo(_xpMain);

        double epM;
        float[] eOutSource;
        if (_mainActive)
        {
            ConvolvePartitions(_wMainRe, _wMainIm, _xbMainRe, _xbMainIm, _mainHead, _accRe, _accIm);
            _fft.InverseHermitianReal(_accRe, _accIm, _halfScratchRe, _halfScratchIm, _timeOut);
            epM = ComputeErrorAndMeanSquare(dc, _timeOut.AsSpan(BlockSize, BlockSize), _eMain);
            eOutSource = epM > 1.35 * (dp + 1e-6) && pn < 0.25f ? _pendingMic : _eMain;
        }
        else
        {
            dc.CopyTo(_eMain);
            epM = dp;
            eOutSource = _pendingMic;
        }

        // 3. Run Shadow filter (reuses Main's render spectrum history when delays match).
        bool sharedHistory = _delaySh == _delayMain;
        double[] xbShRe;
        double[] xbShIm;
        int shHead;
        float[] xcSh;
        if (sharedHistory)
        {
            xbShRe = _xbMainRe;
            xbShIm = _xbMainIm;
            shHead = _mainHead;
            xcSh = _xcMain;
        }
        else
        {
            ReadRenderDelayed(_totalCommittedSamples - _delaySh, _xcSh);
            _shHead = (_shHead + PartitionCount - 1) & PartitionMask;
            ComputeOverlapRealFft(_xpSh, _xcSh, _xbShRe, _xbShIm, _shHead * FrequencyBins);
            _xcSh.CopyTo(_xpSh);
            xbShRe = _xbShRe;
            xbShIm = _xbShIm;
            shHead = _shHead;
            xcSh = _xcSh;
        }

        ConvolvePartitions(_wShRe, _wShIm, xbShRe, xbShIm, shHead, _accRe, _accIm);
        _fft.InverseHermitianReal(_accRe, _accIm, _halfScratchRe, _halfScratchIm, _timeOut);
        double epS = ComputeErrorAndMeanSquare(dc, _timeOut.AsSpan(BlockSize, BlockSize), _eSh);
        if (epS > 3.0 * (dp + 1e-6))
        {
            ScaleWeights(_wShRe, _wShIm, 0.4);
            dc.CopyTo(_eSh);
            epS = dp;
        }

        // 4. Update frequency-bin power and energy EMA trackers.
        double meanP = UpdateShadowPower(xbShRe, xbShIm);
        _dEma = 0.85 * _dEma + 0.15 * dp;
        _eMainEma = 0.85 * _eMainEma + 0.15 * epM;
        _eShEma = 0.85 * _eShEma + 0.15 * epS;

        // 5. Shadow NLMS update strictly gated by causal previous-hop p_near.
        bool farActive = MeanSquare(xcSh) > 1e-5;
        if (farActive && pn < 0.25f)
        {
            double oneMinusPn = 1.0 - pn;
            double gate = oneMinusPn * oneMinusPn * oneMinusPn * oneMinusPn;
            UpdateShadowWeights(xbShRe, xbShIm, shHead, _eSh, _muShadow * gate, meanP);
            _cleanFarStreak++;
        }
        else if (pn >= 0.35f)
        {
            _cleanFarStreak = 0;
        }

        // 6. Two-Path promotion: promote Shadow -> Main ONLY when Shadow provably beats Main & mic on far-only frames.
        if (farActive && pn < 0.15f && _cleanFarStreak >= 3)
        {
            if (_eShEma < 0.90 * _eMainEma && _eShEma < 0.88 * _dEma)
            {
                Array.Copy(_wShRe, _wMainRe, _wMainRe.Length);
                Array.Copy(_wShIm, _wMainIm, _wMainIm.Length);
                if (!sharedHistory)
                {
                    _delayMain = _delaySh;
                    Array.Copy(_xbShRe, _xbMainRe, _xbMainRe.Length);
                    Array.Copy(_xbShIm, _xbMainIm, _xbMainIm.Length);
                    Array.Copy(_xpSh, _xpMain, BlockSize);
                    _mainHead = _shHead;
                }

                _mainActive = true;
                _eMainEma = _eShEma;
                eOutSource = _eSh;
            }
            else if (_mainActive && _eMainEma > 1.15 * _dEma)
            {
                _mainActive = false;
            }
        }

        ClampAndCopy(eOutSource, output);
    }

    private void ComputePartialMainPreview(ReadOnlySpan<float> pendingMic, int filled, int emitOffset, int emitLength, float pn, Span<float> output)
    {
        if (!_mainActive)
        {
            ClampAndCopy(pendingMic.Slice(emitOffset, emitLength), output);
            return;
        }

        // Overlap-save causality: zero-padding xc[filled..256) produces mathematically exact y_m[256..256+filled)
        // for causal W_main without mutating any filter state.
        ReadRenderDelayedPartial(_totalCommittedSamples - _delayMain, filled, _xcMain);
        for (int i = 0; i < BlockSize; i++)
            _fftReal[i] = _xpMain[i];
        for (int i = 0; i < filled; i++)
            _fftReal[BlockSize + i] = _xcMain[i];
        Array.Clear(_fftReal, BlockSize + filled, BlockSize - filled);
        Array.Clear(_fftImag, 0, FftSize);
        _fft.Forward(_fftReal, _fftImag);
        Array.Copy(_fftReal, 0, _previewXRe, 0, FrequencyBins);
        Array.Copy(_fftImag, 0, _previewXIm, 0, FrequencyBins);

        // Partition 0 uses _previewX; partitions p=1..7 use existing _xbMain slot (_mainHead + p - 1) & 7.
        Array.Clear(_accRe, 0, FrequencyBins);
        Array.Clear(_accIm, 0, FrequencyBins);
        AccumulateComplexProduct(_wMainRe, _wMainIm, 0, _previewXRe, _previewXIm, 0, _accRe, _accIm);
        for (int p = 1; p < PartitionCount; p++)
        {
            int slotOffset = ((_mainHead + p - 1) & PartitionMask) * FrequencyBins;
            AccumulateComplexProduct(_wMainRe, _wMainIm, p * FrequencyBins, _xbMainRe, _xbMainIm, slotOffset, _accRe, _accIm);
        }

        _fft.InverseHermitianReal(_accRe, _accIm, _halfScratchRe, _halfScratchIm, _timeOut);

        double dp = 0.0;
        double ep = 0.0;
        for (int i = 0; i < filled; i++)
        {
            float m = pendingMic[i];
            float e = m - (float)_timeOut[BlockSize + i];
            _eMain[i] = e;
            dp += (double)m * m;
            ep += (double)e * e;
        }

        dp /= filled;
        ep /= filled;
        ReadOnlySpan<float> src = ep > 1.35 * (dp + 1e-6) && pn < 0.25f ? pendingMic.Slice(emitOffset, emitLength) : _eMain.AsSpan(emitOffset, emitLength);
        ClampAndCopy(src, output);
    }

    private void ReadRenderDelayed(long startSample, float[] destination)
    {
        long oldest = Math.Max(0L, _totalRenderWritten - RenderRingSize);
        for (int i = 0; i < BlockSize; i++)
        {
            long pos = startSample + i;
            destination[i] = pos < oldest || pos >= _totalRenderWritten ? 0f : _renderRing[(int)(pos & RenderRingMask)];
        }
    }

    private void ReadRenderDelayedPartial(long startSample, int count, float[] destination)
    {
        long oldest = Math.Max(0L, _totalRenderWritten - RenderRingSize);
        for (int i = 0; i < count; i++)
        {
            long pos = startSample + i;
            destination[i] = pos < oldest || pos >= _totalRenderWritten ? 0f : _renderRing[(int)(pos & RenderRingMask)];
        }
    }

    private void ComputeOverlapRealFft(ReadOnlySpan<float> prev, ReadOnlySpan<float> curr, double[] dstRe, double[] dstIm, int dstOffset)
    {
        for (int i = 0; i < BlockSize; i++)
        {
            _fftReal[i] = prev[i];
            _fftReal[BlockSize + i] = curr[i];
        }
        Array.Clear(_fftImag, 0, FftSize);
        _fft.Forward(_fftReal, _fftImag);
        Array.Copy(_fftReal, 0, dstRe, dstOffset, FrequencyBins);
        Array.Copy(_fftImag, 0, dstIm, dstOffset, FrequencyBins);
    }

    private static void ConvolvePartitions(double[] wRe, double[] wIm, double[] xbRe, double[] xbIm, int head, double[] outRe, double[] outIm)
    {
        Array.Clear(outRe, 0, FrequencyBins);
        Array.Clear(outIm, 0, FrequencyBins);
        for (int p = 0; p < PartitionCount; p++)
        {
            int xOffset = ((head + p) & PartitionMask) * FrequencyBins;
            AccumulateComplexProduct(wRe, wIm, p * FrequencyBins, xbRe, xbIm, xOffset, outRe, outIm);
        }
    }

    private static void AccumulateComplexProduct(double[] aRe, double[] aIm, int aOffset, double[] bRe, double[] bIm, int bOffset, double[] outRe, double[] outIm)
    {
        ref double arRef = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(aRe), aOffset);
        ref double aiRef = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(aIm), aOffset);
        ref double brRef = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(bRe), bOffset);
        ref double biRef = ref Unsafe.Add(ref MemoryMarshal.GetArrayDataReference(bIm), bOffset);
        ref double orRef = ref MemoryMarshal.GetArrayDataReference(outRe);
        ref double oiRef = ref MemoryMarshal.GetArrayDataReference(outIm);

        int k = 0;
        if (Vector.IsHardwareAccelerated)
        {
            int step = Vector<double>.Count;
            int limit = FrequencyBins - step;
            for (; k <= limit; k += step)
            {
                Vector<double> ar = Vector.LoadUnsafe(ref arRef, (nuint)k);
                Vector<double> ai = Vector.LoadUnsafe(ref aiRef, (nuint)k);
                Vector<double> br = Vector.LoadUnsafe(ref brRef, (nuint)k);
                Vector<double> bi = Vector.LoadUnsafe(ref biRef, (nuint)k);
                Vector<double> or = Vector.LoadUnsafe(ref orRef, (nuint)k);
                Vector<double> oi = Vector.LoadUnsafe(ref oiRef, (nuint)k);
                Vector.StoreUnsafe(or + (ar * br - ai * bi), ref orRef, (nuint)k);
                Vector.StoreUnsafe(oi + (ar * bi + ai * br), ref oiRef, (nuint)k);
            }
        }

        for (; k < FrequencyBins; k++)
        {
            double ar = Unsafe.Add(ref arRef, k);
            double ai = Unsafe.Add(ref aiRef, k);
            double br = Unsafe.Add(ref brRef, k);
            double bi = Unsafe.Add(ref biRef, k);
            Unsafe.Add(ref orRef, k) += ar * br - ai * bi;
            Unsafe.Add(ref oiRef, k) += ar * bi + ai * br;
        }
    }

    private double UpdateShadowPower(double[] xbRe, double[] xbIm)
    {
        double sumP = 0.0;
        for (int k = 0; k < FrequencyBins; k++)
        {
            double xpow = 0.0;
            for (int p = 0; p < PartitionCount; p++)
            {
                int idx = p * FrequencyBins + k;
                double re = xbRe[idx];
                double im = xbIm[idx];
                xpow += re * re + im * im;
            }

            double pVal = 0.82 * _pSh[k] + 0.18 * xpow;
            _pSh[k] = pVal;
            sumP += pVal;
        }

        return sumP / FrequencyBins;
    }

    private void UpdateShadowWeights(double[] xbRe, double[] xbIm, int shHead, ReadOnlySpan<float> eSh, double stepScale, double meanP)
    {
        // E_s = rfft([zeros(256), e_s])
        Array.Clear(_fftReal, 0, BlockSize);
        for (int i = 0; i < BlockSize; i++)
            _fftReal[BlockSize + i] = eSh[i];
        Array.Clear(_fftImag, 0, FftSize);
        _fft.Forward(_fftReal, _fftImag);

        double reg = 0.02 * meanP + 1e-3;
        for (int k = 0; k < FrequencyBins; k++)
        {
            double inv = stepScale / (_pSh[k] + reg);
            _errRe[k] = _fftReal[k] * inv;
            _errIm[k] = _fftImag[k] * inv;
        }

        // Enforce causal gradient constraint gt[256..512) = 0; pack pairs of partitions (p, p+1) into one 512-pt FFT.
        for (int p = 0; p < PartitionCount; p += 2)
        {
            int slot0 = ((shHead + p) & PartitionMask) * FrequencyBins;
            ComputeConjugateProduct(_errRe, _errIm, xbRe, xbIm, slot0, _gfRe, _gfIm);
            _fft.InverseHermitianReal(_gfRe, _gfIm, _halfScratchRe, _halfScratchIm, _fftReal.AsSpan(0, BlockSize));

            int slot1 = ((shHead + p + 1) & PartitionMask) * FrequencyBins;
            ComputeConjugateProduct(_errRe, _errIm, xbRe, xbIm, slot1, _gfRe, _gfIm);
            _fft.InverseHermitianReal(_gfRe, _gfIm, _halfScratchRe, _halfScratchIm, _fftImag.AsSpan(0, BlockSize));

            Array.Clear(_fftReal, BlockSize, BlockSize);
            Array.Clear(_fftImag, BlockSize, BlockSize);
            _fft.Forward(_fftReal, _fftImag);

            int w0 = p * FrequencyBins;
            int w1 = (p + 1) * FrequencyBins;

            // Unpack Z = FFT(a + i*b) for real causal gradients a, b.
            _wShRe[w0] += _fftReal[0];
            _wShRe[w1] += _fftImag[0];
            _wShRe[w0 + BlockSize] += _fftReal[BlockSize];
            _wShRe[w1 + BlockSize] += _fftImag[BlockSize];

            for (int k = 1; k < BlockSize; k++)
            {
                int m = FftSize - k;
                double zrK = _fftReal[k];
                double ziK = _fftImag[k];
                double zrM = _fftReal[m];
                double ziM = _fftImag[m];

                _wShRe[w0 + k] += 0.5 * (zrK + zrM);
                _wShIm[w0 + k] += 0.5 * (ziK - ziM);
                _wShRe[w1 + k] += 0.5 * (ziK + ziM);
                _wShIm[w1 + k] += 0.5 * (zrM - zrK);
            }
        }
    }

    private static void ComputeConjugateProduct(double[] eRe, double[] eIm, double[] xRe, double[] xIm, int xOffset, double[] outRe, double[] outIm)
    {
        for (int k = 0; k < FrequencyBins; k++)
        {
            double er = eRe[k];
            double ei = eIm[k];
            double xr = xRe[xOffset + k];
            double xi = xIm[xOffset + k];
            // (er + i*ei) * (xr - i*xi)
            outRe[k] = er * xr + ei * xi;
            outIm[k] = ei * xr - er * xi;
        }
    }

    private static double ComputeErrorAndMeanSquare(ReadOnlySpan<float> dc, ReadOnlySpan<double> y, float[] dstError)
    {
        double sumSq = 0.0;
        for (int i = 0; i < BlockSize; i++)
        {
            float e = dc[i] - (float)y[i];
            dstError[i] = e;
            sumSq += (double)e * e;
        }

        return sumSq / BlockSize;
    }

    private static double MeanSquare(ReadOnlySpan<float> samples)
    {
        double sumSq = 0.0;
        for (int i = 0; i < samples.Length; i++)
        {
            double v = samples[i];
            sumSq += v * v;
        }

        return samples.IsEmpty ? 0.0 : sumSq / samples.Length;
    }

    private static void ScaleWeights(double[] re, double[] im, double factor)
    {
        for (int i = 0; i < re.Length; i++)
        {
            re[i] *= factor;
            im[i] *= factor;
        }
    }

    private static void ClampAndCopy(ReadOnlySpan<float> source, Span<float> destination)
    {
        for (int i = 0; i < source.Length; i++)
        {
            float v = source[i];
            destination[i] = float.IsFinite(v) ? Math.Clamp(v, -1f, 1f) : 0f;
        }
    }
}
