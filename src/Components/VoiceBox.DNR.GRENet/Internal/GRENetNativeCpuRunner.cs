using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using VoiceBox.DNR.GRENet.Models;

namespace VoiceBox.DNR.GRENet.Internal;

/// <summary>
/// Direct pure-C# SIMD CPU runner for GRE-Net.
/// Loads FP32 weights directly from <c>stream.onnx</c>, pre-packs weights into cache-aligned
/// SIMD panels, fuses elementwise/normalization/gating/attention/GRU stages with coarse-grained
/// row-parallelism and zero per-hop heap allocations, and preserves exact FP32 equivalence with
/// the PyTorch checkpoint.
/// </summary>
internal sealed unsafe class GRENetNativeCpuRunner : IGRENetOnnxRunner
{
    private const int ExpectedFrequencyBins = 201;
    private const int MidFrequencyBins = 101;
    private const int UpFrequencyBins = 202;
    private const float PriorDenom = 11.0f;
    private const float MinMeanEps = 1.0f / 36.0f;
    private const float InputRmsEps = 1e-5f;
    private const float AngleRmsEps = 5e-11f;
    private const float AmpRmsEps = 1e-9f;
    private const float TailBeta = 3.0f;

    private readonly GRENetWeights _weights;
    private readonly GRENetWorkerPool _pool;
    private void* _stateArena;
    private nuint _stateBytes;
    private void* _scratchArena;
    private bool _disposed;

    // Persistent streaming state pointers (all inside _stateArena).
    private readonly float*[] _encCaches = new float*[4];   // [D * 201 * 80] for D = 1, 2, 4, 8
    private readonly float*[] _decCaches = new float*[4];   // [D * 101 * 80] for D = 1, 2, 4, 8
    private readonly float*[] _kRings = new float*[4];      // [404 * 24 * TimeAttnKStride(112)] (transposed!)
    private readonly float*[] _vRings = new float*[4];      // [404 * 100 * 24]
    private readonly float* _tGruHidden;                    // [8 * 101 * 96]
    private readonly float*[] _tAngInHist = new float*[4];  // [101 * 128] (cols 0..95 = 3 past taps, 96..127 = cur)
    private readonly float*[] _tAngMidHist = new float*[4]; // [101 * 96]
    private readonly float* _normPowerRing;                 // [99 * 705]

    // Frame-local scratch pointers (all inside _scratchArena, 64-byte aligned).
    private readonly float* _allNormSums;    // [705]
    private readonly float* _newNormPower;   // [705]
    private readonly float* _curAngPadded;   // [204 * 32] (row 0 = zero guard, rows 1..F = data, row F+1 = zero guard)
    private readonly float* _curAmpPadded;   // [204 * 48] (row 0 = zero guard, rows 1..F = data, row F+1 = zero guard)
    private readonly float* _denseAccAng;    // [201 * 256]
    private readonly float* _denseAccAmp;    // [201 * 384]
    private readonly float* _present;        // [202 * 80]
    private readonly float* _normMag;        // [202 * 16]
    private readonly float* _normAmpAct;     // [202 * 48]
    private readonly float* _a2gOut;         // [202 * 16]
    private readonly float* _g2aOut;         // [202 * 48]
    private readonly float* _tsX;            // [101 * 80]
    private readonly float* _tsH;            // [101 * 80]
    private readonly float* _tsNorm;         // [101 * 80]
    private readonly float* _tsQkv;          // [101 * 288]
    private readonly float* _tsAttended;     // [101 * 96]
    private readonly float* _tsAttOut;       // [101 * 80]
    private readonly float* _tsFfnAng;       // [101 * 32]
    private readonly float* _tsFfnAmp;       // [101 * 48]
    private readonly float* _tGruInp;        // [101 * 288]
    private readonly float* _tGruHh;         // [101 * 288]
    private readonly float* _tGruAct;        // [101 * 96]
    private readonly float* _cffnProj;       // [104 * 256]
    private readonly float* _cffnGated;      // [104 * 128]
    private readonly float* _tCffnOut;       // [101 * 128]
    private readonly float* _fCffnPad;       // [107 * 32] (3 zero guard rows before and after)
    private readonly float* _fGruIh;         // [101 * 576]
    private readonly float* _fGruOut;        // [101 * 192]
    private readonly float* _upAngOut;       // [202 * 32]
    private readonly float* _upAmpOut;       // [202 * 48]
    private readonly float* _biGruFwdShared; // [2 * 128] double-buffered hidden exchange for split BiGRU
    private readonly float* _biGruBwdShared; // [2 * 128]
    private readonly int* _biGruSyncFlags;   // [6 * 16] cache-line-isolated step progress flags

    // Ring buffer cursors (overflow-proof for continuous 24/7 streaming).
    private int _ring100;
    private int _ring99;
    private int _ring8;
    private int _validHist99;
    private int _validAttn100;

    // Pre-allocated worker dispatch delegates and parameter slots (zero per-hop heap allocations).
    private readonly Action<int, int> _dualGemmWorker;
    private readonly Action<int, int> _normGateWorker;
    private readonly Action<int, int> _timeBlockWorker;
    private readonly Action<int, int> _freqAttnWorker;
    private readonly Action<int, int> _freqPostAttnWorker;
    private readonly Action<int, int> _freqBiGruWorker;
    private readonly Action<int, int> _freqBiGru2Worker;
    private readonly Action<int, int> _freqBiGru3Worker;
    private readonly Action<int, int> _freqCffn1Worker;
    private readonly Action<int, int> _freqBiGruAndCffn1Worker;
    private readonly Action<int, int> _freqBiGru2AndCffn1Worker;
    private readonly Action<int, int> _freqBiGru3AndCffn1Worker;
    private readonly Action<int, int> _freqFinishWorker;

    // Dispatch parameters for dual-GEMM (used by DenseBlock, Tail, Upsample).
    private float* _gA1, _gB1, _gBias1, _gC1;
    private int _gAStride1, _gCStride1, _gK1, _gN1;
    private float* _gA2, _gB2, _gBias2, _gC2;
    private int _gAStride2, _gCStride2, _gK2, _gN2;
    private int _gRows;
    private bool _gAccumulate;

    // Dispatch parameters for parallel Norm + Gate.
    private GRENetWeights.NormParams? _ngNorm;
    private GRENetWeights.GateParams? _ngGate;
    private float* _ngPresent, _ngGain, _ngAmpScale, _ngAngDst, _ngAmpDst;
    private int _ngFBins, _ngAngDstStride, _ngAmpDstStride;
    private float _ngBeta;

    // Dispatch parameters for Transformer blocks.
    private int _pBlockIdx;
    private int _pAttnSlot;
    private int _pValidAttn;

    private GRENetNativeCpuRunner(GRENetWeights weights, int threads)
    {
        _weights = weights;
        int resolvedThreads = threads > 0 ? threads : Math.Max(1, Environment.ProcessorCount / 2);
        _pool = new GRENetWorkerPool(resolvedThreads);

        _dualGemmWorker = RunDualGemmSlice;
        _normGateWorker = RunNormGateSlice;
        _timeBlockWorker = RunTimeBlockSlice;
        _freqAttnWorker = RunFreqAttnSlice;
        _freqPostAttnWorker = RunFreqPostAttnSlice;
        _freqBiGruWorker = RunFreqBiGruSlice;
        _freqBiGru2Worker = RunFreqBiGru2Slice;
        _freqBiGru3Worker = RunFreqBiGru3Slice;
        _freqCffn1Worker = RunFreqCffn1Slice;
        _freqBiGruAndCffn1Worker = RunFreqBiGruAndCffn1Slice;
        _freqBiGru2AndCffn1Worker = RunFreqBiGru2AndCffn1Slice;
        _freqBiGru3AndCffn1Worker = RunFreqBiGru3AndCffn1Slice;
        _freqFinishWorker = RunFreqFinishSlice;

        try
        {
            // Allocate persistent state arena (~35 MB, 64-byte aligned).
            int kRingFloats = 404 * 24 * GRENetSimdKernels.TimeAttnKStride;
            int vRingFloats = 404 * 100 * 24;
            int stateFloats = 0;
            for (int i = 0; i < 4; i++)
            {
                stateFloats = Align16(stateFloats) + (1 << i) * ExpectedFrequencyBins * 80;
                stateFloats = Align16(stateFloats) + (1 << i) * MidFrequencyBins * 80;
            }

            for (int b = 0; b < 4; b++)
            {
                stateFloats = Align16(stateFloats) + kRingFloats;
                stateFloats = Align16(stateFloats) + vRingFloats;
                stateFloats = Align16(stateFloats) + MidFrequencyBins * 128;
                stateFloats = Align16(stateFloats) + MidFrequencyBins * 96;
            }

            stateFloats = Align16(stateFloats) + 8 * MidFrequencyBins * 96;
            stateFloats = Align16(stateFloats) + 99 * 705;
            stateFloats = Align16(stateFloats);

            _stateBytes = (nuint)stateFloats * sizeof(float);
            _stateArena = NativeMemory.AlignedAlloc(_stateBytes, 64);
            float* sp = (float*)_stateArena;
            int sc = 0;

            float* AllocState(int count)
            {
                sc = Align16(sc);
                float* ptr = sp + sc;
                sc += count;
                return ptr;
            }

            for (int i = 0; i < 4; i++)
            {
                _encCaches[i] = AllocState((1 << i) * ExpectedFrequencyBins * 80);
                _decCaches[i] = AllocState((1 << i) * MidFrequencyBins * 80);
            }

            for (int b = 0; b < 4; b++)
            {
                _kRings[b] = AllocState(kRingFloats);
                _vRings[b] = AllocState(vRingFloats);
                _tAngInHist[b] = AllocState(MidFrequencyBins * 128);
                _tAngMidHist[b] = AllocState(MidFrequencyBins * 96);
            }

            _tGruHidden = AllocState(8 * MidFrequencyBins * 96);
            _normPowerRing = AllocState(99 * 705);

            // Allocate frame-local scratch arena (~2 MB, 64-byte aligned).
            const int scratchFloats = 600 * 1024;
            _scratchArena = NativeMemory.AlignedAlloc((nuint)scratchFloats * sizeof(float), 64);
            NativeMemory.Clear(_scratchArena, (nuint)scratchFloats * sizeof(float));
            float* tp = (float*)_scratchArena;
            int tc = 0;

            float* AllocScratch(int count)
            {
                tc = Align16(tc);
                if (tc + count > scratchFloats)
                {
                    throw new InvalidOperationException("GRE-Net scratch arena overflow.");
                }

                float* ptr = tp + tc;
                tc += count;
                return ptr;
            }

            _allNormSums = AllocScratch(705);
            _newNormPower = AllocScratch(705);
            _curAngPadded = AllocScratch(204 * 32);
            _curAmpPadded = AllocScratch(204 * 48);
            _denseAccAng = AllocScratch(ExpectedFrequencyBins * 256);
            _denseAccAmp = AllocScratch(ExpectedFrequencyBins * 384);
            _present = AllocScratch(UpFrequencyBins * 80);
            _normMag = AllocScratch(UpFrequencyBins * 16);
            _normAmpAct = AllocScratch(UpFrequencyBins * 48);
            _a2gOut = AllocScratch(UpFrequencyBins * 16);
            _g2aOut = AllocScratch(UpFrequencyBins * 48);
            _tsX = AllocScratch(MidFrequencyBins * 80);
            _tsH = AllocScratch(MidFrequencyBins * 80);
            _tsNorm = AllocScratch(MidFrequencyBins * 80);
            _tsQkv = AllocScratch(MidFrequencyBins * 288);
            _tsAttended = AllocScratch(MidFrequencyBins * 96);
            _tsAttOut = AllocScratch(MidFrequencyBins * 80);
            _tsFfnAng = AllocScratch(MidFrequencyBins * 32);
            _tsFfnAmp = AllocScratch(MidFrequencyBins * 48);
            _tGruInp = AllocScratch(MidFrequencyBins * 288);
            _tGruHh = AllocScratch(MidFrequencyBins * 288);
            _tGruAct = AllocScratch(MidFrequencyBins * 96);
            _cffnProj = AllocScratch(104 * 256);
            _cffnGated = AllocScratch(104 * 128);
            _tCffnOut = AllocScratch(MidFrequencyBins * 128);
            _fCffnPad = AllocScratch(107 * 32);
            _fGruIh = AllocScratch(MidFrequencyBins * 576);
            _fGruOut = AllocScratch(MidFrequencyBins * 192);
            _upAngOut = AllocScratch(UpFrequencyBins * 32);
            _upAmpOut = AllocScratch(UpFrequencyBins * 48);
            _biGruFwdShared = AllocScratch(256);
            _biGruBwdShared = AllocScratch(256);
            _biGruSyncFlags = (int*)AllocScratch(96);

            Reset();
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public static GRENetNativeCpuRunner? TryCreate(string modelPath, GRENetOptions options)
    {
        if (options.SessionOptionsFactory is not null)
        {
            return null;
        }

        int resolvedThreads = options.ThreadsNum > 0 ? options.ThreadsNum : Math.Max(1, Environment.ProcessorCount / 2);
        int biGruSplit = GRENetSimdKernels.UseAvx512 ? (resolvedThreads >= 6 ? 3 : resolvedThreads >= 4 ? 2 : 1) : 1;
        GRENetWeights? weights = GRENetWeights.TryLoad(modelPath, biGruSplit);
        if (weights is null)
        {
            return null;
        }

        try
        {
            return new GRENetNativeCpuRunner(weights, resolvedThreads);
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    public int FrequencyBins => ExpectedFrequencyBins;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Run(ReadOnlySpan<float> amplitude, ReadOnlySpan<float> phase, Span<float> outputAmplitude, Span<float> outputPhase)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (amplitude.Length != ExpectedFrequencyBins || phase.Length != ExpectedFrequencyBins ||
            outputAmplitude.Length != ExpectedFrequencyBins || outputPhase.Length != ExpectedFrequencyBins)
        {
            throw new ArgumentException($"GRE-Net spectra must contain {ExpectedFrequencyBins} bins.");
        }

        _pool.BeginFrame();
        try
        {
            RunCore(amplitude, phase, outputAmplitude, outputPhase);
        }
        finally
        {
            _pool.EndFrame();
        }
    }

    public void Reset()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        NativeMemory.Clear(_stateArena, _stateBytes);
        _ring100 = 0;
        _ring99 = 0;
        _ring8 = 0;
        _validHist99 = 0;
        _validAttn100 = 0;
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        _pool.Dispose();
        if (_scratchArena is not null)
        {
            NativeMemory.AlignedFree(_scratchArena);
            _scratchArena = null;
        }

        if (_stateArena is not null)
        {
            NativeMemory.AlignedFree(_stateArena);
            _stateArena = null;
        }

        _weights.Dispose();
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunCore(ReadOnlySpan<float> amplitude, ReadOnlySpan<float> phase, Span<float> outputAmplitude, Span<float> outputPhase)
    {
        GRENetWeights w = _weights;
        float invDenom = 1.0f / (_validHist99 + PriorDenom);

        // 1. Sum streaming RMS power ring [validHist99, 705] + prior_plus_off (zero floating-point drift).
        SumNormPowerRing(_normPowerRing, w.AllPriorPlusOff, _allNormSums, _validHist99);

        // 2. Input RMS norm (AGC) + Encoder Head.
        float inSqSum = 0f;
        for (int f = 0; f < ExpectedFrequencyBins; f++)
        {
            float a = amplitude[f];
            inSqSum += a * a;
        }

        float inPt = inSqSum * (1.0f / ExpectedFrequencyBins);
        _newNormPower[704] = inPt;
        float inMeanEps = (_allNormSums[704] + inPt) * invDenom + InputRmsEps;
        float inGain = 1.0f / MathF.Sqrt(MathF.Max(inMeanEps, MinMeanEps));

        float* headAngW0 = w.HeadAngW;
        float* headAngW1 = w.HeadAngW + 32;
        float* headAmpW = w.HeadAmpW;
        float* headAmpB = w.HeadAmpB;
        if (GRENetSimdKernels.UseAvx512)
        {
            Vector512<float> w0a = Vector512.Load(headAngW0), w0b = Vector512.Load(headAngW0 + 16);
            Vector512<float> w1a = Vector512.Load(headAngW1), w1b = Vector512.Load(headAngW1 + 16);
            Vector512<float> mw0 = Vector512.Load(headAmpW), mw1 = Vector512.Load(headAmpW + 16), mw2 = Vector512.Load(headAmpW + 32);
            Vector512<float> mb0 = Vector512.Load(headAmpB), mb1 = Vector512.Load(headAmpB + 16), mb2 = Vector512.Load(headAmpB + 32);
            for (int f = 0; f < ExpectedFrequencyBins; f++)
            {
                Vector512<float> ampN = Vector512.Create(amplitude[f] * inGain);
                (float sinP, float cosP) = MathF.SinCos(phase[f]);
                Vector512<float> cosV = Vector512.Create(cosP), sinV = Vector512.Create(sinP);
                float* dst = _present + f * 80;
                Avx512F.FusedMultiplyAdd(sinV, w1a, cosV * w0a).Store(dst);
                Avx512F.FusedMultiplyAdd(sinV, w1b, cosV * w0b).Store(dst + 16);
                Avx512F.FusedMultiplyAdd(ampN, mw0, mb0).Store(dst + 32);
                Avx512F.FusedMultiplyAdd(ampN, mw1, mb1).Store(dst + 48);
                Avx512F.FusedMultiplyAdd(ampN, mw2, mb2).Store(dst + 64);
            }
        }
        else if (GRENetSimdKernels.UseAvx2Fma)
        {
            for (int f = 0; f < ExpectedFrequencyBins; f++)
            {
                Vector256<float> ampN = Vector256.Create(amplitude[f] * inGain);
                (float sinP, float cosP) = MathF.SinCos(phase[f]);
                Vector256<float> cosV = Vector256.Create(cosP), sinV = Vector256.Create(sinP);
                float* dst = _present + f * 80;
                for (int c = 0; c < 32; c += 8)
                {
                    Fma.MultiplyAdd(sinV, Vector256.Load(headAngW1 + c), cosV * Vector256.Load(headAngW0 + c)).Store(dst + c);
                }

                for (int c = 0; c < 48; c += 8)
                {
                    Fma.MultiplyAdd(ampN, Vector256.Load(headAmpW + c), Vector256.Load(headAmpB + c)).Store(dst + 32 + c);
                }
            }
        }
        else
        {
            for (int f = 0; f < ExpectedFrequencyBins; f++)
            {
                float ampN = amplitude[f] * inGain;
                (float sinP, float cosP) = MathF.SinCos(phase[f]);
                float* dst = _present + f * 80;
                for (int c = 0; c < 32; c++)
                {
                    dst[c] = cosP * headAngW0[c] + sinP * headAngW1[c];
                }

                for (int c = 0; c < 48; c++)
                {
                    dst[32 + c] = ampN * headAmpW[c] + headAmpB[c];
                }
            }
        }

        float* curAng = _curAngPadded + 32;
        float* curAmp = _curAmpPadded + 48;
        RunHeadNorm(_present, w.HeadNorm, _allNormSums, invDenom, _newNormPower, curAng, curAmp);

        ClearGuardRow(_curAngPadded, 0, 32);
        ClearGuardRow(_curAngPadded, ExpectedFrequencyBins + 1, 32);
        ClearGuardRow(_curAmpPadded, 0, 48);
        ClearGuardRow(_curAmpPadded, ExpectedFrequencyBins + 1, 48);

        // 3. Encoder DenseBlock (F=201, level-fused GEMM + in-place circular delay rings).
        RunDenseBlock(w.EncDense, _encCaches, ExpectedFrequencyBins, normPowerBase: 64, invDenom);

        // 4. Encoder Tail (stride-2 unfold3: F 201 -> 101).
        ParallelDualGemm(
            _curAngPadded, 64, w.TailAngW, null, _present, 80, 96, 32,
            _curAmpPadded, 96, w.TailAmpW, w.TailAmpB, _present + 32, 80, 144, 48,
            MidFrequencyBins, accumulate: false);
        RunFcStreamNormAndGate(
            _present, w.TailNorm, w.TailGate, _allNormSums + 320, invDenom, _newNormPower + 320,
            MidFrequencyBins, TailBeta, _tsX, 80, _tsX + 32, 80);

        // 5. Four Time-Frequency Transformer blocks (F=101, coarse-grained parallel execution).
        _pAttnSlot = _ring100;
        _pValidAttn = Math.Min(_validAttn100 + 1, 100);
        for (int b = 0; b < 4; b++)
        {
            _pBlockIdx = b;

            // Mega-fused TimeTransformer + Freq Norm1 + Freq QKV (20 ops, 1 single barrier!).
            _pool.Execute(_pool.Threads, _timeBlockWorker);

            // Frequency Multi-Head Attention (4 heads in parallel).
            _pool.Execute(4, _freqAttnWorker);

            // Fused Freq AttOut + SkipNorm2 + FGruWih + FCffnPad copy (1 barrier!).
            _pool.Execute(_pool.Threads, _freqPostAttnWorker);

            // Frequency BiGRU (fused LeakyReLU) + Freq CFFN stage 1:
            // Uses cooperative 2-way (4-5T) or 3-way (6+T) L1-resident AVX-512 BiGRU splitting,
            // overlapping FCffnW1+Gate onto idle workers in a single barrier whenever spare threads exist.
            if (w.BiGruSplit == 3)
            {
                _biGruSyncFlags[0] = -1; _biGruSyncFlags[16] = -1; _biGruSyncFlags[32] = -1;
                _biGruSyncFlags[48] = -1; _biGruSyncFlags[64] = -1; _biGruSyncFlags[80] = -1;
                if (_pool.Threads >= 7)
                {
                    _pool.Execute(_pool.Threads, _freqBiGru3AndCffn1Worker);
                }
                else
                {
                    _pool.Execute(6, _freqBiGru3Worker);
                    _pool.Execute(_pool.Threads, _freqCffn1Worker);
                }
            }
            else if (w.BiGruSplit == 2)
            {
                _biGruSyncFlags[0] = -1; _biGruSyncFlags[16] = -1;
                _biGruSyncFlags[48] = -1; _biGruSyncFlags[64] = -1;
                if (_pool.Threads >= 5)
                {
                    _pool.Execute(_pool.Threads, _freqBiGru2AndCffn1Worker);
                }
                else
                {
                    _pool.Execute(4, _freqBiGru2Worker);
                    _pool.Execute(_pool.Threads, _freqCffn1Worker);
                }
            }
            else if (_pool.Threads >= 3)
            {
                _pool.Execute(_pool.Threads, _freqBiGruAndCffn1Worker);
            }
            else
            {
                _pool.Execute(2, _freqBiGruWorker);
                _pool.Execute(_pool.Threads, _freqCffn1Worker);
            }

            // Fused FAmpOut + FCffnW2 + ResidualNorm3 (1 barrier!).
            _pool.Execute(_pool.Threads, _freqFinishWorker);
        }

        // 6. Decoder DenseBlock (F=101): unpack _tsX [101, 80] into padded curAng/curAmp rows 1..101.
        for (int f = 0; f < MidFrequencyBins; f++)
        {
            Buffer.MemoryCopy(_tsX + f * 80, curAng + f * 32, 32 * sizeof(float), 32 * sizeof(float));
            Buffer.MemoryCopy(_tsX + f * 80 + 32, curAmp + f * 48, 48 * sizeof(float), 48 * sizeof(float));
        }

        ClearGuardRow(_curAngPadded, 0, 32);
        ClearGuardRow(_curAngPadded, MidFrequencyBins + 1, 32);
        ClearGuardRow(_curAmpPadded, 0, 48);
        ClearGuardRow(_curAmpPadded, MidFrequencyBins + 1, 48);

        RunDenseBlock(w.DecDense, _decCaches, MidFrequencyBins, normPowerBase: 384, invDenom);

        // 7. Decoder Upsample (F: 101 -> 202, zero-copy unfold3 GEMMs).
        ParallelDualGemm(
            _curAngPadded, 32, w.UpAngW, null, _upAngOut, 64, 96, 64,
            _curAmpPadded, 48, w.UpAmpW, w.UpAmpB, _upAmpOut, 96, 144, 96,
            MidFrequencyBins, accumulate: false);
        for (int f = 0; f < UpFrequencyBins; f++)
        {
            Buffer.MemoryCopy(_upAngOut + f * 32, _present + f * 80, 32 * sizeof(float), 32 * sizeof(float));
            Buffer.MemoryCopy(_upAmpOut + f * 48, _present + f * 80 + 32, 48 * sizeof(float), 48 * sizeof(float));
        }

        RunFcStreamNormAndGate(
            _present, w.UpNorm, w.UpGate, _allNormSums + 640, invDenom, _newNormPower + 640,
            UpFrequencyBins, 1.0f, _upAngOut, 32, _upAmpOut, 48);

        // 8. Output Heads (F: 202 -> 201, zero-copy 2-tap contiguous dot products).
        float* angReW = w.AngConvRealW;
        float* angImW = w.AngConvImagW;
        float* ampW = w.AmpConvW;
        float ampB = w.AmpConvBias;
        float invInGain = 1.0f / inGain;

        for (int f = 0; f < ExpectedFrequencyBins; f++)
        {
            float* aPtr = _upAngOut + f * 32;
            float* mPtr = _upAmpOut + f * 48;
            DotPair64(aPtr, angReW, angImW, out float re, out float im);
            outputPhase[f] = MathF.Atan2(im + 1e-9f, re + 1e-9f);
            float ampVal = Dot96(mPtr, ampW) + ampB;
            outputAmplitude[f] = ampVal > 0f ? ampVal * invInGain : 0f;
        }

        // 9. Commit streaming norm power ring entry and advance overflow-proof ring cursors.
        float* powerDst = _normPowerRing + _ring99 * 705;
        AddVectors(_newNormPower, w.AllPowerAdd, powerDst, 705);

        if (++_ring100 == 100)
        {
            _ring100 = 0;
        }

        if (++_ring99 == 99)
        {
            _ring99 = 0;
        }

        _ring8 = (_ring8 + 1) & 7;
        if (_validHist99 < 99)
        {
            _validHist99++;
        }

        if (_validAttn100 < 100)
        {
            _validAttn100++;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunDenseBlock(GRENetWeights.DenseBlockParams block, float*[] caches, int fBins, int normPowerBase, float invDenom)
    {
        float* curAng = _curAngPadded + 32;
        float* curAmp = _curAmpPadded + 48;

        // Level 0 projects to all 4 layers at once in a single barrier.
        ParallelDualGemm(
            _curAngPadded, 32, block.LevelAngW[0], null, _denseAccAng, 256, 96, 256,
            _curAmpPadded, 48, block.LevelAmpW[0], block.AmpBiasAll, _denseAccAmp, 384, 144, 384,
            fBins, accumulate: false);

        for (int i = 0; i < 4; i++)
        {
            int dilation = 1 << i;
            int slot = _ring8 & (dilation - 1);
            float* delaySlot = caches[i] + slot * (fBins * 80);
            int angColOff = i * 64;
            int ampColOff = i * 96;

            int normOff = normPowerBase + i * 64;
            float* powerOut = _newNormPower + normOff;
            if (GRENetSimdKernels.UseAvx512)
            {
                // Single fused pass: ring-add into _present, shift future into delaySlot, and accumulate sq power.
                Vector512<float> s0 = Vector512<float>.Zero, s1 = Vector512<float>.Zero, s2 = Vector512<float>.Zero;
                Vector512<float> s3 = Vector512<float>.Zero, s4 = Vector512<float>.Zero;
                for (int f = 0; f < fBins; f++)
                {
                    float* angRow = _denseAccAng + f * 256 + angColOff;
                    float* ampRow = _denseAccAmp + f * 384 + ampColOff;
                    float* hRow = delaySlot + f * 80;
                    float* pRow = _present + f * 80;

                    Vector512<float> v0 = Vector512.Load(angRow) + Vector512.Load(hRow);
                    Vector512<float> v1 = Vector512.Load(angRow + 16) + Vector512.Load(hRow + 16);
                    Vector512<float> v2 = Vector512.Load(ampRow) + Vector512.Load(hRow + 32);
                    Vector512<float> v3 = Vector512.Load(ampRow + 16) + Vector512.Load(hRow + 48);
                    Vector512<float> v4 = Vector512.Load(ampRow + 32) + Vector512.Load(hRow + 64);

                    v0.Store(pRow); v1.Store(pRow + 16);
                    v2.Store(pRow + 32); v3.Store(pRow + 48); v4.Store(pRow + 64);

                    Vector512.Load(angRow + 32).Store(hRow);
                    Vector512.Load(angRow + 48).Store(hRow + 16);
                    Vector512.Load(ampRow + 48).Store(hRow + 32);
                    Vector512.Load(ampRow + 64).Store(hRow + 48);
                    Vector512.Load(ampRow + 80).Store(hRow + 64);

                    s0 = Avx512F.FusedMultiplyAdd(v0, v0, s0);
                    s1 = Avx512F.FusedMultiplyAdd(v1, v1, s1);
                    s2 = Avx512F.FusedMultiplyAdd(v2, v2, s2);
                    s3 = Avx512F.FusedMultiplyAdd(v3, v3, s3);
                    s4 = Avx512F.FusedMultiplyAdd(v4, v4, s4);
                }

                Vector512<float> invF = Vector512.Create(1.0f / fBins);
                ((s0 + s1) * invF).Store(powerOut);
                (s2 * invF).Store(powerOut + 16);
                (s3 * invF).Store(powerOut + 32);
                (s4 * invF).Store(powerOut + 48);

                RunFcStreamNormAndGateWithPower(
                    _present, block.Norms[i], block.Gates[i], _allNormSums + normOff, invDenom,
                    powerOut, fBins, 1.0f, curAng, 32, curAmp, 48);
            }
            else
            {
                for (int f = 0; f < fBins; f++)
                {
                    float* angRow = _denseAccAng + f * 256 + angColOff;
                    float* ampRow = _denseAccAmp + f * 384 + ampColOff;
                    float* hRow = delaySlot + f * 80;
                    float* pRow = _present + f * 80;

                    AddVectors(angRow, hRow, pRow, 32);
                    AddVectors(ampRow, hRow + 32, pRow + 32, 48);
                    Buffer.MemoryCopy(angRow + 32, hRow, 32 * sizeof(float), 32 * sizeof(float));
                    Buffer.MemoryCopy(ampRow + 48, hRow + 32, 48 * sizeof(float), 48 * sizeof(float));
                }

                RunFcStreamNormAndGate(
                    _present, block.Norms[i], block.Gates[i], _allNormSums + normOff, invDenom,
                    powerOut, fBins, 1.0f, curAng, 32, curAmp, 48);
            }

            if (i < 3)
            {
                int remLayers = 3 - i;
                int nextAngOff = (i + 1) * 64;
                int nextAmpOff = (i + 1) * 96;
                ParallelDualGemm(
                    _curAngPadded, 32, block.LevelAngW[i + 1], null, _denseAccAng + nextAngOff, 256, 96, remLayers * 64,
                    _curAmpPadded, 48, block.LevelAmpW[i + 1], null, _denseAccAmp + nextAmpOff, 384, 144, remLayers * 96,
                    fBins, accumulate: true);
            }
        }
    }

    // ── Mega-fused Transformer worker slices ─────────────────────────────────────────────────────────────

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunTimeBlockSlice(int workerId, int active)
    {
        int rowStart = workerId * MidFrequencyBins / active;
        int rowEnd = (workerId + 1) * MidFrequencyBins / active;
        int b = _pBlockIdx;
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[b];

        // 1. Time Norm1 + QKV
        GRENetSimdKernels.DualRmsNorm80(_tsX, _tsNorm, blk.TAngScale1, blk.TAmpScale1, rowStart, rowEnd, AngleRmsEps, AmpRmsEps);
        GRENetSimdKernels.Gemm(_tsNorm, 80, blk.TQkvW, null, _tsQkv, 288, rowStart, rowEnd, 80, 288, accumulate: false);

        // 2. Time Attention (heads [rowStart*4 .. rowEnd*4)) + AttOut + SkipNorm2
        GRENetSimdKernels.TimeAttentionHeads(_tsQkv, _kRings[b], _vRings[b], _tsAttended, rowStart * 4, rowEnd * 4, _pAttnSlot, _pValidAttn);
        GRENetSimdKernels.Gemm(_tsAttended, 96, blk.TAttOutW, blk.TAttOutB, _tsAttOut, 80, rowStart, rowEnd, 96, 80, accumulate: false);
        GRENetSimdKernels.SkipDualRmsNorm80(_tsX, _tsAttOut, _tsH, _tsNorm, blk.TAngScale2, blk.TAmpScale2, rowStart, rowEnd, AngleRmsEps, AmpRmsEps);

        // 3. Time-GRU (2 layers) + LeakyReLU + AmpFFN Linear
        float* hPrev0 = _tGruHidden + (2 * b + 0) * (MidFrequencyBins * 96);
        float* hPrev1 = _tGruHidden + (2 * b + 1) * (MidFrequencyBins * 96);
        GRENetSimdKernels.Gemm(_tsNorm + 32, 80, blk.TGruWih0, blk.TGruBih0, _tGruInp, 288, rowStart, rowEnd, 48, 288, accumulate: false);
        GRENetSimdKernels.Gemm(hPrev0, 96, blk.TGruWhh0, blk.TGruBhh0, _tGruHh, 288, rowStart, rowEnd, 96, 288, accumulate: false);
        GRENetSimdKernels.TimeGruGateUpdate96(_tGruInp, _tGruHh, hPrev0, _tGruAct, rowStart, rowEnd, applyLeakyRelu: false);

        GRENetSimdKernels.Gemm(_tGruAct, 96, blk.TGruWih1, blk.TGruBih1, _tGruInp, 288, rowStart, rowEnd, 96, 288, accumulate: false);
        GRENetSimdKernels.Gemm(hPrev1, 96, blk.TGruWhh1, blk.TGruBhh1, _tGruHh, 288, rowStart, rowEnd, 96, 288, accumulate: false);
        GRENetSimdKernels.TimeGruGateUpdate96(_tGruInp, _tGruHh, hPrev1, _tGruAct, rowStart, rowEnd, applyLeakyRelu: true);

        GRENetSimdKernels.Gemm(_tGruAct, 96, blk.TAmpFfnOutW, blk.TAmpFfnOutB, _tsFfnAmp, 48, rowStart, rowEnd, 96, 48, accumulate: false);

        // 4. Time-ComplexFFN (inHist + w1 + gate + w2 + midHist)
        float* inHist = _tAngInHist[b];
        for (int f = rowStart; f < rowEnd; f++)
        {
            Buffer.MemoryCopy(_tsNorm + f * 80, inHist + f * 128 + 96, 32 * sizeof(float), 32 * sizeof(float));
        }

        GRENetSimdKernels.Gemm(inHist, 128, blk.TCffnW1, null, _cffnProj, 256, rowStart, rowEnd, 128, 256, accumulate: false);
        GRENetSimdKernels.ComplexFfnGate64(_cffnProj, blk.TGateLnW, blk.TGateLnB, _cffnGated, rowStart, rowEnd);
        GRENetSimdKernels.Gemm(_cffnGated, 128, blk.TCffnW2, null, _tCffnOut, 128, rowStart, rowEnd, 128, 128, accumulate: false);

        float* midHist = _tAngMidHist[b];
        for (int f = rowStart; f < rowEnd; f++)
        {
            float* ihRow = inHist + f * 128;
            Buffer.MemoryCopy(ihRow + 32, ihRow, 96 * sizeof(float), 96 * sizeof(float));

            float* pRow = _tCffnOut + f * 128;
            float* mRow = midHist + f * 96;
            float* faRow = _tsFfnAng + f * 32;
            AddVectors(pRow, mRow, faRow, 32);
            AddVectors(mRow + 32, pRow + 32, mRow, 64);
            Buffer.MemoryCopy(pRow + 96, mRow + 64, 32 * sizeof(float), 32 * sizeof(float));
        }

        // 5. Time ResidualNorm3 + Freq Norm1 + Freq QKV
        GRENetSimdKernels.ResidualDualRmsNorm80(_tsX, _tsH, _tsFfnAng, _tsFfnAmp, blk.TAngScale3, blk.TAmpScale3, rowStart, rowEnd, AngleRmsEps, AmpRmsEps);
        GRENetSimdKernels.DualRmsNorm80(_tsX, _tsNorm, blk.FAngScale1, blk.FAmpScale1, rowStart, rowEnd, AngleRmsEps, AmpRmsEps);
        GRENetSimdKernels.Gemm(_tsNorm, 80, blk.FQkvW, null, _tsQkv, 288, rowStart, rowEnd, 80, 288, accumulate: false);
    }

    private void RunFreqAttnSlice(int workerId, int active)
    {
        for (int h = workerId; h < 4; h += active)
        {
            GRENetSimdKernels.FreqAttentionHead(_tsQkv, _tsAttended, h);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunFreqPostAttnSlice(int workerId, int active)
    {
        int rowStart = workerId * MidFrequencyBins / active;
        int rowEnd = (workerId + 1) * MidFrequencyBins / active;
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[_pBlockIdx];

        GRENetSimdKernels.Gemm(_tsAttended, 96, blk.FAttOutW, blk.FAttOutB, _tsAttOut, 80, rowStart, rowEnd, 96, 80, accumulate: false);
        GRENetSimdKernels.SkipDualRmsNorm80(_tsX, _tsAttOut, _tsH, _tsNorm, blk.FAngScale2, blk.FAmpScale2, rowStart, rowEnd, AngleRmsEps, AmpRmsEps);
        GRENetSimdKernels.Gemm(_tsNorm + 32, 80, blk.FGruWih, blk.FGruBihFolded, _fGruIh, 576, rowStart, rowEnd, 48, 576, accumulate: false);

        for (int f = rowStart; f < rowEnd; f++)
        {
            Buffer.MemoryCopy(_tsNorm + f * 80, _fCffnPad + (f + 3) * 32, 32 * sizeof(float), 32 * sizeof(float));
        }
    }

    private void RunFreqBiGruSlice(int workerId, int active)
    {
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[_pBlockIdx];
        if (active == 1)
        {
            GRENetSimdKernels.BiGruDirection96Leaky(_fGruIh, 576, blk.FGruRFwd, blk.FGruBhhNFwd, _fGruOut, 192, reverse: false);
            GRENetSimdKernels.BiGruDirection96Leaky(_fGruIh + 288, 576, blk.FGruRBwd, blk.FGruBhhNBwd, _fGruOut + 96, 192, reverse: true);
        }
        else if (workerId == 0)
        {
            GRENetSimdKernels.BiGruDirection96Leaky(_fGruIh, 576, blk.FGruRFwd, blk.FGruBhhNFwd, _fGruOut, 192, reverse: false);
        }
        else
        {
            GRENetSimdKernels.BiGruDirection96Leaky(_fGruIh + 288, 576, blk.FGruRBwd, blk.FGruBhhNBwd, _fGruOut + 96, 192, reverse: true);
        }
    }

    private void RunFreqBiGru2Slice(int workerId, int active)
    {
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[_pBlockIdx];
        bool reverse = workerId >= 2;
        int slice = workerId & 1;
        float* ih = reverse ? _fGruIh + 288 : _fGruIh;
        float* r = (reverse ? blk.FGruRBwd : blk.FGruRFwd) + slice * (96 * 144);
        float* bhhN = reverse ? blk.FGruBhhNBwd : blk.FGruBhhNFwd;
        float* dst = reverse ? _fGruOut + 96 : _fGruOut;
        float* shared = reverse ? _biGruBwdShared : _biGruFwdShared;
        int flagBase = reverse ? 48 : 0;
        int* myFlag = &_biGruSyncFlags[flagBase + slice * 16];
        int* peerFlag = &_biGruSyncFlags[flagBase + (1 - slice) * 16];
        GRENetSimdKernels.BiGruDirection96HalfAvx512(ih, 576, r, bhhN, dst, 192, shared, slice * 48, myFlag, peerFlag, reverse);
    }

    private void RunFreqBiGru3Slice(int workerId, int active)
    {
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[_pBlockIdx];
        bool reverse = workerId >= 3;
        int slice = reverse ? workerId - 3 : workerId;
        float* ih = reverse ? _fGruIh + 288 : _fGruIh;
        float* r = (reverse ? blk.FGruRBwd : blk.FGruRFwd) + slice * (96 * 96);
        float* bhhN = reverse ? blk.FGruBhhNBwd : blk.FGruBhhNFwd;
        float* dst = reverse ? _fGruOut + 96 : _fGruOut;
        float* shared = reverse ? _biGruBwdShared : _biGruFwdShared;
        int flagBase = reverse ? 48 : 0;
        int* myFlag = &_biGruSyncFlags[flagBase + slice * 16];
        int* peer1 = &_biGruSyncFlags[flagBase + ((slice + 1) % 3) * 16];
        int* peer2 = &_biGruSyncFlags[flagBase + ((slice + 2) % 3) * 16];
        GRENetSimdKernels.BiGruDirection96ThirdAvx512(ih, 576, r, bhhN, dst, 192, shared, slice * 32, myFlag, peer1, peer2, reverse);
    }

    private void RunFreqBiGru2AndCffn1Slice(int workerId, int active)
    {
        if (workerId < 4)
        {
            RunFreqBiGru2Slice(workerId, 4);
            return;
        }

        int cffnWorkers = active - 4;
        int cffnId = workerId - 4;
        int rowStart = cffnId * 104 / cffnWorkers;
        int rowEnd = (cffnId + 1) * 104 / cffnWorkers;
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[_pBlockIdx];
        GRENetSimdKernels.Gemm(_fCffnPad, 32, blk.FCffnW1, null, _cffnProj, 256, rowStart, rowEnd, 128, 256, accumulate: false);
        GRENetSimdKernels.ComplexFfnGate64(_cffnProj, blk.FGateLnW, blk.FGateLnB, _cffnGated, rowStart, rowEnd);
    }

    private void RunFreqBiGru3AndCffn1Slice(int workerId, int active)
    {
        if (workerId < 6)
        {
            RunFreqBiGru3Slice(workerId, 6);
            return;
        }

        int cffnWorkers = active - 6;
        int cffnId = workerId - 6;
        int rowStart = cffnId * 104 / cffnWorkers;
        int rowEnd = (cffnId + 1) * 104 / cffnWorkers;
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[_pBlockIdx];
        GRENetSimdKernels.Gemm(_fCffnPad, 32, blk.FCffnW1, null, _cffnProj, 256, rowStart, rowEnd, 128, 256, accumulate: false);
        GRENetSimdKernels.ComplexFfnGate64(_cffnProj, blk.FGateLnW, blk.FGateLnB, _cffnGated, rowStart, rowEnd);
    }

    private void RunFreqCffn1Slice(int workerId, int active)
    {
        int rowStart = workerId * 104 / active;
        int rowEnd = (workerId + 1) * 104 / active;
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[_pBlockIdx];
        GRENetSimdKernels.Gemm(_fCffnPad, 32, blk.FCffnW1, null, _cffnProj, 256, rowStart, rowEnd, 128, 256, accumulate: false);
        GRENetSimdKernels.ComplexFfnGate64(_cffnProj, blk.FGateLnW, blk.FGateLnB, _cffnGated, rowStart, rowEnd);
    }

    private void RunFreqBiGruAndCffn1Slice(int workerId, int active)
    {
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[_pBlockIdx];
        if (workerId == 0)
        {
            GRENetSimdKernels.BiGruDirection96Leaky(_fGruIh, 576, blk.FGruRFwd, blk.FGruBhhNFwd, _fGruOut, 192, reverse: false);
        }
        else if (workerId == 1)
        {
            GRENetSimdKernels.BiGruDirection96Leaky(_fGruIh + 288, 576, blk.FGruRBwd, blk.FGruBhhNBwd, _fGruOut + 96, 192, reverse: true);
        }
        else
        {
            int cffnWorkers = active - 2;
            int cffnId = workerId - 2;
            int rowStart = cffnId * 104 / cffnWorkers;
            int rowEnd = (cffnId + 1) * 104 / cffnWorkers;
            GRENetSimdKernels.Gemm(_fCffnPad, 32, blk.FCffnW1, null, _cffnProj, 256, rowStart, rowEnd, 128, 256, accumulate: false);
            GRENetSimdKernels.ComplexFfnGate64(_cffnProj, blk.FGateLnW, blk.FGateLnB, _cffnGated, rowStart, rowEnd);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunFreqFinishSlice(int workerId, int active)
    {
        int rowStart = workerId * MidFrequencyBins / active;
        int rowEnd = (workerId + 1) * MidFrequencyBins / active;
        GRENetWeights.TransformerBlockParams blk = _weights.Blocks[_pBlockIdx];

        GRENetSimdKernels.Gemm(_fGruOut, 192, blk.FAmpFfnOutW, blk.FAmpFfnOutB, _tsFfnAmp, 48, rowStart, rowEnd, 192, 48, accumulate: false);
        GRENetSimdKernels.Gemm(_cffnGated, 128, blk.FCffnW2, null, _tsFfnAng, 32, rowStart, rowEnd, 512, 32, accumulate: false);
        GRENetSimdKernels.ResidualDualRmsNorm80(_tsX, _tsH, _tsFfnAng, _tsFfnAmp, blk.FAngScale3, blk.FAmpScale3, rowStart, rowEnd, AngleRmsEps, AmpRmsEps);
    }

    // ── Dual-GEMM and Norm+Gate parallel helpers ─────────────────────────────────────────────────────────

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void ParallelDualGemm(
        float* a1, int aStride1, float* b1, float* bias1, float* c1, int cStride1, int k1, int n1,
        float* a2, int aStride2, float* b2, float* bias2, float* c2, int cStride2, int k2, int n2,
        int rows, bool accumulate)
    {
        if (_pool.Threads <= 1)
        {
            GRENetSimdKernels.Gemm(a1, aStride1, b1, bias1, c1, cStride1, 0, rows, k1, n1, accumulate);
            GRENetSimdKernels.Gemm(a2, aStride2, b2, bias2, c2, cStride2, 0, rows, k2, n2, accumulate);
            return;
        }

        _gA1 = a1; _gAStride1 = aStride1; _gB1 = b1; _gBias1 = bias1; _gC1 = c1; _gCStride1 = cStride1; _gK1 = k1; _gN1 = n1;
        _gA2 = a2; _gAStride2 = aStride2; _gB2 = b2; _gBias2 = bias2; _gC2 = c2; _gCStride2 = cStride2; _gK2 = k2; _gN2 = n2;
        _gRows = rows;
        _gAccumulate = accumulate;
        _pool.Execute(_pool.Threads, _dualGemmWorker);
    }

    private void RunDualGemmSlice(int workerId, int active)
    {
        int start = workerId * _gRows / active;
        int end = (workerId + 1) * _gRows / active;
        GRENetSimdKernels.Gemm(_gA1, _gAStride1, _gB1, _gBias1, _gC1, _gCStride1, start, end, _gK1, _gN1, _gAccumulate);
        GRENetSimdKernels.Gemm(_gA2, _gAStride2, _gB2, _gBias2, _gC2, _gCStride2, start, end, _gK2, _gN2, _gAccumulate);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunHeadNorm(
        float* present, GRENetWeights.NormParams norm, float* histSums, float invDenom,
        float* powerOut, float* curAngOut, float* curAmpOut)
    {
        float* gain = stackalloc float[64];
        float* ampScale = stackalloc float[48];
        ComputeStreamNormGain(present, ExpectedFrequencyBins, histSums, invDenom, powerOut, gain, norm.AmpGain, ampScale);

        float* angGain = norm.AngGain;
        float* ampBias = norm.AmpBias;
        if (GRENetSimdKernels.UseAvx512)
        {
            Vector512<float> gAng = Vector512.Load(gain);
            Vector512<float> as0 = Vector512.Load(ampScale), as1 = Vector512.Load(ampScale + 16), as2 = Vector512.Load(ampScale + 32);
            Vector512<float> ab0 = Vector512.Load(ampBias), ab1 = Vector512.Load(ampBias + 16), ab2 = Vector512.Load(ampBias + 32);

            for (int f = 0; f < ExpectedFrequencyBins; f++)
            {
                float* p = present + f * 80;
                Vector512<float> ag = gAng * Vector512.Load(angGain + f * 16);
                float* ao = curAngOut + f * 32;
                (Vector512.Load(p) * ag).Store(ao);
                (Vector512.Load(p + 16) * ag).Store(ao + 16);

                float* mo = curAmpOut + f * 48;
                GRENetSimdKernels.Silu512(Avx512F.FusedMultiplyAdd(Vector512.Load(p + 32), as0, ab0)).Store(mo);
                GRENetSimdKernels.Silu512(Avx512F.FusedMultiplyAdd(Vector512.Load(p + 48), as1, ab1)).Store(mo + 16);
                GRENetSimdKernels.Silu512(Avx512F.FusedMultiplyAdd(Vector512.Load(p + 64), as2, ab2)).Store(mo + 32);
            }
        }
        else if (GRENetSimdKernels.UseAvx2Fma)
        {
            Vector256<float> gAng0 = Vector256.Load(gain), gAng1 = Vector256.Load(gain + 8);
            for (int f = 0; f < ExpectedFrequencyBins; f++)
            {
                float* p = present + f * 80;
                float* fg = angGain + f * 16;
                Vector256<float> ag0 = gAng0 * Vector256.Load(fg);
                Vector256<float> ag1 = gAng1 * Vector256.Load(fg + 8);
                float* ao = curAngOut + f * 32;
                (Vector256.Load(p) * ag0).Store(ao);
                (Vector256.Load(p + 8) * ag1).Store(ao + 8);
                (Vector256.Load(p + 16) * ag0).Store(ao + 16);
                (Vector256.Load(p + 24) * ag1).Store(ao + 24);

                float* mo = curAmpOut + f * 48;
                for (int j = 0; j < 48; j += 8)
                {
                    Vector256<float> v = Fma.MultiplyAdd(Vector256.Load(p + 32 + j), Vector256.Load(ampScale + j), Vector256.Load(ampBias + j));
                    GRENetSimdKernels.Silu256(v).Store(mo + j);
                }
            }
        }
        else
        {
            for (int f = 0; f < ExpectedFrequencyBins; f++)
            {
                float* p = present + f * 80;
                float* fg = angGain + f * 16;
                float* ao = curAngOut + f * 32;
                for (int j = 0; j < 16; j++)
                {
                    float ag = gain[j] * fg[j];
                    ao[j] = p[j] * ag;
                    ao[16 + j] = p[16 + j] * ag;
                }

                float* mo = curAmpOut + f * 48;
                for (int j = 0; j < 48; j++)
                {
                    float v = p[32 + j] * ampScale[j] + ampBias[j];
                    mo[j] = v / (1f + MathF.Exp(-v));
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunFcStreamNormAndGate(
        float* present, GRENetWeights.NormParams norm, GRENetWeights.GateParams gate,
        float* histSums, float invDenom, float* powerOut, int fBins, float beta,
        float* angDst, int angDstStride, float* ampDst, int ampDstStride)
    {
        float* gain = stackalloc float[64];
        float* ampScale = stackalloc float[48];
        ComputeStreamNormGain(present, fBins, histSums, invDenom, powerOut, gain, norm.AmpGain, ampScale);
        DispatchNormGate(present, norm, gate, gain, ampScale, fBins, beta, angDst, angDstStride, ampDst, ampDstStride);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunFcStreamNormAndGateWithPower(
        float* present, GRENetWeights.NormParams norm, GRENetWeights.GateParams gate,
        float* histSums, float invDenom, float* powerReady, int fBins, float beta,
        float* angDst, int angDstStride, float* ampDst, int ampDstStride)
    {
        float* gain = stackalloc float[64];
        float* ampScale = stackalloc float[48];
        FinalizeStreamNormGain(histSums, invDenom, powerReady, gain, norm.AmpGain, ampScale);
        DispatchNormGate(present, norm, gate, gain, ampScale, fBins, beta, angDst, angDstStride, ampDst, ampDstStride);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void DispatchNormGate(
        float* present, GRENetWeights.NormParams norm, GRENetWeights.GateParams gate,
        float* gain, float* ampScale, int fBins, float beta,
        float* angDst, int angDstStride, float* ampDst, int ampDstStride)
    {
        _ngPresent = present;
        _ngNorm = norm;
        _ngGate = gate;
        _ngGain = gain;
        _ngAmpScale = ampScale;
        _ngFBins = fBins;
        _ngBeta = beta;
        _ngAngDst = angDst;
        _ngAngDstStride = angDstStride;
        _ngAmpDst = ampDst;
        _ngAmpDstStride = ampDstStride;

        if (_pool.Threads <= 1)
        {
            RunNormGateSlice(0, 1);
        }
        else
        {
            _pool.Execute(_pool.Threads, _normGateWorker);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunNormGateSlice(int workerId, int active)
    {
        int fBins = _ngFBins;
        int rowStart = workerId * fBins / active;
        int rowEnd = (workerId + 1) * fBins / active;
        float* present = _ngPresent;
        GRENetWeights.NormParams norm = _ngNorm!;
        GRENetWeights.GateParams gate = _ngGate!;
        float* gain = _ngGain;
        float* ampScale = _ngAmpScale;
        float* angGain = norm.AngGain;
        float* ampBias = norm.AmpBias;
        float beta = _ngBeta;
        float* angDst = _ngAngDst;
        int angDstStride = _ngAngDstStride;
        float* ampDst = _ngAmpDst;
        int ampDstStride = _ngAmpDstStride;

        bool avx512 = GRENetSimdKernels.UseAvx512;
        bool avx2 = GRENetSimdKernels.UseAvx2Fma;

        // Pass 1: normalize present -> rn/in in-place, mag, ampAct = SiLU(an).
        if (avx512)
        {
            Vector512<float> gAng = Vector512.Load(gain);
            Vector512<float> as0 = Vector512.Load(ampScale), as1 = Vector512.Load(ampScale + 16), as2 = Vector512.Load(ampScale + 32);
            Vector512<float> ab0 = Vector512.Load(ampBias), ab1 = Vector512.Load(ampBias + 16), ab2 = Vector512.Load(ampBias + 32);
            Vector512<float> eps = Vector512.Create(1e-9f);

            for (int f = rowStart; f < rowEnd; f++)
            {
                float* p = present + f * 80;
                Vector512<float> ag = gAng * Vector512.Load(angGain + f * 16);
                Vector512<float> rn = Vector512.Load(p) * ag;
                Vector512<float> inV = Vector512.Load(p + 16) * ag;
                rn.Store(p);
                inV.Store(p + 16);
                Avx512F.Sqrt(Avx512F.FusedMultiplyAdd(rn, rn, Avx512F.FusedMultiplyAdd(inV, inV, eps))).Store(_normMag + f * 16);

                float* act = _normAmpAct + f * 48;
                GRENetSimdKernels.Silu512(Avx512F.FusedMultiplyAdd(Vector512.Load(p + 32), as0, ab0)).Store(act);
                GRENetSimdKernels.Silu512(Avx512F.FusedMultiplyAdd(Vector512.Load(p + 48), as1, ab1)).Store(act + 16);
                GRENetSimdKernels.Silu512(Avx512F.FusedMultiplyAdd(Vector512.Load(p + 64), as2, ab2)).Store(act + 32);
            }
        }
        else if (avx2)
        {
            Vector256<float> gAng0 = Vector256.Load(gain), gAng1 = Vector256.Load(gain + 8);
            Vector256<float> eps = Vector256.Create(1e-9f);

            for (int f = rowStart; f < rowEnd; f++)
            {
                float* p = present + f * 80;
                float* fg = angGain + f * 16;
                Vector256<float> ag0 = gAng0 * Vector256.Load(fg);
                Vector256<float> ag1 = gAng1 * Vector256.Load(fg + 8);
                Vector256<float> rn0 = Vector256.Load(p) * ag0, rn1 = Vector256.Load(p + 8) * ag1;
                Vector256<float> in0 = Vector256.Load(p + 16) * ag0, in1 = Vector256.Load(p + 24) * ag1;
                rn0.Store(p); rn1.Store(p + 8); in0.Store(p + 16); in1.Store(p + 24);
                Avx.Sqrt(Fma.MultiplyAdd(rn0, rn0, Fma.MultiplyAdd(in0, in0, eps))).Store(_normMag + f * 16);
                Avx.Sqrt(Fma.MultiplyAdd(rn1, rn1, Fma.MultiplyAdd(in1, in1, eps))).Store(_normMag + f * 16 + 8);

                float* act = _normAmpAct + f * 48;
                for (int j = 0; j < 48; j += 8)
                {
                    Vector256<float> v = Fma.MultiplyAdd(Vector256.Load(p + 32 + j), Vector256.Load(ampScale + j), Vector256.Load(ampBias + j));
                    GRENetSimdKernels.Silu256(v).Store(act + j);
                }
            }
        }
        else
        {
            for (int f = rowStart; f < rowEnd; f++)
            {
                float* p = present + f * 80;
                float* fg = angGain + f * 16;
                float* mag = _normMag + f * 16;
                for (int j = 0; j < 16; j++)
                {
                    float ag = gain[j] * fg[j];
                    float rn = p[j] * ag;
                    float inV = p[16 + j] * ag;
                    p[j] = rn;
                    p[16 + j] = inV;
                    mag[j] = MathF.Sqrt(rn * rn + inV * inV + 1e-9f);
                }

                float* act = _normAmpAct + f * 48;
                for (int j = 0; j < 48; j++)
                {
                    float v = p[32 + j] * ampScale[j] + ampBias[j];
                    act[j] = v / (1f + MathF.Exp(-v));
                }
            }
        }

        // Pass 2: row-sliced 1x1 cross-branch projections (stays L1-hot on this core!).
        GRENetSimdKernels.Gemm(_normAmpAct, 48, gate.A2gW, gate.A2gB, _a2gOut, 16, rowStart, rowEnd, 48, 16, accumulate: false);
        GRENetSimdKernels.Gemm(_normMag, 16, gate.G2aW, gate.G2aB, _g2aOut, 48, rowStart, rowEnd, 16, 48, accumulate: false);

        // Pass 3: learnable-sigmoid gating.
        float* sA2g = gate.SA2g;
        float* sG2a = gate.SG2a;
        if (avx512)
        {
            Vector512<float> betaV = Vector512.Create(beta);
            for (int f = rowStart; f < rowEnd; f++)
            {
                float* p = present + f * 80;
                Vector512<float> wa = GRENetSimdKernels.Sigmoid512(Vector512.Load(sA2g + f * 16) * Vector512.Load(_a2gOut + f * 16));
                if (beta != 1.0f)
                {
                    wa *= betaV;
                }

                float* ao = angDst + f * angDstStride;
                (Vector512.Load(p) * wa).Store(ao);
                (Vector512.Load(p + 16) * wa).Store(ao + 16);

                float* act = _normAmpAct + f * 48;
                float* go = _g2aOut + f * 48;
                float* sg = sG2a + f * 48;
                float* mo = ampDst + f * ampDstStride;
                Vector512<float> wm0 = GRENetSimdKernels.Sigmoid512(Vector512.Load(sg) * Vector512.Load(go));
                Vector512<float> wm1 = GRENetSimdKernels.Sigmoid512(Vector512.Load(sg + 16) * Vector512.Load(go + 16));
                Vector512<float> wm2 = GRENetSimdKernels.Sigmoid512(Vector512.Load(sg + 32) * Vector512.Load(go + 32));
                if (beta != 1.0f)
                {
                    wm0 *= betaV; wm1 *= betaV; wm2 *= betaV;
                }

                (Vector512.Load(act) * wm0).Store(mo);
                (Vector512.Load(act + 16) * wm1).Store(mo + 16);
                (Vector512.Load(act + 32) * wm2).Store(mo + 32);
            }
        }
        else if (avx2)
        {
            Vector256<float> betaV = Vector256.Create(beta);
            for (int f = rowStart; f < rowEnd; f++)
            {
                float* p = present + f * 80;
                Vector256<float> wa0 = GRENetSimdKernels.Sigmoid256(Vector256.Load(sA2g + f * 16) * Vector256.Load(_a2gOut + f * 16));
                Vector256<float> wa1 = GRENetSimdKernels.Sigmoid256(Vector256.Load(sA2g + f * 16 + 8) * Vector256.Load(_a2gOut + f * 16 + 8));
                if (beta != 1.0f)
                {
                    wa0 *= betaV; wa1 *= betaV;
                }

                float* ao = angDst + f * angDstStride;
                (Vector256.Load(p) * wa0).Store(ao);
                (Vector256.Load(p + 8) * wa1).Store(ao + 8);
                (Vector256.Load(p + 16) * wa0).Store(ao + 16);
                (Vector256.Load(p + 24) * wa1).Store(ao + 24);

                float* act = _normAmpAct + f * 48;
                float* go = _g2aOut + f * 48;
                float* sg = sG2a + f * 48;
                float* mo = ampDst + f * ampDstStride;
                for (int j = 0; j < 48; j += 8)
                {
                    Vector256<float> wm = GRENetSimdKernels.Sigmoid256(Vector256.Load(sg + j) * Vector256.Load(go + j));
                    if (beta != 1.0f)
                    {
                        wm *= betaV;
                    }

                    (Vector256.Load(act + j) * wm).Store(mo + j);
                }
            }
        }
        else
        {
            for (int f = rowStart; f < rowEnd; f++)
            {
                float* p = present + f * 80;
                float* ao = angDst + f * angDstStride;
                float* sa = sA2g + f * 16;
                float* a2g = _a2gOut + f * 16;
                for (int j = 0; j < 16; j++)
                {
                    float wa = beta / (1f + MathF.Exp(-(sa[j] * a2g[j])));
                    ao[j] = p[j] * wa;
                    ao[16 + j] = p[16 + j] * wa;
                }

                float* act = _normAmpAct + f * 48;
                float* go = _g2aOut + f * 48;
                float* sg = sG2a + f * 48;
                float* mo = ampDst + f * ampDstStride;
                for (int j = 0; j < 48; j++)
                {
                    float wm = beta / (1f + MathF.Exp(-(sg[j] * go[j])));
                    mo[j] = act[j] * wm;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ComputeStreamNormGain(
        float* present, int fBins, float* histSums, float invDenom,
        float* powerOut, float* gainOut, float* ampGain, float* ampScaleOut)
    {
        if (GRENetSimdKernels.UseAvx512)
        {
            Vector512<float> s0 = Vector512<float>.Zero, s1 = Vector512<float>.Zero, s2 = Vector512<float>.Zero;
            Vector512<float> s3 = Vector512<float>.Zero, s4 = Vector512<float>.Zero;
            for (int f = 0; f < fBins; f++)
            {
                float* p = present + f * 80;
                Vector512<float> v0 = Vector512.Load(p), v1 = Vector512.Load(p + 16);
                Vector512<float> v2 = Vector512.Load(p + 32), v3 = Vector512.Load(p + 48), v4 = Vector512.Load(p + 64);
                s0 = Avx512F.FusedMultiplyAdd(v0, v0, s0);
                s1 = Avx512F.FusedMultiplyAdd(v1, v1, s1);
                s2 = Avx512F.FusedMultiplyAdd(v2, v2, s2);
                s3 = Avx512F.FusedMultiplyAdd(v3, v3, s3);
                s4 = Avx512F.FusedMultiplyAdd(v4, v4, s4);
            }

            Vector512<float> invF = Vector512.Create(1.0f / fBins);
            ((s0 + s1) * invF).Store(powerOut);
            (s2 * invF).Store(powerOut + 16);
            (s3 * invF).Store(powerOut + 32);
            (s4 * invF).Store(powerOut + 48);
        }
        else if (GRENetSimdKernels.UseAvx2Fma)
        {
            float* sq = stackalloc float[80];
            for (int j = 0; j < 80; j++)
            {
                sq[j] = 0f;
            }

            for (int f = 0; f < fBins; f++)
            {
                float* p = present + f * 80;
                for (int j = 0; j < 80; j += 8)
                {
                    Vector256<float> v = Vector256.Load(p + j);
                    Fma.MultiplyAdd(v, v, Vector256.Load(sq + j)).Store(sq + j);
                }
            }

            float invF = 1.0f / fBins;
            for (int j = 0; j < 16; j++)
            {
                powerOut[j] = (sq[j] + sq[16 + j]) * invF;
            }

            for (int j = 0; j < 48; j++)
            {
                powerOut[16 + j] = sq[32 + j] * invF;
            }
        }
        else
        {
            float* sq = stackalloc float[80];
            for (int j = 0; j < 80; j++)
            {
                sq[j] = 0f;
            }

            for (int f = 0; f < fBins; f++)
            {
                float* p = present + f * 80;
                for (int j = 0; j < 80; j++)
                {
                    sq[j] += p[j] * p[j];
                }
            }

            float invF = 1.0f / fBins;
            for (int j = 0; j < 16; j++)
            {
                powerOut[j] = (sq[j] + sq[16 + j]) * invF;
            }

            for (int j = 0; j < 48; j++)
            {
                powerOut[16 + j] = sq[32 + j] * invF;
            }
        }

        FinalizeStreamNormGain(histSums, invDenom, powerOut, gainOut, ampGain, ampScaleOut);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private void FinalizeStreamNormGain(
        float* histSums, float invDenom, float* powerOut, float* gainOut, float* ampGain, float* ampScaleOut)
    {
        float* eps = _weights.NormEps;
        for (int j = 0; j < 64; j++)
        {
            float meanEps = (histSums[j] + powerOut[j]) * invDenom + eps[j];
            gainOut[j] = 1.0f / MathF.Sqrt(MathF.Max(meanEps, MinMeanEps));
        }

        for (int j = 0; j < 48; j++)
        {
            ampScaleOut[j] = gainOut[16 + j] * ampGain[j];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void SumNormPowerRing(float* ring, float* priorPlusOff, float* dst, int validRows)
    {
        if (validRows == 0)
        {
            Buffer.MemoryCopy(priorPlusOff, dst, 705 * sizeof(float), 705 * sizeof(float));
            return;
        }

        if (GRENetSimdKernels.UseAvx512)
        {
            // Keep 8 ZMM accumulators (128 floats) in registers across all rows so dst is written once, not 99x.
            int j = 0;
            for (; j + 128 <= 704; j += 128)
            {
                Vector512<float> a0 = Vector512.Load(priorPlusOff + j + 0);
                Vector512<float> a1 = Vector512.Load(priorPlusOff + j + 16);
                Vector512<float> a2 = Vector512.Load(priorPlusOff + j + 32);
                Vector512<float> a3 = Vector512.Load(priorPlusOff + j + 48);
                Vector512<float> a4 = Vector512.Load(priorPlusOff + j + 64);
                Vector512<float> a5 = Vector512.Load(priorPlusOff + j + 80);
                Vector512<float> a6 = Vector512.Load(priorPlusOff + j + 96);
                Vector512<float> a7 = Vector512.Load(priorPlusOff + j + 112);
                float* row = ring + j;
                for (int r = 0; r < validRows; r++, row += 705)
                {
                    a0 += Vector512.Load(row + 0);
                    a1 += Vector512.Load(row + 16);
                    a2 += Vector512.Load(row + 32);
                    a3 += Vector512.Load(row + 48);
                    a4 += Vector512.Load(row + 64);
                    a5 += Vector512.Load(row + 80);
                    a6 += Vector512.Load(row + 96);
                    a7 += Vector512.Load(row + 112);
                }

                a0.Store(dst + j + 0); a1.Store(dst + j + 16); a2.Store(dst + j + 32); a3.Store(dst + j + 48);
                a4.Store(dst + j + 64); a5.Store(dst + j + 80); a6.Store(dst + j + 96); a7.Store(dst + j + 112);
            }

            // Remaining 64 floats (j = 640..703) + tail scalar 704.
            {
                Vector512<float> a0 = Vector512.Load(priorPlusOff + j + 0);
                Vector512<float> a1 = Vector512.Load(priorPlusOff + j + 16);
                Vector512<float> a2 = Vector512.Load(priorPlusOff + j + 32);
                Vector512<float> a3 = Vector512.Load(priorPlusOff + j + 48);
                float tail = priorPlusOff[704];
                float* row = ring + j;
                for (int r = 0; r < validRows; r++, row += 705)
                {
                    a0 += Vector512.Load(row + 0);
                    a1 += Vector512.Load(row + 16);
                    a2 += Vector512.Load(row + 32);
                    a3 += Vector512.Load(row + 48);
                    tail += row[64];
                }

                a0.Store(dst + j + 0); a1.Store(dst + j + 16); a2.Store(dst + j + 32); a3.Store(dst + j + 48);
                dst[704] = tail;
            }
        }
        else if (GRENetSimdKernels.UseAvx2Fma)
        {
            Buffer.MemoryCopy(priorPlusOff, dst, 705 * sizeof(float), 705 * sizeof(float));
            for (int r = 0; r < validRows; r++)
            {
                float* row = ring + r * 705;
                for (int j = 0; j < 704; j += 8)
                {
                    (Vector256.Load(dst + j) + Vector256.Load(row + j)).Store(dst + j);
                }

                dst[704] += row[704];
            }
        }
        else
        {
            Buffer.MemoryCopy(priorPlusOff, dst, 705 * sizeof(float), 705 * sizeof(float));
            for (int r = 0; r < validRows; r++)
            {
                float* row = ring + r * 705;
                for (int j = 0; j < 705; j++)
                {
                    dst[j] += row[j];
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddVectors(float* a, float* b, float* dst, int count)
    {
        int i = 0;
        if (GRENetSimdKernels.UseAvx512)
        {
            for (; i + 16 <= count; i += 16)
            {
                (Vector512.Load(a + i) + Vector512.Load(b + i)).Store(dst + i);
            }
        }
        else if (GRENetSimdKernels.UseAvx2Fma)
        {
            for (; i + 8 <= count; i += 8)
            {
                (Vector256.Load(a + i) + Vector256.Load(b + i)).Store(dst + i);
            }
        }

        for (; i < count; i++)
        {
            dst[i] = a[i] + b[i];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void DotPair64(float* x, float* w0, float* w1, out float dot0, out float dot1)
    {
        if (GRENetSimdKernels.UseAvx512)
        {
            Vector512<float> a0 = Vector512<float>.Zero, a1 = Vector512<float>.Zero;
            for (int i = 0; i < 64; i += 16)
            {
                Vector512<float> xv = Vector512.Load(x + i);
                a0 = Avx512F.FusedMultiplyAdd(xv, Vector512.Load(w0 + i), a0);
                a1 = Avx512F.FusedMultiplyAdd(xv, Vector512.Load(w1 + i), a1);
            }

            dot0 = GRENetSimdKernels.HorizontalSum512(a0);
            dot1 = GRENetSimdKernels.HorizontalSum512(a1);
        }
        else if (GRENetSimdKernels.UseAvx2Fma)
        {
            Vector256<float> a0 = Vector256<float>.Zero, a1 = Vector256<float>.Zero;
            for (int i = 0; i < 64; i += 8)
            {
                Vector256<float> xv = Vector256.Load(x + i);
                a0 = Fma.MultiplyAdd(xv, Vector256.Load(w0 + i), a0);
                a1 = Fma.MultiplyAdd(xv, Vector256.Load(w1 + i), a1);
            }

            dot0 = GRENetSimdKernels.HorizontalSum256(a0);
            dot1 = GRENetSimdKernels.HorizontalSum256(a1);
        }
        else
        {
            float s0 = 0f, s1 = 0f;
            for (int i = 0; i < 64; i++)
            {
                s0 = MathF.FusedMultiplyAdd(x[i], w0[i], s0);
                s1 = MathF.FusedMultiplyAdd(x[i], w1[i], s1);
            }

            dot0 = s0;
            dot1 = s1;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float Dot96(float* x, float* w)
    {
        if (GRENetSimdKernels.UseAvx512)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            for (int i = 0; i < 96; i += 16)
            {
                acc = Avx512F.FusedMultiplyAdd(Vector512.Load(x + i), Vector512.Load(w + i), acc);
            }

            return GRENetSimdKernels.HorizontalSum512(acc);
        }

        if (GRENetSimdKernels.UseAvx2Fma)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            for (int i = 0; i < 96; i += 8)
            {
                acc = Fma.MultiplyAdd(Vector256.Load(x + i), Vector256.Load(w + i), acc);
            }

            return GRENetSimdKernels.HorizontalSum256(acc);
        }

        float sum = 0f;
        for (int i = 0; i < 96; i++)
        {
            sum = MathF.FusedMultiplyAdd(x[i], w[i], sum);
        }

        return sum;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ClearGuardRow(float* padded, int rowIndex, int width)
    {
        NativeMemory.Clear(padded + rowIndex * width, (nuint)width * sizeof(float));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Align16(int count) => (count + 15) & ~15;
}
