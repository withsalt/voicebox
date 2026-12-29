using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace VoiceBox.Speaker.Streaming.Internal;

/// <summary>
/// Reads <c>stream_sv_head.bin</c> (<c>VBXH</c> v1 binary format) and executes SIMD-accelerated
/// <c>LayerNorm(1024) -&gt; Linear(1024-&gt;256) -&gt; L2Norm</c> projection plus double-precision
/// two-pass centered masked ASTP pooling matching PyTorch <c>MaskedIncrementalASTP</c> 1:1.
/// </summary>
internal sealed class StreamingSpeakerHeadProjector
{
    private const uint MagicBytes = 0x48584256; // "VBXH" little-endian
    private const ushort SupportedVersion = 1;
    private const int HeaderBytes = 24;
    private const double LayerNormEps = 1e-5;
    private const double AstpVarEps = 1e-6;

    private readonly float[] _lnWeight;
    private readonly float[] _lnBias;
    private readonly float[] _projWeight; // [OutDim, InDim] row-major
    private readonly float[] _projBias;
    private readonly float[] _globalFbankMean;
    private readonly float[] _globalFbankStd;

    private StreamingSpeakerHeadProjector(
        int inDim,
        int outDim,
        int fbankDim,
        float[] lnW,
        float[] lnB,
        float[] projW,
        float[] projB,
        float[] fbMean,
        float[] fbStd)
    {
        InDim = inDim;
        FrameDim = inDim / 2;
        OutDim = outDim;
        FbankDim = fbankDim;
        _lnWeight = lnW;
        _lnBias = lnB;
        _projWeight = projW;
        _projBias = projB;
        _globalFbankMean = fbMean;
        _globalFbankStd = fbStd;
    }

    public int InDim { get; }
    public int FrameDim { get; }
    public int OutDim { get; }
    public int FbankDim { get; }
    public ReadOnlySpan<float> GlobalFbankMean => _globalFbankMean;
    public ReadOnlySpan<float> GlobalFbankStd => _globalFbankStd;

    public static StreamingSpeakerHeadProjector Load(string path, int expectedFrameDim, int expectedOutDim, int expectedFbankDim)
    {
        if (!File.Exists(path))
            throw new FileNotFoundException($"Streaming speaker head binary not found: {path}", path);

        byte[] bytes = File.ReadAllBytes(path);
        if (bytes.Length < HeaderBytes)
            throw new InvalidDataException($"Streaming speaker head binary '{path}' is truncated ({bytes.Length} bytes).");

        ReadOnlySpan<byte> span = bytes;
        uint magic = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(0, 4));
        ushort version = BinaryPrimitives.ReadUInt16LittleEndian(span.Slice(4, 2));
        uint inDim = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(8, 4));
        uint outDim = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(12, 4));
        uint fbankDim = BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(16, 4));

        if (magic != MagicBytes || version != SupportedVersion)
            throw new InvalidDataException($"Streaming speaker head binary '{path}' has unsupported header magic=0x{magic:X8}, version={version}.");
        if (inDim != (uint)(expectedFrameDim * 2) || outDim != (uint)expectedOutDim || fbankDim != (uint)expectedFbankDim)
        {
            throw new InvalidDataException(
                $"Head binary '{path}' dims ({inDim},{outDim},{fbankDim}) != config ({expectedFrameDim * 2},{expectedOutDim},{expectedFbankDim}).");
        }

        int iDim = (int)inDim;
        int oDim = (int)outDim;
        int fDim = (int)fbankDim;
        long expectedFloats = (long)iDim + iDim + (long)oDim * iDim + oDim + fDim + fDim;
        long expectedBytes = HeaderBytes + expectedFloats * sizeof(float);
        if (bytes.Length != expectedBytes)
            throw new InvalidDataException($"Streaming speaker head binary '{path}' byte length {bytes.Length} != expected {expectedBytes}.");

        int pos = HeaderBytes;
        float[] lnW = ReadFiniteFloats(span, ref pos, iDim, path, "ln_weight");
        float[] lnB = ReadFiniteFloats(span, ref pos, iDim, path, "ln_bias");
        float[] projW = ReadFiniteFloats(span, ref pos, checked(oDim * iDim), path, "proj_weight");
        float[] projB = ReadFiniteFloats(span, ref pos, oDim, path, "proj_bias");
        float[] fbMean = ReadFiniteFloats(span, ref pos, fDim, path, "global_fbank_mean");
        float[] fbStd = ReadFiniteFloats(span, ref pos, fDim, path, "global_fbank_std");

        return new StreamingSpeakerHeadProjector(iDim, oDim, fDim, lnW, lnB, projW, projB, fbMean, fbStd);
    }

    /// <summary>
    /// Projects double-precision ASTP <paramref name="mean"/> and <paramref name="std"/> (each length
    /// <see cref="FrameDim"/>) through LayerNorm + Linear + L2Norm into <paramref name="dstEmbedding"/>.
    /// Zero heap allocations.
    /// </summary>
    public bool ProjectPooledStats(ReadOnlySpan<double> mean, ReadOnlySpan<double> std, Span<float> dstEmbedding)
    {
        if (mean.Length != FrameDim || std.Length != FrameDim || dstEmbedding.Length < OutDim)
            return false;

        Span<float> x = stackalloc float[InDim];
        double sum = 0;
        for (int i = 0; i < FrameDim; i++)
        {
            double mv = mean[i];
            double sv = std[i];
            if (!double.IsFinite(mv) || !double.IsFinite(sv))
                return false;
            float mf = (float)mv;
            float sf = (float)sv;
            x[i] = mf;
            x[FrameDim + i] = sf;
            sum += mf + sf;
        }

        double mu = sum / InDim;
        double varSum = 0;
        for (int i = 0; i < InDim; i++)
        {
            double diff = x[i] - mu;
            varSum += diff * diff;
        }

        double invStd = 1.0 / Math.Sqrt(varSum / InDim + LayerNormEps);
        for (int i = 0; i < InDim; i++)
            x[i] = (float)((x[i] - mu) * invStd) * _lnWeight[i] + _lnBias[i];

        double normSq = 0;
        ReadOnlySpan<float> wAll = _projWeight;
        for (int o = 0; o < OutDim; o++)
        {
            float v = DotSimd(wAll.Slice(o * InDim, InDim), x) + _projBias[o];
            if (!float.IsFinite(v))
                return false;
            dstEmbedding[o] = v;
            normSq += (double)v * v;
        }

        if (!(normSq > 0) || !double.IsFinite(normSq))
            return false;
        float invNorm = (float)(1.0 / Math.Sqrt(normSq));
        for (int o = 0; o < OutDim; o++)
            dstEmbedding[o] *= invNorm;
        return true;
    }

    /// <summary>
    /// Double-precision two-pass centered masked ASTP pooling over <paramref name="steps"/> 20ms frames,
    /// followed by <see cref="ProjectPooledStats"/>. Matches PyTorch <c>MaskedIncrementalASTP</c> 1:1.
    /// </summary>
    public bool PoolAndProject(ReadOnlySpan<float> h, ReadOnlySpan<float> w, int steps, ReadOnlySpan<float> mask, float uniformFloor, Span<float> dstEmbedding)
    {
        if (steps <= 0 || h.Length < steps * FrameDim || w.Length < steps * FrameDim || dstEmbedding.Length < OutDim)
            return false;
        if (!mask.IsEmpty && mask.Length < steps)
            return false;

        bool hasMask = !mask.IsEmpty;
        double mSum = 0;
        for (int t = 0; t < steps; t++)
        {
            double mt = hasMask ? Math.Clamp(mask[t], 0.0, 1.0) : 1.0;
            mSum += mt;
        }
        if (!(mSum > 1e-6))
            return false;

        Span<double> wMean = stackalloc double[FrameDim];
        wMean.Clear();
        for (int t = 0; t < steps; t++)
        {
            double mt = hasMask ? Math.Clamp(mask[t], 0.0, 1.0) : 1.0;
            if (mt <= 0)
                continue;
            ReadOnlySpan<float> wt = w.Slice(t * FrameDim, FrameDim);
            for (int d = 0; d < FrameDim; d++)
                wMean[d] += mt * wt[d];
        }
        for (int d = 0; d < FrameDim; d++)
            wMean[d] = Math.Max(1e-6, wMean[d] / mSum);

        double alpha = 1.0 - uniformFloor;
        Span<double> uSum = stackalloc double[FrameDim];
        Span<double> mean = stackalloc double[FrameDim];
        uSum.Clear();
        mean.Clear();
        for (int t = 0; t < steps; t++)
        {
            double mt = hasMask ? Math.Clamp(mask[t], 0.0, 1.0) : 1.0;
            if (mt <= 0)
                continue;
            ReadOnlySpan<float> ht = h.Slice(t * FrameDim, FrameDim);
            ReadOnlySpan<float> wt = w.Slice(t * FrameDim, FrameDim);
            for (int d = 0; d < FrameDim; d++)
            {
                double u = mt * (alpha * (wt[d] / wMean[d]) + uniformFloor);
                uSum[d] += u;
                mean[d] += u * ht[d];
            }
        }
        for (int d = 0; d < FrameDim; d++)
        {
            uSum[d] = Math.Max(1e-6, uSum[d]);
            mean[d] /= uSum[d];
        }

        // Second pass: centered variance avoids catastrophic cancellation in float32.
        Span<double> varAcc = stackalloc double[FrameDim];
        varAcc.Clear();
        for (int t = 0; t < steps; t++)
        {
            double mt = hasMask ? Math.Clamp(mask[t], 0.0, 1.0) : 1.0;
            if (mt <= 0)
                continue;
            ReadOnlySpan<float> ht = h.Slice(t * FrameDim, FrameDim);
            ReadOnlySpan<float> wt = w.Slice(t * FrameDim, FrameDim);
            for (int d = 0; d < FrameDim; d++)
            {
                double u = mt * (alpha * (wt[d] / wMean[d]) + uniformFloor);
                double diff = ht[d] - mean[d];
                varAcc[d] += u * diff * diff;
            }
        }

        Span<double> std = stackalloc double[FrameDim];
        for (int d = 0; d < FrameDim; d++)
            std[d] = Math.Sqrt(Math.Max(0.0, varAcc[d] / uSum[d]) + AstpVarEps);

        return ProjectPooledStats(mean, std, dstEmbedding);
    }

    private static float DotSimd(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float dot = 0f;
        int i = 0;
        int len = a.Length;
        ref float refA = ref MemoryMarshal.GetReference(a);
        ref float refB = ref MemoryMarshal.GetReference(b);
        if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            Vector<float> acc = Vector<float>.Zero;
            int step = Vector<float>.Count;
            int limit = len - step;
            for (; i <= limit; i += step)
                acc += Vector.LoadUnsafe(ref refA, (nuint)i) * Vector.LoadUnsafe(ref refB, (nuint)i);
            dot = Vector.Sum(acc);
        }

        for (; i < len; i++)
            dot += Unsafe.Add(ref refA, i) * Unsafe.Add(ref refB, i);
        return dot;
    }

    private static float[] ReadFiniteFloats(ReadOnlySpan<byte> span, ref int pos, int count, string path, string name)
    {
        var arr = new float[count];
        for (int i = 0; i < count; i++)
        {
            float v = BinaryPrimitives.ReadSingleLittleEndian(span.Slice(pos, 4));
            pos += 4;
            if (!float.IsFinite(v))
                throw new InvalidDataException($"Streaming speaker head binary '{path}' contains non-finite value in '{name}' at [{i}].");
            arr[i] = v;
        }
        return arr;
    }
}
