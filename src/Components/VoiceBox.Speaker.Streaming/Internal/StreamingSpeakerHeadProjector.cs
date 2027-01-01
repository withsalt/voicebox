using System.Buffers;
using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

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
    private const int FloatExponentMask = 0x7F800000;
    private const long DoubleExponentMask = 0x7FF0000000000000L;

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
        if (expectedFrameDim <= 0 || expectedFrameDim > int.MaxValue / 2)
            throw new ArgumentOutOfRangeException(nameof(expectedFrameDim), expectedFrameDim, "expectedFrameDim must be in (0, int.MaxValue / 2].");
        if (expectedOutDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(expectedOutDim), expectedOutDim, "expectedOutDim must be positive.");
        if (expectedFbankDim <= 0)
            throw new ArgumentOutOfRangeException(nameof(expectedFbankDim), expectedFbankDim, "expectedFbankDim must be positive.");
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
        int expectedInDim = checked(expectedFrameDim * 2);
        if (inDim != (uint)expectedInDim || outDim != (uint)expectedOutDim || fbankDim != (uint)expectedFbankDim)
        {
            throw new InvalidDataException(
                $"Head binary '{path}' dims ({inDim},{outDim},{fbankDim}) != config ({expectedInDim},{expectedOutDim},{expectedFbankDim}).");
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
    /// Zero heap allocations for <see cref="InDim"/> &lt;= 2048.
    /// </summary>
    public bool ProjectPooledStats(ReadOnlySpan<double> mean, ReadOnlySpan<double> std, Span<float> dstEmbedding)
    {
        int frameDim = FrameDim;
        int inDim = InDim;
        int outDim = OutDim;
        if (mean.Length != frameDim || std.Length != frameDim || dstEmbedding.Length < outDim)
            return false;

        float[]? rentedX = inDim > 2048 ? ArrayPool<float>.Shared.Rent(inDim) : null;
        try
        {
            Span<float> x = rentedX is not null ? rentedX.AsSpan(0, inDim) : stackalloc float[inDim];
            if (!CopyAndSumStats(mean, std, x, out double sum))
                return false;

            double mu = sum / inDim;
            double varSum = ComputeLayerNormVarSum(x, mu);
            double invStd = 1.0 / Math.Sqrt(varSum / inDim + LayerNormEps);
            ApplyLayerNormInPlace(x, mu, invStd, _lnWeight, _lnBias);

            if (!GemvAddBiasAndNormSq(_projWeight, _projBias, x, dstEmbedding.Slice(0, outDim), out double normSq))
                return false;
            if (!(normSq > 0) || !double.IsFinite(normSq))
                return false;

            float invNorm = (float)(1.0 / Math.Sqrt(normSq));
            if (!float.IsFinite(invNorm) || !(invNorm > 0f))
                return false;

            ScaleInPlace(dstEmbedding.Slice(0, outDim), invNorm);
            return true;
        }
        finally
        {
            if (rentedX is not null)
                ArrayPool<float>.Shared.Return(rentedX);
        }
    }

    /// <summary>
    /// Double-precision two-pass centered masked ASTP pooling over <paramref name="steps"/> 20ms frames,
    /// followed by <see cref="ProjectPooledStats"/>. Matches PyTorch <c>MaskedIncrementalASTP</c> 1:1.
    /// </summary>
    public bool PoolAndProject(ReadOnlySpan<float> h, ReadOnlySpan<float> w, int steps, ReadOnlySpan<float> mask, float uniformFloor, Span<float> dstEmbedding)
    {
        int dim = FrameDim;
        if (steps <= 0 || (long)steps * dim > h.Length || (long)steps * dim > w.Length || dstEmbedding.Length < OutDim)
            return false;
        if (!mask.IsEmpty && mask.Length < steps)
            return false;

        bool hasMask = !mask.IsEmpty;
        double mSum;
        if (hasMask)
        {
            mSum = 0;
            for (int t = 0; t < steps; t++)
                mSum += Math.Clamp(mask[t], 0.0, 1.0);
        }
        else
        {
            mSum = steps;
        }
        if (!(mSum > 1e-6))
            return false;

        double[]? rented = dim > 512 ? ArrayPool<double>.Shared.Rent(dim * 4) : null;
        try
        {
            // Reuse wMean buffer in-place for scale[d] = alpha / wMean[d], and varAcc for std[d].
            Span<double> wMeanOrScale = rented is not null ? rented.AsSpan(0, dim) : stackalloc double[dim];
            Span<double> uSum = rented is not null ? rented.AsSpan(dim, dim) : stackalloc double[dim];
            Span<double> mean = rented is not null ? rented.AsSpan(dim * 2, dim) : stackalloc double[dim];
            Span<double> varOrStd = rented is not null ? rented.AsSpan(dim * 3, dim) : stackalloc double[dim];

            wMeanOrScale.Clear();
            uSum.Clear();
            mean.Clear();
            varOrStd.Clear();

            double alpha = 1.0 - uniformFloor;
            double invMSum = 1.0 / mSum;
            ref float wRef = ref MemoryMarshal.GetReference(w);
            ref float hRef = ref MemoryMarshal.GetReference(h);

            // Pass 1: masked mean of attention weights w.
            if (!hasMask)
            {
                for (int t = 0; t < steps; t++)
                    AccumulateRowUnweighted(ref Unsafe.Add(ref wRef, t * dim), wMeanOrScale);
            }
            else
            {
                for (int t = 0; t < steps; t++)
                {
                    double mt = Math.Clamp(mask[t], 0.0, 1.0);
                    if (mt > 0)
                        AccumulateRowWeighted(ref Unsafe.Add(ref wRef, t * dim), mt, wMeanOrScale);
                }
            }

            // Precompute scale[d] = alpha / max(1e-6, wMean[d] / mSum) once to eliminate 2 * steps * dim divisions.
            for (int d = 0; d < dim; d++)
                wMeanOrScale[d] = alpha / Math.Max(1e-6, wMeanOrScale[d] * invMSum);

            // Pass 2: weighted sum and mean of frame embeddings h.
            if (!hasMask)
            {
                for (int t = 0; t < steps; t++)
                {
                    int off = t * dim;
                    AccumulateMeanUnmasked(ref Unsafe.Add(ref hRef, off), ref Unsafe.Add(ref wRef, off), wMeanOrScale, uniformFloor, uSum, mean);
                }
            }
            else
            {
                for (int t = 0; t < steps; t++)
                {
                    double mt = Math.Clamp(mask[t], 0.0, 1.0);
                    if (mt > 0)
                    {
                        int off = t * dim;
                        AccumulateMeanMasked(ref Unsafe.Add(ref hRef, off), ref Unsafe.Add(ref wRef, off), wMeanOrScale, uniformFloor, mt, uSum, mean);
                    }
                }
            }

            for (int d = 0; d < dim; d++)
            {
                double u = Math.Max(1e-6, uSum[d]);
                uSum[d] = u;
                mean[d] /= u;
            }

            // Pass 3: centered weighted variance avoids catastrophic cancellation in float32.
            if (!hasMask)
            {
                for (int t = 0; t < steps; t++)
                {
                    int off = t * dim;
                    AccumulateVarianceUnmasked(ref Unsafe.Add(ref hRef, off), ref Unsafe.Add(ref wRef, off), wMeanOrScale, uniformFloor, mean, varOrStd);
                }
            }
            else
            {
                for (int t = 0; t < steps; t++)
                {
                    double mt = Math.Clamp(mask[t], 0.0, 1.0);
                    if (mt > 0)
                    {
                        int off = t * dim;
                        AccumulateVarianceMasked(
                            ref Unsafe.Add(ref hRef, off),
                            ref Unsafe.Add(ref wRef, off),
                            wMeanOrScale,
                            uniformFloor,
                            mt,
                            mean,
                            varOrStd);
                    }
                }
            }

            for (int d = 0; d < dim; d++)
                varOrStd[d] = Math.Sqrt(Math.Max(0.0, varOrStd[d] / uSum[d]) + AstpVarEps);

            return ProjectPooledStats(mean, varOrStd, dstEmbedding);
        }
        finally
        {
            if (rented is not null)
                ArrayPool<double>.Shared.Return(rented);
        }
    }

    private static bool CopyAndSumStats(ReadOnlySpan<double> mean, ReadOnlySpan<double> std, Span<float> x, out double sum)
    {
        int frameDim = mean.Length;
        ref double mRef = ref MemoryMarshal.GetReference(mean);
        ref double sRef = ref MemoryMarshal.GetReference(std);
        ref float xRef = ref MemoryMarshal.GetReference(x);
        int i = 0;
        sum = 0;

        if (Avx512F.IsSupported && frameDim >= 8)
        {
            Vector512<long> expMask = Vector512.Create(DoubleExponentMask);
            Vector512<long> nonFinite = Vector512<long>.Zero;
            Vector512<double> vSum = Vector512<double>.Zero;
            for (; i + 8 <= frameDim; i += 8)
            {
                Vector512<double> vm = Vector512.LoadUnsafe(ref mRef, (nuint)i);
                Vector512<double> vs = Vector512.LoadUnsafe(ref sRef, (nuint)i);
                nonFinite |= Vector512.Equals(vm.AsInt64() & expMask, expMask);
                nonFinite |= Vector512.Equals(vs.AsInt64() & expMask, expMask);
                Vector256<float> mf = Avx512F.ConvertToVector256Single(vm);
                Vector256<float> sf = Avx512F.ConvertToVector256Single(vs);
                Vector256.StoreUnsafe(mf, ref xRef, (nuint)i);
                Vector256.StoreUnsafe(sf, ref xRef, (nuint)(frameDim + i));
                vSum += Avx512F.ConvertToVector512Double(mf) + Avx512F.ConvertToVector512Double(sf);
            }
            if (nonFinite != Vector512<long>.Zero)
                return false;
            sum = Vector512.Sum(vSum);
        }
        else if (Avx2.IsSupported && frameDim >= 4)
        {
            Vector256<long> expMask = Vector256.Create(DoubleExponentMask);
            Vector256<long> nonFinite = Vector256<long>.Zero;
            Vector256<double> vSum = Vector256<double>.Zero;
            for (; i + 4 <= frameDim; i += 4)
            {
                Vector256<double> vm = Vector256.LoadUnsafe(ref mRef, (nuint)i);
                Vector256<double> vs = Vector256.LoadUnsafe(ref sRef, (nuint)i);
                nonFinite |= Vector256.Equals(vm.AsInt64() & expMask, expMask);
                nonFinite |= Vector256.Equals(vs.AsInt64() & expMask, expMask);
                Vector128<float> mf = Avx.ConvertToVector128Single(vm);
                Vector128<float> sf = Avx.ConvertToVector128Single(vs);
                Vector128.StoreUnsafe(mf, ref xRef, (nuint)i);
                Vector128.StoreUnsafe(sf, ref xRef, (nuint)(frameDim + i));
                vSum += Avx.ConvertToVector256Double(mf) + Avx.ConvertToVector256Double(sf);
            }
            if (nonFinite != Vector256<long>.Zero)
                return false;
            sum = Vector256.Sum(vSum);
        }

        for (; i < frameDim; i++)
        {
            double mv = Unsafe.Add(ref mRef, i);
            double sv = Unsafe.Add(ref sRef, i);
            if (!double.IsFinite(mv) || !double.IsFinite(sv))
                return false;
            float mf = (float)mv;
            float sf = (float)sv;
            Unsafe.Add(ref xRef, i) = mf;
            Unsafe.Add(ref xRef, frameDim + i) = sf;
            sum += mf + sf;
        }
        return true;
    }

    private static double ComputeLayerNormVarSum(ReadOnlySpan<float> x, double mu)
    {
        int len = x.Length;
        ref float xRef = ref MemoryMarshal.GetReference(x);
        int i = 0;
        double varSum = 0;

        if (Avx512F.IsSupported && len >= 8)
        {
            Vector512<double> vMu = Vector512.Create(mu);
            Vector512<double> vAcc = Vector512<double>.Zero;
            for (; i + 8 <= len; i += 8)
            {
                Vector512<double> d = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref xRef, (nuint)i)) - vMu;
                vAcc = Avx512F.FusedMultiplyAdd(d, d, vAcc);
            }
            varSum = Vector512.Sum(vAcc);
        }
        else if (Avx2.IsSupported && Fma.IsSupported && len >= 4)
        {
            Vector256<double> vMu = Vector256.Create(mu);
            Vector256<double> vAcc = Vector256<double>.Zero;
            for (; i + 4 <= len; i += 4)
            {
                Vector256<double> d = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref xRef, (nuint)i)) - vMu;
                vAcc = Fma.MultiplyAdd(d, d, vAcc);
            }
            varSum = Vector256.Sum(vAcc);
        }

        for (; i < len; i++)
        {
            double diff = Unsafe.Add(ref xRef, i) - mu;
            varSum += diff * diff;
        }
        return varSum;
    }

    private static void ApplyLayerNormInPlace(Span<float> x, double mu, double invStd, float[] lnWeight, float[] lnBias)
    {
        int len = x.Length;
        ref float xRef = ref MemoryMarshal.GetReference(x);
        ref float wRef = ref MemoryMarshal.GetArrayDataReference(lnWeight);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(lnBias);
        int i = 0;

        if (Avx512F.IsSupported && Fma.IsSupported && len >= 8)
        {
            Vector512<double> vMu = Vector512.Create(mu);
            Vector512<double> vInvStd = Vector512.Create(invStd);
            for (; i + 8 <= len; i += 8)
            {
                Vector512<double> normD = (Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref xRef, (nuint)i)) - vMu) * vInvStd;
                Vector256<float> normF = Avx512F.ConvertToVector256Single(normD);
                Vector256<float> res = Fma.MultiplyAdd(normF, Vector256.LoadUnsafe(ref wRef, (nuint)i), Vector256.LoadUnsafe(ref bRef, (nuint)i));
                Vector256.StoreUnsafe(res, ref xRef, (nuint)i);
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported && len >= 4)
        {
            Vector256<double> vMu = Vector256.Create(mu);
            Vector256<double> vInvStd = Vector256.Create(invStd);
            for (; i + 4 <= len; i += 4)
            {
                Vector256<double> normD = (Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref xRef, (nuint)i)) - vMu) * vInvStd;
                Vector128<float> normF = Avx.ConvertToVector128Single(normD);
                Vector128<float> res = Fma.MultiplyAdd(normF, Vector128.LoadUnsafe(ref wRef, (nuint)i), Vector128.LoadUnsafe(ref bRef, (nuint)i));
                Vector128.StoreUnsafe(res, ref xRef, (nuint)i);
            }
        }

        for (; i < len; i++)
            Unsafe.Add(ref xRef, i) = (float)((Unsafe.Add(ref xRef, i) - mu) * invStd) * Unsafe.Add(ref wRef, i) + Unsafe.Add(ref bRef, i);
    }

    private static bool GemvAddBiasAndNormSq(float[] weight, float[] bias, ReadOnlySpan<float> x, Span<float> dst, out double normSq)
    {
        int outDim = dst.Length;
        int inDim = x.Length;
        ref float wRef = ref MemoryMarshal.GetArrayDataReference(weight);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(bias);
        ref float xRef = ref MemoryMarshal.GetReference(x);
        ref float dstRef = ref MemoryMarshal.GetReference(dst);
        normSq = 0;

        int o = 0;
        if (Avx512F.IsSupported && inDim >= 16)
        {
            for (; o + 4 <= outDim; o += 4)
            {
                ref float r0 = ref Unsafe.Add(ref wRef, (nint)(o + 0) * inDim);
                ref float r1 = ref Unsafe.Add(ref wRef, (nint)(o + 1) * inDim);
                ref float r2 = ref Unsafe.Add(ref wRef, (nint)(o + 2) * inDim);
                ref float r3 = ref Unsafe.Add(ref wRef, (nint)(o + 3) * inDim);

                Vector512<float> a0 = Vector512<float>.Zero, b0 = Vector512<float>.Zero;
                Vector512<float> a1 = Vector512<float>.Zero, b1 = Vector512<float>.Zero;
                Vector512<float> a2 = Vector512<float>.Zero, b2 = Vector512<float>.Zero;
                Vector512<float> a3 = Vector512<float>.Zero, b3 = Vector512<float>.Zero;
                int i = 0;
                for (; i + 32 <= inDim; i += 32)
                {
                    Vector512<float> vx0 = Vector512.LoadUnsafe(ref xRef, (nuint)i);
                    Vector512<float> vx1 = Vector512.LoadUnsafe(ref xRef, (nuint)(i + 16));
                    a0 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r0, (nuint)i), vx0, a0);
                    b0 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r0, (nuint)(i + 16)), vx1, b0);
                    a1 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r1, (nuint)i), vx0, a1);
                    b1 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r1, (nuint)(i + 16)), vx1, b1);
                    a2 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r2, (nuint)i), vx0, a2);
                    b2 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r2, (nuint)(i + 16)), vx1, b2);
                    a3 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r3, (nuint)i), vx0, a3);
                    b3 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r3, (nuint)(i + 16)), vx1, b3);
                }
                for (; i + 16 <= inDim; i += 16)
                {
                    Vector512<float> vx = Vector512.LoadUnsafe(ref xRef, (nuint)i);
                    a0 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r0, (nuint)i), vx, a0);
                    a1 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r1, (nuint)i), vx, a1);
                    a2 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r2, (nuint)i), vx, a2);
                    a3 = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref r3, (nuint)i), vx, a3);
                }

                float v0 = Vector512.Sum(a0 + b0) + Unsafe.Add(ref bRef, o + 0);
                float v1 = Vector512.Sum(a1 + b1) + Unsafe.Add(ref bRef, o + 1);
                float v2 = Vector512.Sum(a2 + b2) + Unsafe.Add(ref bRef, o + 2);
                float v3 = Vector512.Sum(a3 + b3) + Unsafe.Add(ref bRef, o + 3);
                for (; i < inDim; i++)
                {
                    float xi = Unsafe.Add(ref xRef, i);
                    v0 += Unsafe.Add(ref r0, i) * xi;
                    v1 += Unsafe.Add(ref r1, i) * xi;
                    v2 += Unsafe.Add(ref r2, i) * xi;
                    v3 += Unsafe.Add(ref r3, i) * xi;
                }

                if (!float.IsFinite(v0) || !float.IsFinite(v1) || !float.IsFinite(v2) || !float.IsFinite(v3))
                    return false;
                Unsafe.Add(ref dstRef, o + 0) = v0;
                Unsafe.Add(ref dstRef, o + 1) = v1;
                Unsafe.Add(ref dstRef, o + 2) = v2;
                Unsafe.Add(ref dstRef, o + 3) = v3;
                normSq += (double)v0 * v0 + (double)v1 * v1 + (double)v2 * v2 + (double)v3 * v3;
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported && inDim >= 8)
        {
            for (; o + 4 <= outDim; o += 4)
            {
                ref float r0 = ref Unsafe.Add(ref wRef, (nint)(o + 0) * inDim);
                ref float r1 = ref Unsafe.Add(ref wRef, (nint)(o + 1) * inDim);
                ref float r2 = ref Unsafe.Add(ref wRef, (nint)(o + 2) * inDim);
                ref float r3 = ref Unsafe.Add(ref wRef, (nint)(o + 3) * inDim);

                Vector256<float> a0 = Vector256<float>.Zero, b0 = Vector256<float>.Zero;
                Vector256<float> a1 = Vector256<float>.Zero, b1 = Vector256<float>.Zero;
                Vector256<float> a2 = Vector256<float>.Zero, b2 = Vector256<float>.Zero;
                Vector256<float> a3 = Vector256<float>.Zero, b3 = Vector256<float>.Zero;
                int i = 0;
                for (; i + 16 <= inDim; i += 16)
                {
                    Vector256<float> vx0 = Vector256.LoadUnsafe(ref xRef, (nuint)i);
                    Vector256<float> vx1 = Vector256.LoadUnsafe(ref xRef, (nuint)(i + 8));
                    a0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r0, (nuint)i), vx0, a0);
                    b0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r0, (nuint)(i + 8)), vx1, b0);
                    a1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r1, (nuint)i), vx0, a1);
                    b1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r1, (nuint)(i + 8)), vx1, b1);
                    a2 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r2, (nuint)i), vx0, a2);
                    b2 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r2, (nuint)(i + 8)), vx1, b2);
                    a3 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r3, (nuint)i), vx0, a3);
                    b3 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r3, (nuint)(i + 8)), vx1, b3);
                }
                for (; i + 8 <= inDim; i += 8)
                {
                    Vector256<float> vx = Vector256.LoadUnsafe(ref xRef, (nuint)i);
                    a0 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r0, (nuint)i), vx, a0);
                    a1 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r1, (nuint)i), vx, a1);
                    a2 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r2, (nuint)i), vx, a2);
                    a3 = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref r3, (nuint)i), vx, a3);
                }

                float v0 = Vector256.Sum(a0 + b0) + Unsafe.Add(ref bRef, o + 0);
                float v1 = Vector256.Sum(a1 + b1) + Unsafe.Add(ref bRef, o + 1);
                float v2 = Vector256.Sum(a2 + b2) + Unsafe.Add(ref bRef, o + 2);
                float v3 = Vector256.Sum(a3 + b3) + Unsafe.Add(ref bRef, o + 3);
                for (; i < inDim; i++)
                {
                    float xi = Unsafe.Add(ref xRef, i);
                    v0 += Unsafe.Add(ref r0, i) * xi;
                    v1 += Unsafe.Add(ref r1, i) * xi;
                    v2 += Unsafe.Add(ref r2, i) * xi;
                    v3 += Unsafe.Add(ref r3, i) * xi;
                }

                if (!float.IsFinite(v0) || !float.IsFinite(v1) || !float.IsFinite(v2) || !float.IsFinite(v3))
                    return false;
                Unsafe.Add(ref dstRef, o + 0) = v0;
                Unsafe.Add(ref dstRef, o + 1) = v1;
                Unsafe.Add(ref dstRef, o + 2) = v2;
                Unsafe.Add(ref dstRef, o + 3) = v3;
                normSq += (double)v0 * v0 + (double)v1 * v1 + (double)v2 * v2 + (double)v3 * v3;
            }
        }
        else if (Vector.IsHardwareAccelerated && inDim >= Vector<float>.Count)
        {
            int step = Vector<float>.Count;
            for (; o + 4 <= outDim; o += 4)
            {
                ref float r0 = ref Unsafe.Add(ref wRef, (nint)(o + 0) * inDim);
                ref float r1 = ref Unsafe.Add(ref wRef, (nint)(o + 1) * inDim);
                ref float r2 = ref Unsafe.Add(ref wRef, (nint)(o + 2) * inDim);
                ref float r3 = ref Unsafe.Add(ref wRef, (nint)(o + 3) * inDim);

                Vector<float> a0 = Vector<float>.Zero, a1 = Vector<float>.Zero, a2 = Vector<float>.Zero, a3 = Vector<float>.Zero;
                int i = 0;
                for (; i + step <= inDim; i += step)
                {
                    Vector<float> vx = Vector.LoadUnsafe(ref xRef, (nuint)i);
                    a0 += Vector.LoadUnsafe(ref r0, (nuint)i) * vx;
                    a1 += Vector.LoadUnsafe(ref r1, (nuint)i) * vx;
                    a2 += Vector.LoadUnsafe(ref r2, (nuint)i) * vx;
                    a3 += Vector.LoadUnsafe(ref r3, (nuint)i) * vx;
                }

                float v0 = Vector.Sum(a0) + Unsafe.Add(ref bRef, o + 0);
                float v1 = Vector.Sum(a1) + Unsafe.Add(ref bRef, o + 1);
                float v2 = Vector.Sum(a2) + Unsafe.Add(ref bRef, o + 2);
                float v3 = Vector.Sum(a3) + Unsafe.Add(ref bRef, o + 3);
                for (; i < inDim; i++)
                {
                    float xi = Unsafe.Add(ref xRef, i);
                    v0 += Unsafe.Add(ref r0, i) * xi;
                    v1 += Unsafe.Add(ref r1, i) * xi;
                    v2 += Unsafe.Add(ref r2, i) * xi;
                    v3 += Unsafe.Add(ref r3, i) * xi;
                }

                if (!float.IsFinite(v0) || !float.IsFinite(v1) || !float.IsFinite(v2) || !float.IsFinite(v3))
                    return false;
                Unsafe.Add(ref dstRef, o + 0) = v0;
                Unsafe.Add(ref dstRef, o + 1) = v1;
                Unsafe.Add(ref dstRef, o + 2) = v2;
                Unsafe.Add(ref dstRef, o + 3) = v3;
                normSq += (double)v0 * v0 + (double)v1 * v1 + (double)v2 * v2 + (double)v3 * v3;
            }
        }

        for (; o < outDim; o++)
        {
            float v = DotRow(ref Unsafe.Add(ref wRef, (nint)o * inDim), ref xRef, inDim) + Unsafe.Add(ref bRef, o);
            if (!float.IsFinite(v))
                return false;
            Unsafe.Add(ref dstRef, o) = v;
            normSq += (double)v * v;
        }
        return true;
    }

    private static float DotRow(ref float refA, ref float refB, int len)
    {
        float dot = 0f;
        int i = 0;
        if (Avx512F.IsSupported && len >= 16)
        {
            Vector512<float> acc = Vector512<float>.Zero;
            for (; i + 16 <= len; i += 16)
                acc = Avx512F.FusedMultiplyAdd(Vector512.LoadUnsafe(ref refA, (nuint)i), Vector512.LoadUnsafe(ref refB, (nuint)i), acc);
            dot = Vector512.Sum(acc);
        }
        else if (Avx2.IsSupported && Fma.IsSupported && len >= 8)
        {
            Vector256<float> acc = Vector256<float>.Zero;
            for (; i + 8 <= len; i += 8)
                acc = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref refA, (nuint)i), Vector256.LoadUnsafe(ref refB, (nuint)i), acc);
            dot = Vector256.Sum(acc);
        }
        else if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            Vector<float> acc = Vector<float>.Zero;
            int step = Vector<float>.Count;
            for (; i + step <= len; i += step)
                acc += Vector.LoadUnsafe(ref refA, (nuint)i) * Vector.LoadUnsafe(ref refB, (nuint)i);
            dot = Vector.Sum(acc);
        }

        for (; i < len; i++)
            dot += Unsafe.Add(ref refA, i) * Unsafe.Add(ref refB, i);
        return dot;
    }

    private static void ScaleInPlace(Span<float> dst, float scale)
    {
        int len = dst.Length;
        ref float dstRef = ref MemoryMarshal.GetReference(dst);
        int i = 0;
        if (Avx512F.IsSupported && len >= 16)
        {
            Vector512<float> vScale = Vector512.Create(scale);
            for (; i + 16 <= len; i += 16)
                Vector512.StoreUnsafe(Vector512.LoadUnsafe(ref dstRef, (nuint)i) * vScale, ref dstRef, (nuint)i);
        }
        else if (Avx2.IsSupported && len >= 8)
        {
            Vector256<float> vScale = Vector256.Create(scale);
            for (; i + 8 <= len; i += 8)
                Vector256.StoreUnsafe(Vector256.LoadUnsafe(ref dstRef, (nuint)i) * vScale, ref dstRef, (nuint)i);
        }
        else if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            Vector<float> vScale = new(scale);
            int step = Vector<float>.Count;
            for (; i + step <= len; i += step)
                Vector.StoreUnsafe(Vector.LoadUnsafe(ref dstRef, (nuint)i) * vScale, ref dstRef, (nuint)i);
        }

        for (; i < len; i++)
            Unsafe.Add(ref dstRef, i) *= scale;
    }

    private static void AccumulateRowUnweighted(ref float wtRef, Span<double> acc)
    {
        int dim = acc.Length;
        ref double accRef = ref MemoryMarshal.GetReference(acc);
        int d = 0;
        if (Avx512F.IsSupported && dim >= 8)
        {
            for (; d + 8 <= dim; d += 8)
            {
                Vector512<double> vw = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref wtRef, (nuint)d));
                Vector512.StoreUnsafe(Vector512.LoadUnsafe(ref accRef, (nuint)d) + vw, ref accRef, (nuint)d);
            }
        }
        else if (Avx2.IsSupported && dim >= 4)
        {
            for (; d + 4 <= dim; d += 4)
            {
                Vector256<double> vw = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref wtRef, (nuint)d));
                Vector256.StoreUnsafe(Vector256.LoadUnsafe(ref accRef, (nuint)d) + vw, ref accRef, (nuint)d);
            }
        }

        for (; d < dim; d++)
            Unsafe.Add(ref accRef, d) += Unsafe.Add(ref wtRef, d);
    }

    private static void AccumulateRowWeighted(ref float wtRef, double mt, Span<double> acc)
    {
        int dim = acc.Length;
        ref double accRef = ref MemoryMarshal.GetReference(acc);
        int d = 0;
        if (Avx512F.IsSupported && dim >= 8)
        {
            Vector512<double> vMt = Vector512.Create(mt);
            for (; d + 8 <= dim; d += 8)
            {
                Vector512<double> vw = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref wtRef, (nuint)d));
                Vector512.StoreUnsafe(Avx512F.FusedMultiplyAdd(vMt, vw, Vector512.LoadUnsafe(ref accRef, (nuint)d)), ref accRef, (nuint)d);
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported && dim >= 4)
        {
            Vector256<double> vMt = Vector256.Create(mt);
            for (; d + 4 <= dim; d += 4)
            {
                Vector256<double> vw = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref wtRef, (nuint)d));
                Vector256.StoreUnsafe(Fma.MultiplyAdd(vMt, vw, Vector256.LoadUnsafe(ref accRef, (nuint)d)), ref accRef, (nuint)d);
            }
        }

        for (; d < dim; d++)
            Unsafe.Add(ref accRef, d) += mt * Unsafe.Add(ref wtRef, d);
    }

    private static void AccumulateMeanUnmasked(
        ref float htRef,
        ref float wtRef,
        ReadOnlySpan<double> scale,
        double uniformFloor,
        Span<double> uSum,
        Span<double> mean)
    {
        int dim = scale.Length;
        ref double scaleRef = ref MemoryMarshal.GetReference(scale);
        ref double uSumRef = ref MemoryMarshal.GetReference(uSum);
        ref double meanRef = ref MemoryMarshal.GetReference(mean);
        int d = 0;
        if (Avx512F.IsSupported && dim >= 8)
        {
            Vector512<double> vFloor = Vector512.Create(uniformFloor);
            for (; d + 8 <= dim; d += 8)
            {
                Vector512<double> vw = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref wtRef, (nuint)d));
                Vector512<double> vh = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref htRef, (nuint)d));
                Vector512<double> vu = Avx512F.FusedMultiplyAdd(vw, Vector512.LoadUnsafe(ref scaleRef, (nuint)d), vFloor);
                Vector512.StoreUnsafe(Vector512.LoadUnsafe(ref uSumRef, (nuint)d) + vu, ref uSumRef, (nuint)d);
                Vector512.StoreUnsafe(Avx512F.FusedMultiplyAdd(vu, vh, Vector512.LoadUnsafe(ref meanRef, (nuint)d)), ref meanRef, (nuint)d);
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported && dim >= 4)
        {
            Vector256<double> vFloor = Vector256.Create(uniformFloor);
            for (; d + 4 <= dim; d += 4)
            {
                Vector256<double> vw = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref wtRef, (nuint)d));
                Vector256<double> vh = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref htRef, (nuint)d));
                Vector256<double> vu = Fma.MultiplyAdd(vw, Vector256.LoadUnsafe(ref scaleRef, (nuint)d), vFloor);
                Vector256.StoreUnsafe(Vector256.LoadUnsafe(ref uSumRef, (nuint)d) + vu, ref uSumRef, (nuint)d);
                Vector256.StoreUnsafe(Fma.MultiplyAdd(vu, vh, Vector256.LoadUnsafe(ref meanRef, (nuint)d)), ref meanRef, (nuint)d);
            }
        }

        for (; d < dim; d++)
        {
            double u = Unsafe.Add(ref wtRef, d) * Unsafe.Add(ref scaleRef, d) + uniformFloor;
            Unsafe.Add(ref uSumRef, d) += u;
            Unsafe.Add(ref meanRef, d) += u * Unsafe.Add(ref htRef, d);
        }
    }

    private static void AccumulateMeanMasked(
        ref float htRef,
        ref float wtRef,
        ReadOnlySpan<double> scale,
        double uniformFloor,
        double mt,
        Span<double> uSum,
        Span<double> mean)
    {
        int dim = scale.Length;
        ref double scaleRef = ref MemoryMarshal.GetReference(scale);
        ref double uSumRef = ref MemoryMarshal.GetReference(uSum);
        ref double meanRef = ref MemoryMarshal.GetReference(mean);
        int d = 0;
        if (Avx512F.IsSupported && dim >= 8)
        {
            Vector512<double> vFloor = Vector512.Create(uniformFloor);
            Vector512<double> vMt = Vector512.Create(mt);
            for (; d + 8 <= dim; d += 8)
            {
                Vector512<double> vw = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref wtRef, (nuint)d));
                Vector512<double> vh = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref htRef, (nuint)d));
                Vector512<double> vu = vMt * Avx512F.FusedMultiplyAdd(vw, Vector512.LoadUnsafe(ref scaleRef, (nuint)d), vFloor);
                Vector512.StoreUnsafe(Vector512.LoadUnsafe(ref uSumRef, (nuint)d) + vu, ref uSumRef, (nuint)d);
                Vector512.StoreUnsafe(Avx512F.FusedMultiplyAdd(vu, vh, Vector512.LoadUnsafe(ref meanRef, (nuint)d)), ref meanRef, (nuint)d);
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported && dim >= 4)
        {
            Vector256<double> vFloor = Vector256.Create(uniformFloor);
            Vector256<double> vMt = Vector256.Create(mt);
            for (; d + 4 <= dim; d += 4)
            {
                Vector256<double> vw = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref wtRef, (nuint)d));
                Vector256<double> vh = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref htRef, (nuint)d));
                Vector256<double> vu = vMt * Fma.MultiplyAdd(vw, Vector256.LoadUnsafe(ref scaleRef, (nuint)d), vFloor);
                Vector256.StoreUnsafe(Vector256.LoadUnsafe(ref uSumRef, (nuint)d) + vu, ref uSumRef, (nuint)d);
                Vector256.StoreUnsafe(Fma.MultiplyAdd(vu, vh, Vector256.LoadUnsafe(ref meanRef, (nuint)d)), ref meanRef, (nuint)d);
            }
        }

        for (; d < dim; d++)
        {
            double u = mt * (Unsafe.Add(ref wtRef, d) * Unsafe.Add(ref scaleRef, d) + uniformFloor);
            Unsafe.Add(ref uSumRef, d) += u;
            Unsafe.Add(ref meanRef, d) += u * Unsafe.Add(ref htRef, d);
        }
    }

    private static void AccumulateVarianceUnmasked(
        ref float htRef,
        ref float wtRef,
        ReadOnlySpan<double> scale,
        double uniformFloor,
        ReadOnlySpan<double> mean,
        Span<double> varAcc)
    {
        int dim = scale.Length;
        ref double scaleRef = ref MemoryMarshal.GetReference(scale);
        ref double meanRef = ref MemoryMarshal.GetReference(mean);
        ref double varRef = ref MemoryMarshal.GetReference(varAcc);
        int d = 0;
        if (Avx512F.IsSupported && dim >= 8)
        {
            Vector512<double> vFloor = Vector512.Create(uniformFloor);
            for (; d + 8 <= dim; d += 8)
            {
                Vector512<double> vw = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref wtRef, (nuint)d));
                Vector512<double> vh = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref htRef, (nuint)d));
                Vector512<double> vu = Avx512F.FusedMultiplyAdd(vw, Vector512.LoadUnsafe(ref scaleRef, (nuint)d), vFloor);
                Vector512<double> diff = vh - Vector512.LoadUnsafe(ref meanRef, (nuint)d);
                Vector512.StoreUnsafe(Avx512F.FusedMultiplyAdd(vu, diff * diff, Vector512.LoadUnsafe(ref varRef, (nuint)d)), ref varRef, (nuint)d);
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported && dim >= 4)
        {
            Vector256<double> vFloor = Vector256.Create(uniformFloor);
            for (; d + 4 <= dim; d += 4)
            {
                Vector256<double> vw = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref wtRef, (nuint)d));
                Vector256<double> vh = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref htRef, (nuint)d));
                Vector256<double> vu = Fma.MultiplyAdd(vw, Vector256.LoadUnsafe(ref scaleRef, (nuint)d), vFloor);
                Vector256<double> diff = vh - Vector256.LoadUnsafe(ref meanRef, (nuint)d);
                Vector256.StoreUnsafe(Fma.MultiplyAdd(vu, diff * diff, Vector256.LoadUnsafe(ref varRef, (nuint)d)), ref varRef, (nuint)d);
            }
        }

        for (; d < dim; d++)
        {
            double u = Unsafe.Add(ref wtRef, d) * Unsafe.Add(ref scaleRef, d) + uniformFloor;
            double diff = Unsafe.Add(ref htRef, d) - Unsafe.Add(ref meanRef, d);
            Unsafe.Add(ref varRef, d) += u * diff * diff;
        }
    }

    private static void AccumulateVarianceMasked(
        ref float htRef,
        ref float wtRef,
        ReadOnlySpan<double> scale,
        double uniformFloor,
        double mt,
        ReadOnlySpan<double> mean,
        Span<double> varAcc)
    {
        int dim = scale.Length;
        ref double scaleRef = ref MemoryMarshal.GetReference(scale);
        ref double meanRef = ref MemoryMarshal.GetReference(mean);
        ref double varRef = ref MemoryMarshal.GetReference(varAcc);
        int d = 0;
        if (Avx512F.IsSupported && dim >= 8)
        {
            Vector512<double> vFloor = Vector512.Create(uniformFloor);
            Vector512<double> vMt = Vector512.Create(mt);
            for (; d + 8 <= dim; d += 8)
            {
                Vector512<double> vw = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref wtRef, (nuint)d));
                Vector512<double> vh = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref htRef, (nuint)d));
                Vector512<double> vu = vMt * Avx512F.FusedMultiplyAdd(vw, Vector512.LoadUnsafe(ref scaleRef, (nuint)d), vFloor);
                Vector512<double> diff = vh - Vector512.LoadUnsafe(ref meanRef, (nuint)d);
                Vector512.StoreUnsafe(Avx512F.FusedMultiplyAdd(vu, diff * diff, Vector512.LoadUnsafe(ref varRef, (nuint)d)), ref varRef, (nuint)d);
            }
        }
        else if (Avx2.IsSupported && Fma.IsSupported && dim >= 4)
        {
            Vector256<double> vFloor = Vector256.Create(uniformFloor);
            Vector256<double> vMt = Vector256.Create(mt);
            for (; d + 4 <= dim; d += 4)
            {
                Vector256<double> vw = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref wtRef, (nuint)d));
                Vector256<double> vh = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref htRef, (nuint)d));
                Vector256<double> vu = vMt * Fma.MultiplyAdd(vw, Vector256.LoadUnsafe(ref scaleRef, (nuint)d), vFloor);
                Vector256<double> diff = vh - Vector256.LoadUnsafe(ref meanRef, (nuint)d);
                Vector256.StoreUnsafe(Fma.MultiplyAdd(vu, diff * diff, Vector256.LoadUnsafe(ref varRef, (nuint)d)), ref varRef, (nuint)d);
            }
        }

        for (; d < dim; d++)
        {
            double u = mt * (Unsafe.Add(ref wtRef, d) * Unsafe.Add(ref scaleRef, d) + uniformFloor);
            double diff = Unsafe.Add(ref htRef, d) - Unsafe.Add(ref meanRef, d);
            Unsafe.Add(ref varRef, d) += u * diff * diff;
        }
    }

    private static float[] ReadFiniteFloats(ReadOnlySpan<byte> span, ref int pos, int count, string path, string name)
    {
        var arr = new float[count];
        int byteLen = checked(count * sizeof(float));
        if (BitConverter.IsLittleEndian)
        {
            ReadOnlySpan<float> src = MemoryMarshal.Cast<byte, float>(span.Slice(pos, byteLen));
            src.CopyTo(arr);
            pos += byteLen;

            if (!AreAllFinite(arr))
            {
                for (int i = 0; i < count; i++)
                {
                    if (!float.IsFinite(arr[i]))
                        throw new InvalidDataException($"Streaming speaker head binary '{path}' contains non-finite value in '{name}' at [{i}].");
                }
            }
            return arr;
        }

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

    private static bool AreAllFinite(float[] arr)
    {
        int len = arr.Length;
        ref float r = ref MemoryMarshal.GetArrayDataReference(arr);
        int i = 0;
        if (Avx512F.IsSupported && len >= 16)
        {
            Vector512<int> expMask = Vector512.Create(FloatExponentMask);
            Vector512<int> nonFinite = Vector512<int>.Zero;
            for (; i + 16 <= len; i += 16)
                nonFinite |= Vector512.Equals(Vector512.LoadUnsafe(ref r, (nuint)i).AsInt32() & expMask, expMask);
            if (nonFinite != Vector512<int>.Zero)
                return false;
        }
        else if (Avx2.IsSupported && len >= 8)
        {
            Vector256<int> expMask = Vector256.Create(FloatExponentMask);
            Vector256<int> nonFinite = Vector256<int>.Zero;
            for (; i + 8 <= len; i += 8)
                nonFinite |= Vector256.Equals(Vector256.LoadUnsafe(ref r, (nuint)i).AsInt32() & expMask, expMask);
            if (nonFinite != Vector256<int>.Zero)
                return false;
        }

        for (; i < len; i++)
        {
            if (!float.IsFinite(Unsafe.Add(ref r, i)))
                return false;
        }
        return true;
    }
}
