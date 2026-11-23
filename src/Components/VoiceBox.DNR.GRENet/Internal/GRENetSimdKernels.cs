using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.Arm;
using System.Runtime.Intrinsics.X86;

namespace VoiceBox.DNR.GRENet.Internal;

/// <summary>
/// Hardware-accelerated FP32 SIMD kernels for the native GRE-Net CPU runner.
/// Supports AVX-512, AVX2+FMA, ARM64 NEON, and a portable scalar fallback.
/// All transcendentals (exp, sigmoid, SiLU, tanh) achieve ~1-2 ULP FP32 accuracy.
/// </summary>
internal static unsafe class GRENetSimdKernels
{
    public const int TimeAttnKStride = 100; // exact 100 slots (24 * 100 * 4 = 9600 bytes = 150 cache lines, 64B aligned)
    private const int FreqAttnKStride = 112; // stack-local L1 buffer padded to 7 AVX-512 vectors for 101 freq slots

    public static int GemmPanelWidth => Avx512F.IsSupported ? 32 : 16;

    public static bool UseAvx512 => Avx512F.IsSupported;

    public static bool UseAvx2Fma => Avx2.IsSupported && Fma.IsSupported;

    public static bool UseArm64Neon => AdvSimd.Arm64.IsSupported;

    /// <summary>
    /// Packs row-major matrix B [K, N] (or transposed [N, K] when <paramref name="sourceTransposed"/> is true)
    /// into contiguous [ceil(N/panelN), K, panelN] micro-kernel panels.
    /// </summary>
    public static int GetPackedLength(int k, int n)
    {
        int panel = GemmPanelWidth;
        int fullPanels = n / panel;
        int rem = n - fullPanels * panel;
        int totalCols = fullPanels * panel + (rem == 0 ? 0 : rem <= 16 ? 16 : 32);
        return k * totalCols;
    }

    public static void PackB(ReadOnlySpan<float> src, int k, int n, bool sourceTransposed, Span<float> dst)
    {
        int panel = GemmPanelWidth;
        int dstOffset = 0;
        int col = 0;
        while (col < n)
        {
            int rem = n - col;
            int blockN = rem >= panel ? panel : rem <= 16 ? 16 : 32;
            int validCols = Math.Min(blockN, rem);
            for (int r = 0; r < k; r++)
            {
                int rowDst = dstOffset + r * blockN;
                for (int j = 0; j < validCols; j++)
                {
                    int c = col + j;
                    dst[rowDst + j] = sourceTransposed ? src[c * k + r] : src[r * n + c];
                }

                for (int j = validCols; j < blockN; j++)
                {
                    dst[rowDst + j] = 0f;
                }
            }

            dstOffset += k * blockN;
            col += blockN;
        }
    }

    /// <summary>
    /// Computes C[rowStart..rowEnd, 0..N] = A[rowStart..rowEnd, 0..K] * packedB[K, N] (+ bias) (+ existing C if accumulate).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Gemm(
        float* a, int aStride, float* packedB, float* bias, float* c, int cStride,
        int rowStart, int rowEnd, int k, int n, bool accumulate)
    {
        if (rowStart >= rowEnd)
        {
            return;
        }

        if (UseAvx512)
        {
            GemmAvx512(a, aStride, packedB, bias, c, cStride, rowStart, rowEnd, k, n, accumulate);
        }
        else if (UseAvx2Fma)
        {
            GemmAvx2(a, aStride, packedB, bias, c, cStride, rowStart, rowEnd, k, n, accumulate);
        }
        else if (UseArm64Neon)
        {
            GemmArm64(a, aStride, packedB, bias, c, cStride, rowStart, rowEnd, k, n, accumulate);
        }
        else
        {
            GemmScalar(a, aStride, packedB, bias, c, cStride, rowStart, rowEnd, k, n, accumulate);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemmAvx512(
        float* a, int aStride, float* packedB, float* bias, float* c, int cStride,
        int rowStart, int rowEnd, int k, int n, bool accumulate)
    {
        float* bp = packedB;
        int col = 0;
        while (col + 32 <= n)
        {
            Vector512<float> bInit0 = bias is not null ? Vector512.Load(bias + col) : Vector512<float>.Zero;
            Vector512<float> bInit1 = bias is not null ? Vector512.Load(bias + col + 16) : Vector512<float>.Zero;
            int i = rowStart;
            for (; i + 8 <= rowEnd; i += 8)
            {
                float* c0 = c + (i + 0) * cStride + col;
                float* c1 = c + (i + 1) * cStride + col;
                float* c2 = c + (i + 2) * cStride + col;
                float* c3 = c + (i + 3) * cStride + col;
                float* c4 = c + (i + 4) * cStride + col;
                float* c5 = c + (i + 5) * cStride + col;
                float* c6 = c + (i + 6) * cStride + col;
                float* c7 = c + (i + 7) * cStride + col;

                Vector512<float> r00, r01, r10, r11, r20, r21, r30, r31, r40, r41, r50, r51, r60, r61, r70, r71;
                if (accumulate)
                {
                    r00 = Vector512.Load(c0) + bInit0; r01 = Vector512.Load(c0 + 16) + bInit1;
                    r10 = Vector512.Load(c1) + bInit0; r11 = Vector512.Load(c1 + 16) + bInit1;
                    r20 = Vector512.Load(c2) + bInit0; r21 = Vector512.Load(c2 + 16) + bInit1;
                    r30 = Vector512.Load(c3) + bInit0; r31 = Vector512.Load(c3 + 16) + bInit1;
                    r40 = Vector512.Load(c4) + bInit0; r41 = Vector512.Load(c4 + 16) + bInit1;
                    r50 = Vector512.Load(c5) + bInit0; r51 = Vector512.Load(c5 + 16) + bInit1;
                    r60 = Vector512.Load(c6) + bInit0; r61 = Vector512.Load(c6 + 16) + bInit1;
                    r70 = Vector512.Load(c7) + bInit0; r71 = Vector512.Load(c7 + 16) + bInit1;
                }
                else
                {
                    r00 = bInit0; r01 = bInit1;
                    r10 = bInit0; r11 = bInit1;
                    r20 = bInit0; r21 = bInit1;
                    r30 = bInit0; r31 = bInit1;
                    r40 = bInit0; r41 = bInit1;
                    r50 = bInit0; r51 = bInit1;
                    r60 = bInit0; r61 = bInit1;
                    r70 = bInit0; r71 = bInit1;
                }

                float* a0 = a + (i + 0) * aStride;
                float* a1 = a + (i + 1) * aStride;
                float* a2 = a + (i + 2) * aStride;
                float* a3 = a + (i + 3) * aStride;
                float* a4 = a + (i + 4) * aStride;
                float* a5 = a + (i + 5) * aStride;
                float* a6 = a + (i + 6) * aStride;
                float* a7 = a + (i + 7) * aStride;
                float* pb = bp;
                int p = 0;
                for (; p + 2 <= k; p += 2)
                {
                    Vector512<float> b0 = Vector512.Load(pb);
                    Vector512<float> b1 = Vector512.Load(pb + 16);
                    Vector512<float> av0 = Vector512.Create(a0[p]);
                    r00 = Avx512F.FusedMultiplyAdd(av0, b0, r00); r01 = Avx512F.FusedMultiplyAdd(av0, b1, r01);
                    Vector512<float> av1 = Vector512.Create(a1[p]);
                    r10 = Avx512F.FusedMultiplyAdd(av1, b0, r10); r11 = Avx512F.FusedMultiplyAdd(av1, b1, r11);
                    Vector512<float> av2 = Vector512.Create(a2[p]);
                    r20 = Avx512F.FusedMultiplyAdd(av2, b0, r20); r21 = Avx512F.FusedMultiplyAdd(av2, b1, r21);
                    Vector512<float> av3 = Vector512.Create(a3[p]);
                    r30 = Avx512F.FusedMultiplyAdd(av3, b0, r30); r31 = Avx512F.FusedMultiplyAdd(av3, b1, r31);
                    Vector512<float> av4 = Vector512.Create(a4[p]);
                    r40 = Avx512F.FusedMultiplyAdd(av4, b0, r40); r41 = Avx512F.FusedMultiplyAdd(av4, b1, r41);
                    Vector512<float> av5 = Vector512.Create(a5[p]);
                    r50 = Avx512F.FusedMultiplyAdd(av5, b0, r50); r51 = Avx512F.FusedMultiplyAdd(av5, b1, r51);
                    Vector512<float> av6 = Vector512.Create(a6[p]);
                    r60 = Avx512F.FusedMultiplyAdd(av6, b0, r60); r61 = Avx512F.FusedMultiplyAdd(av6, b1, r61);
                    Vector512<float> av7 = Vector512.Create(a7[p]);
                    r70 = Avx512F.FusedMultiplyAdd(av7, b0, r70); r71 = Avx512F.FusedMultiplyAdd(av7, b1, r71);

                    b0 = Vector512.Load(pb + 32);
                    b1 = Vector512.Load(pb + 48);
                    av0 = Vector512.Create(a0[p + 1]);
                    r00 = Avx512F.FusedMultiplyAdd(av0, b0, r00); r01 = Avx512F.FusedMultiplyAdd(av0, b1, r01);
                    av1 = Vector512.Create(a1[p + 1]);
                    r10 = Avx512F.FusedMultiplyAdd(av1, b0, r10); r11 = Avx512F.FusedMultiplyAdd(av1, b1, r11);
                    av2 = Vector512.Create(a2[p + 1]);
                    r20 = Avx512F.FusedMultiplyAdd(av2, b0, r20); r21 = Avx512F.FusedMultiplyAdd(av2, b1, r21);
                    av3 = Vector512.Create(a3[p + 1]);
                    r30 = Avx512F.FusedMultiplyAdd(av3, b0, r30); r31 = Avx512F.FusedMultiplyAdd(av3, b1, r31);
                    av4 = Vector512.Create(a4[p + 1]);
                    r40 = Avx512F.FusedMultiplyAdd(av4, b0, r40); r41 = Avx512F.FusedMultiplyAdd(av4, b1, r41);
                    av5 = Vector512.Create(a5[p + 1]);
                    r50 = Avx512F.FusedMultiplyAdd(av5, b0, r50); r51 = Avx512F.FusedMultiplyAdd(av5, b1, r51);
                    av6 = Vector512.Create(a6[p + 1]);
                    r60 = Avx512F.FusedMultiplyAdd(av6, b0, r60); r61 = Avx512F.FusedMultiplyAdd(av6, b1, r61);
                    av7 = Vector512.Create(a7[p + 1]);
                    r70 = Avx512F.FusedMultiplyAdd(av7, b0, r70); r71 = Avx512F.FusedMultiplyAdd(av7, b1, r71);
                    pb += 64;
                }

                for (; p < k; p++)
                {
                    Vector512<float> b0 = Vector512.Load(pb);
                    Vector512<float> b1 = Vector512.Load(pb + 16);
                    Vector512<float> av0 = Vector512.Create(a0[p]);
                    r00 = Avx512F.FusedMultiplyAdd(av0, b0, r00); r01 = Avx512F.FusedMultiplyAdd(av0, b1, r01);
                    Vector512<float> av1 = Vector512.Create(a1[p]);
                    r10 = Avx512F.FusedMultiplyAdd(av1, b0, r10); r11 = Avx512F.FusedMultiplyAdd(av1, b1, r11);
                    Vector512<float> av2 = Vector512.Create(a2[p]);
                    r20 = Avx512F.FusedMultiplyAdd(av2, b0, r20); r21 = Avx512F.FusedMultiplyAdd(av2, b1, r21);
                    Vector512<float> av3 = Vector512.Create(a3[p]);
                    r30 = Avx512F.FusedMultiplyAdd(av3, b0, r30); r31 = Avx512F.FusedMultiplyAdd(av3, b1, r31);
                    Vector512<float> av4 = Vector512.Create(a4[p]);
                    r40 = Avx512F.FusedMultiplyAdd(av4, b0, r40); r41 = Avx512F.FusedMultiplyAdd(av4, b1, r41);
                    Vector512<float> av5 = Vector512.Create(a5[p]);
                    r50 = Avx512F.FusedMultiplyAdd(av5, b0, r50); r51 = Avx512F.FusedMultiplyAdd(av5, b1, r51);
                    Vector512<float> av6 = Vector512.Create(a6[p]);
                    r60 = Avx512F.FusedMultiplyAdd(av6, b0, r60); r61 = Avx512F.FusedMultiplyAdd(av6, b1, r61);
                    Vector512<float> av7 = Vector512.Create(a7[p]);
                    r70 = Avx512F.FusedMultiplyAdd(av7, b0, r70); r71 = Avx512F.FusedMultiplyAdd(av7, b1, r71);
                    pb += 32;
                }

                r00.Store(c0); r01.Store(c0 + 16);
                r10.Store(c1); r11.Store(c1 + 16);
                r20.Store(c2); r21.Store(c2 + 16);
                r30.Store(c3); r31.Store(c3 + 16);
                r40.Store(c4); r41.Store(c4 + 16);
                r50.Store(c5); r51.Store(c5 + 16);
                r60.Store(c6); r61.Store(c6 + 16);
                r70.Store(c7); r71.Store(c7 + 16);
            }

            // 4-row epilogue (critical for 101-row and sliced multi-threaded GEMMs).
            if (i + 4 <= rowEnd)
            {
                float* c0 = c + (i + 0) * cStride + col;
                float* c1 = c + (i + 1) * cStride + col;
                float* c2 = c + (i + 2) * cStride + col;
                float* c3 = c + (i + 3) * cStride + col;
                Vector512<float> r00 = accumulate ? Vector512.Load(c0) + bInit0 : bInit0;
                Vector512<float> r01 = accumulate ? Vector512.Load(c0 + 16) + bInit1 : bInit1;
                Vector512<float> r10 = accumulate ? Vector512.Load(c1) + bInit0 : bInit0;
                Vector512<float> r11 = accumulate ? Vector512.Load(c1 + 16) + bInit1 : bInit1;
                Vector512<float> r20 = accumulate ? Vector512.Load(c2) + bInit0 : bInit0;
                Vector512<float> r21 = accumulate ? Vector512.Load(c2 + 16) + bInit1 : bInit1;
                Vector512<float> r30 = accumulate ? Vector512.Load(c3) + bInit0 : bInit0;
                Vector512<float> r31 = accumulate ? Vector512.Load(c3 + 16) + bInit1 : bInit1;
                float* a0 = a + (i + 0) * aStride;
                float* a1 = a + (i + 1) * aStride;
                float* a2 = a + (i + 2) * aStride;
                float* a3 = a + (i + 3) * aStride;
                float* pb = bp;
                for (int p = 0; p < k; p++)
                {
                    Vector512<float> b0 = Vector512.Load(pb);
                    Vector512<float> b1 = Vector512.Load(pb + 16);
                    Vector512<float> av0 = Vector512.Create(a0[p]);
                    r00 = Avx512F.FusedMultiplyAdd(av0, b0, r00); r01 = Avx512F.FusedMultiplyAdd(av0, b1, r01);
                    Vector512<float> av1 = Vector512.Create(a1[p]);
                    r10 = Avx512F.FusedMultiplyAdd(av1, b0, r10); r11 = Avx512F.FusedMultiplyAdd(av1, b1, r11);
                    Vector512<float> av2 = Vector512.Create(a2[p]);
                    r20 = Avx512F.FusedMultiplyAdd(av2, b0, r20); r21 = Avx512F.FusedMultiplyAdd(av2, b1, r21);
                    Vector512<float> av3 = Vector512.Create(a3[p]);
                    r30 = Avx512F.FusedMultiplyAdd(av3, b0, r30); r31 = Avx512F.FusedMultiplyAdd(av3, b1, r31);
                    pb += 32;
                }

                r00.Store(c0); r01.Store(c0 + 16);
                r10.Store(c1); r11.Store(c1 + 16);
                r20.Store(c2); r21.Store(c2 + 16);
                r30.Store(c3); r31.Store(c3 + 16);
                i += 4;
            }

            if (i + 2 <= rowEnd)
            {
                float* c0 = c + (i + 0) * cStride + col;
                float* c1 = c + (i + 1) * cStride + col;
                Vector512<float> r00 = accumulate ? Vector512.Load(c0) + bInit0 : bInit0;
                Vector512<float> r01 = accumulate ? Vector512.Load(c0 + 16) + bInit1 : bInit1;
                Vector512<float> r10 = accumulate ? Vector512.Load(c1) + bInit0 : bInit0;
                Vector512<float> r11 = accumulate ? Vector512.Load(c1 + 16) + bInit1 : bInit1;
                float* a0 = a + (i + 0) * aStride;
                float* a1 = a + (i + 1) * aStride;
                float* pb = bp;
                for (int p = 0; p < k; p++)
                {
                    Vector512<float> b0 = Vector512.Load(pb);
                    Vector512<float> b1 = Vector512.Load(pb + 16);
                    Vector512<float> av0 = Vector512.Create(a0[p]);
                    r00 = Avx512F.FusedMultiplyAdd(av0, b0, r00); r01 = Avx512F.FusedMultiplyAdd(av0, b1, r01);
                    Vector512<float> av1 = Vector512.Create(a1[p]);
                    r10 = Avx512F.FusedMultiplyAdd(av1, b0, r10); r11 = Avx512F.FusedMultiplyAdd(av1, b1, r11);
                    pb += 32;
                }

                r00.Store(c0); r01.Store(c0 + 16);
                r10.Store(c1); r11.Store(c1 + 16);
                i += 2;
            }

            if (i < rowEnd)
            {
                float* ci = c + i * cStride + col;
                Vector512<float> r0 = accumulate ? Vector512.Load(ci) + bInit0 : bInit0;
                Vector512<float> r1 = accumulate ? Vector512.Load(ci + 16) + bInit1 : bInit1;
                float* ai = a + i * aStride;
                float* pb = bp;
                for (int p = 0; p < k; p++)
                {
                    Vector512<float> av = Vector512.Create(ai[p]);
                    r0 = Avx512F.FusedMultiplyAdd(av, Vector512.Load(pb), r0);
                    r1 = Avx512F.FusedMultiplyAdd(av, Vector512.Load(pb + 16), r1);
                    pb += 32;
                }

                r0.Store(ci);
                r1.Store(ci + 16);
            }

            bp += k * 32;
            col += 32;
        }

        if (col < n)
        {
            int rem = n - col;
            if (rem == 16)
            {
                Vector512<float> bInit = bias is not null ? Vector512.Load(bias + col) : Vector512<float>.Zero;
                int i = rowStart;
                for (; i + 8 <= rowEnd; i += 8)
                {
                    float* c0 = c + (i + 0) * cStride + col;
                    float* c1 = c + (i + 1) * cStride + col;
                    float* c2 = c + (i + 2) * cStride + col;
                    float* c3 = c + (i + 3) * cStride + col;
                    float* c4 = c + (i + 4) * cStride + col;
                    float* c5 = c + (i + 5) * cStride + col;
                    float* c6 = c + (i + 6) * cStride + col;
                    float* c7 = c + (i + 7) * cStride + col;

                    Vector512<float> r0 = accumulate ? Vector512.Load(c0) + bInit : bInit;
                    Vector512<float> r1 = accumulate ? Vector512.Load(c1) + bInit : bInit;
                    Vector512<float> r2 = accumulate ? Vector512.Load(c2) + bInit : bInit;
                    Vector512<float> r3 = accumulate ? Vector512.Load(c3) + bInit : bInit;
                    Vector512<float> r4 = accumulate ? Vector512.Load(c4) + bInit : bInit;
                    Vector512<float> r5 = accumulate ? Vector512.Load(c5) + bInit : bInit;
                    Vector512<float> r6 = accumulate ? Vector512.Load(c6) + bInit : bInit;
                    Vector512<float> r7 = accumulate ? Vector512.Load(c7) + bInit : bInit;

                    float* a0 = a + (i + 0) * aStride;
                    float* a1 = a + (i + 1) * aStride;
                    float* a2 = a + (i + 2) * aStride;
                    float* a3 = a + (i + 3) * aStride;
                    float* a4 = a + (i + 4) * aStride;
                    float* a5 = a + (i + 5) * aStride;
                    float* a6 = a + (i + 6) * aStride;
                    float* a7 = a + (i + 7) * aStride;
                    float* pb = bp;
                    for (int p = 0; p < k; p++)
                    {
                        Vector512<float> b0 = Vector512.Load(pb);
                        r0 = Avx512F.FusedMultiplyAdd(Vector512.Create(a0[p]), b0, r0);
                        r1 = Avx512F.FusedMultiplyAdd(Vector512.Create(a1[p]), b0, r1);
                        r2 = Avx512F.FusedMultiplyAdd(Vector512.Create(a2[p]), b0, r2);
                        r3 = Avx512F.FusedMultiplyAdd(Vector512.Create(a3[p]), b0, r3);
                        r4 = Avx512F.FusedMultiplyAdd(Vector512.Create(a4[p]), b0, r4);
                        r5 = Avx512F.FusedMultiplyAdd(Vector512.Create(a5[p]), b0, r5);
                        r6 = Avx512F.FusedMultiplyAdd(Vector512.Create(a6[p]), b0, r6);
                        r7 = Avx512F.FusedMultiplyAdd(Vector512.Create(a7[p]), b0, r7);
                        pb += 16;
                    }

                    r0.Store(c0); r1.Store(c1); r2.Store(c2); r3.Store(c3);
                    r4.Store(c4); r5.Store(c5); r6.Store(c6); r7.Store(c7);
                }

                if (i + 4 <= rowEnd)
                {
                    float* c0 = c + (i + 0) * cStride + col;
                    float* c1 = c + (i + 1) * cStride + col;
                    float* c2 = c + (i + 2) * cStride + col;
                    float* c3 = c + (i + 3) * cStride + col;
                    Vector512<float> r0 = accumulate ? Vector512.Load(c0) + bInit : bInit;
                    Vector512<float> r1 = accumulate ? Vector512.Load(c1) + bInit : bInit;
                    Vector512<float> r2 = accumulate ? Vector512.Load(c2) + bInit : bInit;
                    Vector512<float> r3 = accumulate ? Vector512.Load(c3) + bInit : bInit;
                    float* a0 = a + (i + 0) * aStride;
                    float* a1 = a + (i + 1) * aStride;
                    float* a2 = a + (i + 2) * aStride;
                    float* a3 = a + (i + 3) * aStride;
                    float* pb = bp;
                    for (int p = 0; p < k; p++)
                    {
                        Vector512<float> b0 = Vector512.Load(pb);
                        r0 = Avx512F.FusedMultiplyAdd(Vector512.Create(a0[p]), b0, r0);
                        r1 = Avx512F.FusedMultiplyAdd(Vector512.Create(a1[p]), b0, r1);
                        r2 = Avx512F.FusedMultiplyAdd(Vector512.Create(a2[p]), b0, r2);
                        r3 = Avx512F.FusedMultiplyAdd(Vector512.Create(a3[p]), b0, r3);
                        pb += 16;
                    }

                    r0.Store(c0); r1.Store(c1); r2.Store(c2); r3.Store(c3);
                    i += 4;
                }

                for (; i < rowEnd; i++)
                {
                    float* ci = c + i * cStride + col;
                    Vector512<float> r0 = accumulate ? Vector512.Load(ci) + bInit : bInit;
                    float* ai = a + i * aStride;
                    float* pb = bp;
                    for (int p = 0; p < k; p++)
                    {
                        r0 = Avx512F.FusedMultiplyAdd(Vector512.Create(ai[p]), Vector512.Load(pb), r0);
                        pb += 16;
                    }

                    r0.Store(ci);
                }
            }
            else
            {
                int blockN = rem <= 16 ? 16 : 32;
                GemmTailScalar(a, aStride, bp, blockN, bias, c, cStride, rowStart, rowEnd, k, col, rem, accumulate);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemmAvx2(
        float* a, int aStride, float* packedB, float* bias, float* c, int cStride,
        int rowStart, int rowEnd, int k, int n, bool accumulate)
    {
        float* bp = packedB;
        int col = 0;
        while (col + 16 <= n)
        {
            Vector256<float> bInit0 = bias is not null ? Vector256.Load(bias + col) : Vector256<float>.Zero;
            Vector256<float> bInit1 = bias is not null ? Vector256.Load(bias + col + 8) : Vector256<float>.Zero;
            int i = rowStart;
            for (; i + 6 <= rowEnd; i += 6)
            {
                float* c0 = c + (i + 0) * cStride + col;
                float* c1 = c + (i + 1) * cStride + col;
                float* c2 = c + (i + 2) * cStride + col;
                float* c3 = c + (i + 3) * cStride + col;
                float* c4 = c + (i + 4) * cStride + col;
                float* c5 = c + (i + 5) * cStride + col;

                Vector256<float> r00, r01, r10, r11, r20, r21, r30, r31, r40, r41, r50, r51;
                if (accumulate)
                {
                    r00 = Vector256.Load(c0) + bInit0; r01 = Vector256.Load(c0 + 8) + bInit1;
                    r10 = Vector256.Load(c1) + bInit0; r11 = Vector256.Load(c1 + 8) + bInit1;
                    r20 = Vector256.Load(c2) + bInit0; r21 = Vector256.Load(c2 + 8) + bInit1;
                    r30 = Vector256.Load(c3) + bInit0; r31 = Vector256.Load(c3 + 8) + bInit1;
                    r40 = Vector256.Load(c4) + bInit0; r41 = Vector256.Load(c4 + 8) + bInit1;
                    r50 = Vector256.Load(c5) + bInit0; r51 = Vector256.Load(c5 + 8) + bInit1;
                }
                else
                {
                    r00 = bInit0; r01 = bInit1;
                    r10 = bInit0; r11 = bInit1;
                    r20 = bInit0; r21 = bInit1;
                    r30 = bInit0; r31 = bInit1;
                    r40 = bInit0; r41 = bInit1;
                    r50 = bInit0; r51 = bInit1;
                }

                float* a0 = a + (i + 0) * aStride;
                float* a1 = a + (i + 1) * aStride;
                float* a2 = a + (i + 2) * aStride;
                float* a3 = a + (i + 3) * aStride;
                float* a4 = a + (i + 4) * aStride;
                float* a5 = a + (i + 5) * aStride;
                float* pb = bp;
                for (int p = 0; p < k; p++)
                {
                    Vector256<float> b0 = Vector256.Load(pb);
                    Vector256<float> b1 = Vector256.Load(pb + 8);
                    Vector256<float> av0 = Vector256.Create(a0[p]);
                    r00 = Fma.MultiplyAdd(av0, b0, r00); r01 = Fma.MultiplyAdd(av0, b1, r01);
                    Vector256<float> av1 = Vector256.Create(a1[p]);
                    r10 = Fma.MultiplyAdd(av1, b0, r10); r11 = Fma.MultiplyAdd(av1, b1, r11);
                    Vector256<float> av2 = Vector256.Create(a2[p]);
                    r20 = Fma.MultiplyAdd(av2, b0, r20); r21 = Fma.MultiplyAdd(av2, b1, r21);
                    Vector256<float> av3 = Vector256.Create(a3[p]);
                    r30 = Fma.MultiplyAdd(av3, b0, r30); r31 = Fma.MultiplyAdd(av3, b1, r31);
                    Vector256<float> av4 = Vector256.Create(a4[p]);
                    r40 = Fma.MultiplyAdd(av4, b0, r40); r41 = Fma.MultiplyAdd(av4, b1, r41);
                    Vector256<float> av5 = Vector256.Create(a5[p]);
                    r50 = Fma.MultiplyAdd(av5, b0, r50); r51 = Fma.MultiplyAdd(av5, b1, r51);
                    pb += 16;
                }

                r00.Store(c0); r01.Store(c0 + 8);
                r10.Store(c1); r11.Store(c1 + 8);
                r20.Store(c2); r21.Store(c2 + 8);
                r30.Store(c3); r31.Store(c3 + 8);
                r40.Store(c4); r41.Store(c4 + 8);
                r50.Store(c5); r51.Store(c5 + 8);
            }

            if (i + 3 <= rowEnd)
            {
                float* c0 = c + (i + 0) * cStride + col;
                float* c1 = c + (i + 1) * cStride + col;
                float* c2 = c + (i + 2) * cStride + col;
                Vector256<float> r00 = accumulate ? Vector256.Load(c0) + bInit0 : bInit0;
                Vector256<float> r01 = accumulate ? Vector256.Load(c0 + 8) + bInit1 : bInit1;
                Vector256<float> r10 = accumulate ? Vector256.Load(c1) + bInit0 : bInit0;
                Vector256<float> r11 = accumulate ? Vector256.Load(c1 + 8) + bInit1 : bInit1;
                Vector256<float> r20 = accumulate ? Vector256.Load(c2) + bInit0 : bInit0;
                Vector256<float> r21 = accumulate ? Vector256.Load(c2 + 8) + bInit1 : bInit1;
                float* a0 = a + (i + 0) * aStride;
                float* a1 = a + (i + 1) * aStride;
                float* a2 = a + (i + 2) * aStride;
                float* pb = bp;
                for (int p = 0; p < k; p++)
                {
                    Vector256<float> b0 = Vector256.Load(pb);
                    Vector256<float> b1 = Vector256.Load(pb + 8);
                    Vector256<float> av0 = Vector256.Create(a0[p]);
                    r00 = Fma.MultiplyAdd(av0, b0, r00); r01 = Fma.MultiplyAdd(av0, b1, r01);
                    Vector256<float> av1 = Vector256.Create(a1[p]);
                    r10 = Fma.MultiplyAdd(av1, b0, r10); r11 = Fma.MultiplyAdd(av1, b1, r11);
                    Vector256<float> av2 = Vector256.Create(a2[p]);
                    r20 = Fma.MultiplyAdd(av2, b0, r20); r21 = Fma.MultiplyAdd(av2, b1, r21);
                    pb += 16;
                }

                r00.Store(c0); r01.Store(c0 + 8);
                r10.Store(c1); r11.Store(c1 + 8);
                r20.Store(c2); r21.Store(c2 + 8);
                i += 3;
            }

            for (; i < rowEnd; i++)
            {
                float* ci = c + i * cStride + col;
                Vector256<float> r0 = accumulate ? Vector256.Load(ci) + bInit0 : bInit0;
                Vector256<float> r1 = accumulate ? Vector256.Load(ci + 8) + bInit1 : bInit1;
                float* ai = a + i * aStride;
                float* pb = bp;
                for (int p = 0; p < k; p++)
                {
                    Vector256<float> av = Vector256.Create(ai[p]);
                    r0 = Fma.MultiplyAdd(av, Vector256.Load(pb), r0);
                    r1 = Fma.MultiplyAdd(av, Vector256.Load(pb + 8), r1);
                    pb += 16;
                }

                r0.Store(ci);
                r1.Store(ci + 8);
            }

            bp += k * 16;
            col += 16;
        }

        if (col < n)
        {
            GemmTailScalar(a, aStride, bp, 16, bias, c, cStride, rowStart, rowEnd, k, col, n - col, accumulate);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemmArm64(
        float* a, int aStride, float* packedB, float* bias, float* c, int cStride,
        int rowStart, int rowEnd, int k, int n, bool accumulate)
    {
        float* bp = packedB;
        int col = 0;
        while (col + 16 <= n)
        {
            Vector128<float> bInit0 = bias is not null ? Vector128.Load(bias + col) : Vector128<float>.Zero;
            Vector128<float> bInit1 = bias is not null ? Vector128.Load(bias + col + 4) : Vector128<float>.Zero;
            Vector128<float> bInit2 = bias is not null ? Vector128.Load(bias + col + 8) : Vector128<float>.Zero;
            Vector128<float> bInit3 = bias is not null ? Vector128.Load(bias + col + 12) : Vector128<float>.Zero;
            int i = rowStart;
            for (; i + 4 <= rowEnd; i += 4)
            {
                float* c0 = c + (i + 0) * cStride + col;
                float* c1 = c + (i + 1) * cStride + col;
                float* c2 = c + (i + 2) * cStride + col;
                float* c3 = c + (i + 3) * cStride + col;

                Vector128<float> r00, r01, r02, r03, r10, r11, r12, r13, r20, r21, r22, r23, r30, r31, r32, r33;
                if (accumulate)
                {
                    r00 = Vector128.Load(c0) + bInit0; r01 = Vector128.Load(c0 + 4) + bInit1;
                    r02 = Vector128.Load(c0 + 8) + bInit2; r03 = Vector128.Load(c0 + 12) + bInit3;
                    r10 = Vector128.Load(c1) + bInit0; r11 = Vector128.Load(c1 + 4) + bInit1;
                    r12 = Vector128.Load(c1 + 8) + bInit2; r13 = Vector128.Load(c1 + 12) + bInit3;
                    r20 = Vector128.Load(c2) + bInit0; r21 = Vector128.Load(c2 + 4) + bInit1;
                    r22 = Vector128.Load(c2 + 8) + bInit2; r23 = Vector128.Load(c2 + 12) + bInit3;
                    r30 = Vector128.Load(c3) + bInit0; r31 = Vector128.Load(c3 + 4) + bInit1;
                    r32 = Vector128.Load(c3 + 8) + bInit2; r33 = Vector128.Load(c3 + 12) + bInit3;
                }
                else
                {
                    r00 = bInit0; r01 = bInit1; r02 = bInit2; r03 = bInit3;
                    r10 = bInit0; r11 = bInit1; r12 = bInit2; r13 = bInit3;
                    r20 = bInit0; r21 = bInit1; r22 = bInit2; r23 = bInit3;
                    r30 = bInit0; r31 = bInit1; r32 = bInit2; r33 = bInit3;
                }

                float* a0 = a + (i + 0) * aStride;
                float* a1 = a + (i + 1) * aStride;
                float* a2 = a + (i + 2) * aStride;
                float* a3 = a + (i + 3) * aStride;
                float* pb = bp;
                for (int p = 0; p < k; p++)
                {
                    Vector128<float> b0 = Vector128.Load(pb);
                    Vector128<float> b1 = Vector128.Load(pb + 4);
                    Vector128<float> b2 = Vector128.Load(pb + 8);
                    Vector128<float> b3 = Vector128.Load(pb + 12);
                    Vector128<float> av0 = Vector128.Create(a0[p]);
                    r00 = AdvSimd.FusedMultiplyAdd(r00, av0, b0); r01 = AdvSimd.FusedMultiplyAdd(r01, av0, b1);
                    r02 = AdvSimd.FusedMultiplyAdd(r02, av0, b2); r03 = AdvSimd.FusedMultiplyAdd(r03, av0, b3);
                    Vector128<float> av1 = Vector128.Create(a1[p]);
                    r10 = AdvSimd.FusedMultiplyAdd(r10, av1, b0); r11 = AdvSimd.FusedMultiplyAdd(r11, av1, b1);
                    r12 = AdvSimd.FusedMultiplyAdd(r12, av1, b2); r13 = AdvSimd.FusedMultiplyAdd(r13, av1, b3);
                    Vector128<float> av2 = Vector128.Create(a2[p]);
                    r20 = AdvSimd.FusedMultiplyAdd(r20, av2, b0); r21 = AdvSimd.FusedMultiplyAdd(r21, av2, b1);
                    r22 = AdvSimd.FusedMultiplyAdd(r22, av2, b2); r23 = AdvSimd.FusedMultiplyAdd(r23, av2, b3);
                    Vector128<float> av3 = Vector128.Create(a3[p]);
                    r30 = AdvSimd.FusedMultiplyAdd(r30, av3, b0); r31 = AdvSimd.FusedMultiplyAdd(r31, av3, b1);
                    r32 = AdvSimd.FusedMultiplyAdd(r32, av3, b2); r33 = AdvSimd.FusedMultiplyAdd(r33, av3, b3);
                    pb += 16;
                }

                r00.Store(c0); r01.Store(c0 + 4); r02.Store(c0 + 8); r03.Store(c0 + 12);
                r10.Store(c1); r11.Store(c1 + 4); r12.Store(c1 + 8); r13.Store(c1 + 12);
                r20.Store(c2); r21.Store(c2 + 4); r22.Store(c2 + 8); r23.Store(c2 + 12);
                r30.Store(c3); r31.Store(c3 + 4); r32.Store(c3 + 8); r33.Store(c3 + 12);
            }

            for (; i < rowEnd; i++)
            {
                float* ci = c + i * cStride + col;
                Vector128<float> r0 = accumulate ? Vector128.Load(ci) + bInit0 : bInit0;
                Vector128<float> r1 = accumulate ? Vector128.Load(ci + 4) + bInit1 : bInit1;
                Vector128<float> r2 = accumulate ? Vector128.Load(ci + 8) + bInit2 : bInit2;
                Vector128<float> r3 = accumulate ? Vector128.Load(ci + 12) + bInit3 : bInit3;
                float* ai = a + i * aStride;
                float* pb = bp;
                for (int p = 0; p < k; p++)
                {
                    Vector128<float> av = Vector128.Create(ai[p]);
                    r0 = AdvSimd.FusedMultiplyAdd(r0, av, Vector128.Load(pb));
                    r1 = AdvSimd.FusedMultiplyAdd(r1, av, Vector128.Load(pb + 4));
                    r2 = AdvSimd.FusedMultiplyAdd(r2, av, Vector128.Load(pb + 8));
                    r3 = AdvSimd.FusedMultiplyAdd(r3, av, Vector128.Load(pb + 12));
                    pb += 16;
                }

                r0.Store(ci); r1.Store(ci + 4); r2.Store(ci + 8); r3.Store(ci + 12);
            }

            bp += k * 16;
            col += 16;
        }

        if (col < n)
        {
            GemmTailScalar(a, aStride, bp, 16, bias, c, cStride, rowStart, rowEnd, k, col, n - col, accumulate);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void GemmScalar(
        float* a, int aStride, float* packedB, float* bias, float* c, int cStride,
        int rowStart, int rowEnd, int k, int n, bool accumulate)
    {
        int panel = GemmPanelWidth;
        float* bp = packedB;
        int col = 0;
        while (col < n)
        {
            int rem = n - col;
            int blockN = rem >= panel ? panel : rem <= 16 ? 16 : 32;
            int valid = Math.Min(blockN, rem);
            GemmTailScalar(a, aStride, bp, blockN, bias, c, cStride, rowStart, rowEnd, k, col, valid, accumulate);
            bp += k * blockN;
            col += blockN;
        }
    }

    private static void GemmTailScalar(
        float* a, int aStride, float* bp, int blockN, float* bias, float* c, int cStride,
        int rowStart, int rowEnd, int k, int col, int valid, bool accumulate)
    {
        for (int i = rowStart; i < rowEnd; i++)
        {
            float* ci = c + i * cStride + col;
            if (!accumulate)
            {
                for (int j = 0; j < valid; j++)
                {
                    ci[j] = bias is not null ? bias[col + j] : 0f;
                }
            }
            else if (bias is not null)
            {
                for (int j = 0; j < valid; j++)
                {
                    ci[j] += bias[col + j];
                }
            }

            float* ai = a + i * aStride;
            for (int p = 0; p < k; p++)
            {
                float av = ai[p];
                float* pb = bp + p * blockN;
                for (int j = 0; j < valid; j++)
                {
                    ci[j] = MathF.FusedMultiplyAdd(av, pb[j], ci[j]);
                }
            }
        }
    }

    // ── Exact-grade (~1 ULP) vectorized exp, reciprocal, sigmoid, SiLU, tanh ─────────────────────────────

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector512<float> Reciprocal512(Vector512<float> d)
    {
        // vrcp14ps gives 14-bit accuracy; one Newton-Raphson FMA step yields 28-bit (< 0.5 ULP FP32) at FMA throughput.
        Vector512<float> y = Avx512F.Reciprocal14(d);
        return y * Avx512F.FusedMultiplyAddNegated(d, y, Vector512.Create(2.0f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Exp512(Vector512<float> x)
    {
        x = Vector512.Max(Vector512.Create(-85.0f), Vector512.Min(Vector512.Create(85.0f), x));
        Vector512<float> fx = Avx512F.RoundScale(x * Vector512.Create(1.44269504088896341f), 0x08);
        Vector512<float> r = Avx512F.FusedMultiplyAddNegated(fx, Vector512.Create(0.693359375f), x);
        r = Avx512F.FusedMultiplyAddNegated(fx, Vector512.Create(-2.12194440e-4f), r);
        Vector512<float> p = Vector512.Create(1.38888889e-3f);
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(8.33333333e-3f));
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(4.16666667e-2f));
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(1.66666667e-1f));
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(0.5f));
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(1.0f));
        p = Avx512F.FusedMultiplyAdd(p, r, Vector512.Create(1.0f));
        Vector512<int> n = Avx512F.ConvertToVector512Int32(fx) + Vector512.Create(127);
        Vector512<float> pow2n = Avx512F.ShiftLeftLogical(n, 23).AsSingle();
        return p * pow2n;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Sigmoid512(Vector512<float> x) => Reciprocal512(Vector512.Create(1.0f) + Exp512(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Silu512(Vector512<float> x) => x * Reciprocal512(Vector512.Create(1.0f) + Exp512(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector512<float> Tanh512(Vector512<float> x)
    {
        Vector512<float> signMask = Vector512.Create(-0.0f);
        Vector512<float> sign = x & signMask;
        Vector512<float> ax = Vector512.AndNot(x, signMask);
        Vector512<float> one = Vector512.Create(1.0f);
        Vector512<float> em = Exp512(Vector512.Create(-2.0f) * ax);
        Vector512<float> res = (one - em) * Reciprocal512(one + em);
        return res | sign;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Exp256(Vector256<float> x)
    {
        x = Vector256.Max(Vector256.Create(-85.0f), Vector256.Min(Vector256.Create(85.0f), x));
        Vector256<float> fx = Avx.RoundToNearestInteger(x * Vector256.Create(1.44269504088896341f));
        Vector256<float> r = Fma.MultiplyAddNegated(fx, Vector256.Create(0.693359375f), x);
        r = Fma.MultiplyAddNegated(fx, Vector256.Create(-2.12194440e-4f), r);
        Vector256<float> p = Vector256.Create(1.38888889e-3f);
        p = Fma.MultiplyAdd(p, r, Vector256.Create(8.33333333e-3f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(4.16666667e-2f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1.66666667e-1f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(0.5f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1.0f));
        p = Fma.MultiplyAdd(p, r, Vector256.Create(1.0f));
        Vector256<int> n = Avx.ConvertToVector256Int32(fx) + Vector256.Create(127);
        Vector256<float> pow2n = Avx2.ShiftLeftLogical(n, 23).AsSingle();
        return p * pow2n;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<float> Reciprocal256(Vector256<float> d)
    {
        // vrcpps gives 12-bit accuracy; one Newton-Raphson FMA step yields 24-bit (~1 ULP FP32) without vdivps stalls.
        Vector256<float> y = Avx.Reciprocal(d);
        return y * Fma.MultiplyAddNegated(d, y, Vector256.Create(2.0f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Sigmoid256(Vector256<float> x) => Reciprocal256(Vector256.Create(1.0f) + Exp256(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Silu256(Vector256<float> x) => x * Reciprocal256(Vector256.Create(1.0f) + Exp256(-x));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Tanh256(Vector256<float> x)
    {
        Vector256<float> signMask = Vector256.Create(-0.0f);
        Vector256<float> sign = x & signMask;
        Vector256<float> ax = Vector256.AndNot(x, signMask);
        Vector256<float> one = Vector256.Create(1.0f);
        Vector256<float> em = Exp256(Vector256.Create(-2.0f) * ax);
        Vector256<float> res = (one - em) * Reciprocal256(one + em);
        return res | sign;
    }

    /// <summary>
    /// Executes one direction (forward or reverse) of a 96-hidden Frequency BiGRU over 101 steps,
    /// fusing LeakyReLU(0.01) directly into the written output while keeping the recurrent hidden
    /// state untouched. Gate layout is ONNX order [z(0..95), r(96..191), n(192..287)].
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void BiGruDirection96Leaky(float* ih, int ihStride, float* rMat, float* bHhN, float* output, int outStride, bool reverse)
    {
        if (UseAvx512)
        {
            BiGruDirection96Avx512(ih, ihStride, rMat, bHhN, output, outStride, reverse);
        }
        else if (UseAvx2Fma)
        {
            BiGruDirection96Avx2(ih, ihStride, rMat, bHhN, output, outStride, reverse);
        }
        else
        {
            BiGruDirection96Scalar(ih, ihStride, rMat, bHhN, output, outStride, reverse);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BiGruDirection96Avx512(float* ih, int ihStride, float* rMat, float* bHhN, float* output, int outStride, bool reverse)
    {
        const int seqLen = 101;
        int t = reverse ? seqLen - 1 : 0;
        int step = reverse ? -1 : 1;
        Vector512<float> zero = Vector512<float>.Zero;
        Vector512<float> leakyAlpha = Vector512.Create(0.01f);

        Vector512<float> bhn0 = Vector512.Load(bHhN + 0);
        Vector512<float> bhn1 = Vector512.Load(bHhN + 16);
        Vector512<float> bhn2 = Vector512.Load(bHhN + 32);
        Vector512<float> bhn3 = Vector512.Load(bHhN + 48);
        Vector512<float> bhn4 = Vector512.Load(bHhN + 64);
        Vector512<float> bhn5 = Vector512.Load(bHhN + 80);

        // Step 0: h_prev == 0, so hh_z = 0, hh_r = 0, hh_n = b_hh_n.
        Vector512<float> h0, h1, h2, h3, h4, h5;
        {
            float* ihRow = ih + t * ihStride;
            float* outRow = output + t * outStride;
            Vector512<float> one = Vector512.Create(1.0f);
            Vector512<float> z0 = Sigmoid512(Vector512.Load(ihRow + 0));
            Vector512<float> z1 = Sigmoid512(Vector512.Load(ihRow + 16));
            Vector512<float> z2 = Sigmoid512(Vector512.Load(ihRow + 32));
            Vector512<float> z3 = Sigmoid512(Vector512.Load(ihRow + 48));
            Vector512<float> z4 = Sigmoid512(Vector512.Load(ihRow + 64));
            Vector512<float> z5 = Sigmoid512(Vector512.Load(ihRow + 80));

            Vector512<float> r0 = Sigmoid512(Vector512.Load(ihRow + 96));
            Vector512<float> r1 = Sigmoid512(Vector512.Load(ihRow + 112));
            Vector512<float> r2 = Sigmoid512(Vector512.Load(ihRow + 128));
            Vector512<float> r3 = Sigmoid512(Vector512.Load(ihRow + 144));
            Vector512<float> r4 = Sigmoid512(Vector512.Load(ihRow + 160));
            Vector512<float> r5 = Sigmoid512(Vector512.Load(ihRow + 176));

            h0 = (one - z0) * Tanh512(Avx512F.FusedMultiplyAdd(r0, bhn0, Vector512.Load(ihRow + 192)));
            h1 = (one - z1) * Tanh512(Avx512F.FusedMultiplyAdd(r1, bhn1, Vector512.Load(ihRow + 208)));
            h2 = (one - z2) * Tanh512(Avx512F.FusedMultiplyAdd(r2, bhn2, Vector512.Load(ihRow + 224)));
            h3 = (one - z3) * Tanh512(Avx512F.FusedMultiplyAdd(r3, bhn3, Vector512.Load(ihRow + 240)));
            h4 = (one - z4) * Tanh512(Avx512F.FusedMultiplyAdd(r4, bhn4, Vector512.Load(ihRow + 256)));
            h5 = (one - z5) * Tanh512(Avx512F.FusedMultiplyAdd(r5, bhn5, Vector512.Load(ihRow + 272)));

            Vector512.ConditionalSelect(Vector512.GreaterThan(h0, zero), h0, h0 * leakyAlpha).Store(outRow + 0);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h1, zero), h1, h1 * leakyAlpha).Store(outRow + 16);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h2, zero), h2, h2 * leakyAlpha).Store(outRow + 32);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h3, zero), h3, h3 * leakyAlpha).Store(outRow + 48);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h4, zero), h4, h4 * leakyAlpha).Store(outRow + 64);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h5, zero), h5, h5 * leakyAlpha).Store(outRow + 80);
            t += step;
        }

        float* hBuf = stackalloc float[96];

        for (int idx = 1; idx < seqLen; idx++, t += step)
        {
            h0.Store(hBuf + 0); h1.Store(hBuf + 16); h2.Store(hBuf + 32);
            h3.Store(hBuf + 48); h4.Store(hBuf + 64); h5.Store(hBuf + 80);

            float* ihRow = ih + t * ihStride;
            Vector512<float> c00 = Vector512.Load(ihRow + 0);
            Vector512<float> c01 = Vector512.Load(ihRow + 16);
            Vector512<float> c02 = Vector512.Load(ihRow + 32);
            Vector512<float> c03 = Vector512.Load(ihRow + 48);
            Vector512<float> c04 = Vector512.Load(ihRow + 64);
            Vector512<float> c05 = Vector512.Load(ihRow + 80);
            Vector512<float> c06 = Vector512.Load(ihRow + 96);
            Vector512<float> c07 = Vector512.Load(ihRow + 112);
            Vector512<float> c08 = Vector512.Load(ihRow + 128);
            Vector512<float> c09 = Vector512.Load(ihRow + 144);
            Vector512<float> c10 = Vector512.Load(ihRow + 160);
            Vector512<float> c11 = Vector512.Load(ihRow + 176);
            Vector512<float> c12 = bhn0;
            Vector512<float> c13 = bhn1;
            Vector512<float> c14 = bhn2;
            Vector512<float> c15 = bhn3;
            Vector512<float> c16 = bhn4;
            Vector512<float> c17 = bhn5;

            float* rp = rMat;
            for (int k = 0; k < 96; k++)
            {
                Vector512<float> hk = Vector512.Create(hBuf[k]);
                c00 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 0), c00);
                c01 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 16), c01);
                c02 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 32), c02);
                c03 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 48), c03);
                c04 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 64), c04);
                c05 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 80), c05);
                c06 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 96), c06);
                c07 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 112), c07);
                c08 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 128), c08);
                c09 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 144), c09);
                c10 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 160), c10);
                c11 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 176), c11);
                c12 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 192), c12);
                c13 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 208), c13);
                c14 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 224), c14);
                c15 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 240), c15);
                c16 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 256), c16);
                c17 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 272), c17);
                rp += 288;
            }

            Vector512<float> z0 = Sigmoid512(c00);
            Vector512<float> z1 = Sigmoid512(c01);
            Vector512<float> z2 = Sigmoid512(c02);
            Vector512<float> z3 = Sigmoid512(c03);
            Vector512<float> z4 = Sigmoid512(c04);
            Vector512<float> z5 = Sigmoid512(c05);

            Vector512<float> r0 = Sigmoid512(c06);
            Vector512<float> r1 = Sigmoid512(c07);
            Vector512<float> r2 = Sigmoid512(c08);
            Vector512<float> r3 = Sigmoid512(c09);
            Vector512<float> r4 = Sigmoid512(c10);
            Vector512<float> r5 = Sigmoid512(c11);

            Vector512<float> n0 = Tanh512(Avx512F.FusedMultiplyAdd(r0, c12, Vector512.Load(ihRow + 192)));
            Vector512<float> n1 = Tanh512(Avx512F.FusedMultiplyAdd(r1, c13, Vector512.Load(ihRow + 208)));
            Vector512<float> n2 = Tanh512(Avx512F.FusedMultiplyAdd(r2, c14, Vector512.Load(ihRow + 224)));
            Vector512<float> n3 = Tanh512(Avx512F.FusedMultiplyAdd(r3, c15, Vector512.Load(ihRow + 240)));
            Vector512<float> n4 = Tanh512(Avx512F.FusedMultiplyAdd(r4, c16, Vector512.Load(ihRow + 256)));
            Vector512<float> n5 = Tanh512(Avx512F.FusedMultiplyAdd(r5, c17, Vector512.Load(ihRow + 272)));

            h0 = Avx512F.FusedMultiplyAdd(z0, h0 - n0, n0);
            h1 = Avx512F.FusedMultiplyAdd(z1, h1 - n1, n1);
            h2 = Avx512F.FusedMultiplyAdd(z2, h2 - n2, n2);
            h3 = Avx512F.FusedMultiplyAdd(z3, h3 - n3, n3);
            h4 = Avx512F.FusedMultiplyAdd(z4, h4 - n4, n4);
            h5 = Avx512F.FusedMultiplyAdd(z5, h5 - n5, n5);

            float* outRow = output + t * outStride;
            Vector512.ConditionalSelect(Vector512.GreaterThan(h0, zero), h0, h0 * leakyAlpha).Store(outRow + 0);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h1, zero), h1, h1 * leakyAlpha).Store(outRow + 16);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h2, zero), h2, h2 * leakyAlpha).Store(outRow + 32);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h3, zero), h3, h3 * leakyAlpha).Store(outRow + 48);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h4, zero), h4, h4 * leakyAlpha).Store(outRow + 64);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h5, zero), h5, h5 * leakyAlpha).Store(outRow + 80);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BiGruDirection96Avx2(float* ih, int ihStride, float* rMat, float* bHhN, float* output, int outStride, bool reverse)
    {
        const int seqLen = 101;
        int t = reverse ? seqLen - 1 : 0;
        int step = reverse ? -1 : 1;
        Vector256<float> zero = Vector256<float>.Zero;
        Vector256<float> leakyAlpha = Vector256.Create(0.01f);

        float* hBuf = stackalloc float[96];
        float* zBuf = stackalloc float[96];
        float* rBuf = stackalloc float[96];
        float* nBuf = stackalloc float[96];

        {
            float* ihRow = ih + t * ihStride;
            float* outRow = output + t * outStride;
            Vector256<float> one = Vector256.Create(1.0f);
            for (int j = 0; j < 96; j += 8)
            {
                Vector256<float> z = Sigmoid256(Vector256.Load(ihRow + j));
                Vector256<float> r = Sigmoid256(Vector256.Load(ihRow + 96 + j));
                Vector256<float> n = Tanh256(Fma.MultiplyAdd(r, Vector256.Load(bHhN + j), Vector256.Load(ihRow + 192 + j)));
                Vector256<float> nh = (one - z) * n;
                nh.Store(hBuf + j);
                Vector256.ConditionalSelect(Vector256.GreaterThan(nh, zero), nh, nh * leakyAlpha).Store(outRow + j);
            }

            t += step;
        }

        float* rZ = rMat;
        float* rR = rMat + 96 * 96;
        float* rN = rMat + 2 * 96 * 96;

        for (int idx = 1; idx < seqLen; idx++, t += step)
        {
            float* ihRow = ih + t * ihStride;
            Gemv96Avx2(hBuf, rZ, ihRow, zBuf);
            for (int j = 0; j < 96; j += 8)
            {
                Sigmoid256(Vector256.Load(zBuf + j)).Store(zBuf + j);
            }

            Gemv96Avx2(hBuf, rR, ihRow + 96, rBuf);
            for (int j = 0; j < 96; j += 8)
            {
                Sigmoid256(Vector256.Load(rBuf + j)).Store(rBuf + j);
            }

            Gemv96Avx2(hBuf, rN, bHhN, nBuf);
            float* outRow = output + t * outStride;
            for (int j = 0; j < 96; j += 8)
            {
                Vector256<float> z = Vector256.Load(zBuf + j);
                Vector256<float> r = Vector256.Load(rBuf + j);
                Vector256<float> n = Tanh256(Fma.MultiplyAdd(r, Vector256.Load(nBuf + j), Vector256.Load(ihRow + 192 + j)));
                Vector256<float> hp = Vector256.Load(hBuf + j);
                Vector256<float> nh = Fma.MultiplyAdd(z, hp - n, n);
                nh.Store(hBuf + j);
                Vector256.ConditionalSelect(Vector256.GreaterThan(nh, zero), nh, nh * leakyAlpha).Store(outRow + j);
            }
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void Gemv96Avx2(float* h, float* mat96x96, float* init, float* dst)
    {
        Vector256<float> c00 = Vector256.Load(init + 0), c01 = Vector256.Load(init + 8);
        Vector256<float> c02 = Vector256.Load(init + 16), c03 = Vector256.Load(init + 24);
        Vector256<float> c04 = Vector256.Load(init + 32), c05 = Vector256.Load(init + 40);
        Vector256<float> c06 = Vector256.Load(init + 48), c07 = Vector256.Load(init + 56);
        Vector256<float> c08 = Vector256.Load(init + 64), c09 = Vector256.Load(init + 72);
        Vector256<float> c10 = Vector256.Load(init + 80), c11 = Vector256.Load(init + 88);

        float* rp = mat96x96;
        for (int k = 0; k < 96; k++)
        {
            Vector256<float> hk = Vector256.Create(h[k]);
            c00 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 0), c00);
            c01 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 8), c01);
            c02 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 16), c02);
            c03 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 24), c03);
            c04 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 32), c04);
            c05 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 40), c05);
            c06 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 48), c06);
            c07 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 56), c07);
            c08 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 64), c08);
            c09 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 72), c09);
            c10 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 80), c10);
            c11 = Fma.MultiplyAdd(hk, Vector256.Load(rp + 88), c11);
            rp += 96;
        }

        c00.Store(dst + 0); c01.Store(dst + 8); c02.Store(dst + 16); c03.Store(dst + 24);
        c04.Store(dst + 32); c05.Store(dst + 40); c06.Store(dst + 48); c07.Store(dst + 56);
        c08.Store(dst + 64); c09.Store(dst + 72); c10.Store(dst + 80); c11.Store(dst + 88);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void BiGruDirection96Scalar(float* ih, int ihStride, float* rMat, float* bHhN, float* output, int outStride, bool reverse)
    {
        const int seqLen = 101;
        int t = reverse ? seqLen - 1 : 0;
        int step = reverse ? -1 : 1;
        float* h = stackalloc float[96];
        for (int j = 0; j < 96; j++)
        {
            h[j] = 0f;
        }

        float* rZ = rMat;
        float* rR = rMat + 96 * 96;
        float* rN = rMat + 2 * 96 * 96;
        float* gz = stackalloc float[96];
        float* gr = stackalloc float[96];
        float* gn = stackalloc float[96];

        for (int idx = 0; idx < seqLen; idx++, t += step)
        {
            float* ihRow = ih + t * ihStride;
            for (int j = 0; j < 96; j++)
            {
                gz[j] = ihRow[j];
                gr[j] = ihRow[96 + j];
                gn[j] = bHhN[j];
            }

            if (idx > 0)
            {
                for (int k = 0; k < 96; k++)
                {
                    float hk = h[k];
                    float* rz = rZ + k * 96;
                    float* rr = rR + k * 96;
                    float* rn = rN + k * 96;
                    for (int j = 0; j < 96; j++)
                    {
                        gz[j] = MathF.FusedMultiplyAdd(hk, rz[j], gz[j]);
                        gr[j] = MathF.FusedMultiplyAdd(hk, rr[j], gr[j]);
                        gn[j] = MathF.FusedMultiplyAdd(hk, rn[j], gn[j]);
                    }
                }
            }

            float* outRow = output + t * outStride;
            for (int j = 0; j < 96; j++)
            {
                float z = 1f / (1f + MathF.Exp(-gz[j]));
                float r = 1f / (1f + MathF.Exp(-gr[j]));
                float n = MathF.Tanh(ihRow[192 + j] + r * gn[j]);
                float nh = n + z * (h[j] - n);
                h[j] = nh;
                outRow[j] = nh > 0f ? nh : nh * 0.01f;
            }
        }
    }

    /// <summary>
    /// Executes one half (48 hidden units at <paramref name="hOff"/> = 0 or 48) of a 96-hidden Frequency BiGRU
    /// direction cooperatively across 2 AVX-512 threads using a double-buffered hidden exchange buffer and
    /// cache-line-isolated step progress flags. Produces bit-identical results to <see cref="BiGruDirection96Leaky"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void BiGruDirection96HalfAvx512(
        float* ih, int ihStride, float* rHalf, float* bHhN, float* output, int outStride,
        float* hShared, int hOff, int* myFlag, int* peerFlag, bool reverse)
    {
        const int seqLen = 101;
        int t = reverse ? seqLen - 1 : 0;
        int step = reverse ? -1 : 1;
        Vector512<float> zero = Vector512<float>.Zero;
        Vector512<float> leakyAlpha = Vector512.Create(0.01f);
        Vector512<float> one = Vector512.Create(1.0f);

        Vector512<float> bhn0 = Vector512.Load(bHhN + hOff);
        Vector512<float> bhn1 = Vector512.Load(bHhN + hOff + 16);
        Vector512<float> bhn2 = Vector512.Load(bHhN + hOff + 32);

        Vector512<float> h0, h1, h2;
        {
            float* ihRow = ih + t * ihStride;
            float* outRow = output + t * outStride + hOff;
            Vector512<float> z0 = Sigmoid512(Vector512.Load(ihRow + hOff));
            Vector512<float> z1 = Sigmoid512(Vector512.Load(ihRow + hOff + 16));
            Vector512<float> z2 = Sigmoid512(Vector512.Load(ihRow + hOff + 32));
            Vector512<float> r0 = Sigmoid512(Vector512.Load(ihRow + 96 + hOff));
            Vector512<float> r1 = Sigmoid512(Vector512.Load(ihRow + 112 + hOff));
            Vector512<float> r2 = Sigmoid512(Vector512.Load(ihRow + 128 + hOff));
            h0 = (one - z0) * Tanh512(Avx512F.FusedMultiplyAdd(r0, bhn0, Vector512.Load(ihRow + 192 + hOff)));
            h1 = (one - z1) * Tanh512(Avx512F.FusedMultiplyAdd(r1, bhn1, Vector512.Load(ihRow + 208 + hOff)));
            h2 = (one - z2) * Tanh512(Avx512F.FusedMultiplyAdd(r2, bhn2, Vector512.Load(ihRow + 224 + hOff)));
            h0.Store(hShared + hOff);
            h1.Store(hShared + hOff + 16);
            h2.Store(hShared + hOff + 32);
            Volatile.Write(ref *myFlag, 0);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h0, zero), h0, h0 * leakyAlpha).Store(outRow + 0);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h1, zero), h1, h1 * leakyAlpha).Store(outRow + 16);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h2, zero), h2, h2 * leakyAlpha).Store(outRow + 32);
            t += step;
        }

        float* hLocal = stackalloc float[96];
        for (int idx = 1; idx < seqLen; idx++, t += step)
        {
            int waitTarget = idx - 1;
            int spin = 0;
            while (Volatile.Read(ref *peerFlag) < waitTarget)
            {
                if (spin < 256)
                {
                    Thread.SpinWait(1);
                    spin++;
                }
                else
                {
                    Thread.Yield();
                }
            }

            float* hPrev = hShared + (waitTarget & 1) * 128;
            Vector512.Load(hPrev + 0).Store(hLocal + 0);
            Vector512.Load(hPrev + 16).Store(hLocal + 16);
            Vector512.Load(hPrev + 32).Store(hLocal + 32);
            Vector512.Load(hPrev + 48).Store(hLocal + 48);
            Vector512.Load(hPrev + 64).Store(hLocal + 64);
            Vector512.Load(hPrev + 80).Store(hLocal + 80);

            float* ihRow = ih + t * ihStride;
            Vector512<float> c0 = Vector512.Load(ihRow + hOff);
            Vector512<float> c1 = Vector512.Load(ihRow + hOff + 16);
            Vector512<float> c2 = Vector512.Load(ihRow + hOff + 32);
            Vector512<float> c3 = Vector512.Load(ihRow + 96 + hOff);
            Vector512<float> c4 = Vector512.Load(ihRow + 112 + hOff);
            Vector512<float> c5 = Vector512.Load(ihRow + 128 + hOff);
            Vector512<float> c6 = bhn0;
            Vector512<float> c7 = bhn1;
            Vector512<float> c8 = bhn2;

            float* rp = rHalf;
            for (int k = 0; k < 96; k++, rp += 144)
            {
                Vector512<float> hk = Vector512.Create(hLocal[k]);
                c0 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 0), c0);
                c1 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 16), c1);
                c2 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 32), c2);
                c3 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 48), c3);
                c4 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 64), c4);
                c5 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 80), c5);
                c6 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 96), c6);
                c7 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 112), c7);
                c8 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 128), c8);
            }

            Vector512<float> z0 = Sigmoid512(c0);
            Vector512<float> z1 = Sigmoid512(c1);
            Vector512<float> z2 = Sigmoid512(c2);
            Vector512<float> r0 = Sigmoid512(c3);
            Vector512<float> r1 = Sigmoid512(c4);
            Vector512<float> r2 = Sigmoid512(c5);
            Vector512<float> n0 = Tanh512(Avx512F.FusedMultiplyAdd(r0, c6, Vector512.Load(ihRow + 192 + hOff)));
            Vector512<float> n1 = Tanh512(Avx512F.FusedMultiplyAdd(r1, c7, Vector512.Load(ihRow + 208 + hOff)));
            Vector512<float> n2 = Tanh512(Avx512F.FusedMultiplyAdd(r2, c8, Vector512.Load(ihRow + 224 + hOff)));
            h0 = Avx512F.FusedMultiplyAdd(z0, h0 - n0, n0);
            h1 = Avx512F.FusedMultiplyAdd(z1, h1 - n1, n1);
            h2 = Avx512F.FusedMultiplyAdd(z2, h2 - n2, n2);

            float* hCur = hShared + (idx & 1) * 128;
            h0.Store(hCur + hOff);
            h1.Store(hCur + hOff + 16);
            h2.Store(hCur + hOff + 32);
            Volatile.Write(ref *myFlag, idx);

            float* outRow = output + t * outStride + hOff;
            Vector512.ConditionalSelect(Vector512.GreaterThan(h0, zero), h0, h0 * leakyAlpha).Store(outRow + 0);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h1, zero), h1, h1 * leakyAlpha).Store(outRow + 16);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h2, zero), h2, h2 * leakyAlpha).Store(outRow + 32);
        }
    }

    /// <summary>
    /// Executes one third (32 hidden units at <paramref name="hOff"/> = 0, 32, or 64) of a 96-hidden Frequency BiGRU
    /// direction cooperatively across 3 AVX-512 threads so each worker's recurrent matrix slice (36.8 KB) fits
    /// completely inside L1D cache. Produces bit-identical results to <see cref="BiGruDirection96Leaky"/>.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void BiGruDirection96ThirdAvx512(
        float* ih, int ihStride, float* rThird, float* bHhN, float* output, int outStride,
        float* hShared, int hOff, int* myFlag, int* peerFlag1, int* peerFlag2, bool reverse)
    {
        const int seqLen = 101;
        int t = reverse ? seqLen - 1 : 0;
        int step = reverse ? -1 : 1;
        Vector512<float> zero = Vector512<float>.Zero;
        Vector512<float> leakyAlpha = Vector512.Create(0.01f);
        Vector512<float> one = Vector512.Create(1.0f);

        Vector512<float> bhn0 = Vector512.Load(bHhN + hOff);
        Vector512<float> bhn1 = Vector512.Load(bHhN + hOff + 16);

        Vector512<float> h0, h1;
        {
            float* ihRow = ih + t * ihStride;
            float* outRow = output + t * outStride + hOff;
            Vector512<float> z0 = Sigmoid512(Vector512.Load(ihRow + hOff));
            Vector512<float> z1 = Sigmoid512(Vector512.Load(ihRow + hOff + 16));
            Vector512<float> r0 = Sigmoid512(Vector512.Load(ihRow + 96 + hOff));
            Vector512<float> r1 = Sigmoid512(Vector512.Load(ihRow + 112 + hOff));
            h0 = (one - z0) * Tanh512(Avx512F.FusedMultiplyAdd(r0, bhn0, Vector512.Load(ihRow + 192 + hOff)));
            h1 = (one - z1) * Tanh512(Avx512F.FusedMultiplyAdd(r1, bhn1, Vector512.Load(ihRow + 208 + hOff)));
            h0.Store(hShared + hOff);
            h1.Store(hShared + hOff + 16);
            Volatile.Write(ref *myFlag, 0);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h0, zero), h0, h0 * leakyAlpha).Store(outRow + 0);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h1, zero), h1, h1 * leakyAlpha).Store(outRow + 16);
            t += step;
        }

        float* hLocal = stackalloc float[96];
        for (int idx = 1; idx < seqLen; idx++, t += step)
        {
            int waitTarget = idx - 1;
            int spin = 0;
            while (Volatile.Read(ref *peerFlag1) < waitTarget || Volatile.Read(ref *peerFlag2) < waitTarget)
            {
                if (spin < 256)
                {
                    Thread.SpinWait(1);
                    spin++;
                }
                else
                {
                    Thread.Yield();
                }
            }

            float* hPrev = hShared + (waitTarget & 1) * 128;
            Vector512.Load(hPrev + 0).Store(hLocal + 0);
            Vector512.Load(hPrev + 16).Store(hLocal + 16);
            Vector512.Load(hPrev + 32).Store(hLocal + 32);
            Vector512.Load(hPrev + 48).Store(hLocal + 48);
            Vector512.Load(hPrev + 64).Store(hLocal + 64);
            Vector512.Load(hPrev + 80).Store(hLocal + 80);

            float* ihRow = ih + t * ihStride;
            Vector512<float> c0 = Vector512.Load(ihRow + hOff);
            Vector512<float> c1 = Vector512.Load(ihRow + hOff + 16);
            Vector512<float> c2 = Vector512.Load(ihRow + 96 + hOff);
            Vector512<float> c3 = Vector512.Load(ihRow + 112 + hOff);
            Vector512<float> c4 = bhn0;
            Vector512<float> c5 = bhn1;

            float* rp = rThird;
            for (int k = 0; k < 96; k++, rp += 96)
            {
                Vector512<float> hk = Vector512.Create(hLocal[k]);
                c0 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 0), c0);
                c1 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 16), c1);
                c2 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 32), c2);
                c3 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 48), c3);
                c4 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 64), c4);
                c5 = Avx512F.FusedMultiplyAdd(hk, Vector512.Load(rp + 80), c5);
            }

            Vector512<float> z0 = Sigmoid512(c0);
            Vector512<float> z1 = Sigmoid512(c1);
            Vector512<float> r0 = Sigmoid512(c2);
            Vector512<float> r1 = Sigmoid512(c3);
            Vector512<float> n0 = Tanh512(Avx512F.FusedMultiplyAdd(r0, c4, Vector512.Load(ihRow + 192 + hOff)));
            Vector512<float> n1 = Tanh512(Avx512F.FusedMultiplyAdd(r1, c5, Vector512.Load(ihRow + 208 + hOff)));
            h0 = Avx512F.FusedMultiplyAdd(z0, h0 - n0, n0);
            h1 = Avx512F.FusedMultiplyAdd(z1, h1 - n1, n1);

            float* hCur = hShared + (idx & 1) * 128;
            h0.Store(hCur + hOff);
            h1.Store(hCur + hOff + 16);
            Volatile.Write(ref *myFlag, idx);

            float* outRow = output + t * outStride + hOff;
            Vector512.ConditionalSelect(Vector512.GreaterThan(h0, zero), h0, h0 * leakyAlpha).Store(outRow + 0);
            Vector512.ConditionalSelect(Vector512.GreaterThan(h1, zero), h1, h1 * leakyAlpha).Store(outRow + 16);
        }
    }

    /// <summary>
    /// Fused single-pass causal Time-Attention across a slice of the 404 heads (101 freq * 4 heads, headDim=24).
    /// <paramref name="kRing"/> is stored transposed as [404, 24, 100] (exact 100 slots, 150 cache lines per head)
    /// so K@q computes all 100 scores with zero horizontal sums while keeping all 4 layers within 31 MB L3.
    /// <paramref name="vRing"/> is stored as [404, 100, 24] for 512+256-bit unrolled weighted accumulation.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TimeAttentionHeads(
        float* qkv, float* kRing, float* vRing, float* attendedOut,
        int headStart, int headEnd, int ringSlot, int validCount)
    {
        if (UseAvx512)
        {
            TimeAttentionHeadsAvx512(qkv, kRing, vRing, attendedOut, headStart, headEnd, ringSlot, validCount);
        }
        else if (UseAvx2Fma)
        {
            TimeAttentionHeadsAvx2(qkv, kRing, vRing, attendedOut, headStart, headEnd, ringSlot, validCount);
        }
        else
        {
            TimeAttentionHeadsScalar(qkv, kRing, vRing, attendedOut, headStart, headEnd, ringSlot, validCount);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void TimeAttentionHeadsAvx512(
        float* qkv, float* kRing, float* vRing, float* attendedOut,
        int headStart, int headEnd, int ringSlot, int validCount)
    {
        float* scores = stackalloc float[TimeAttnKStride];
        Vector512<float> mask4 = Vector512.Create(-1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).AsSingle();
        Vector128<float> negInf128 = Vector128.Create(float.NegativeInfinity);
        Vector256<float> negInf256 = Vector256.Create(float.NegativeInfinity);
        Vector512<float> zero = Vector512<float>.Zero;

        for (int h = headStart; h < headEnd; h++)
        {
            int f = h >> 2;
            int localHead = h & 3;
            float* qkvRow = qkv + f * 288;
            float* qPtr = qkvRow + localHead * 24;
            float* kPtr = qkvRow + 96 + localHead * 24;
            float* vPtr = qkvRow + 192 + localHead * 24;
            float* kHead = kRing + h * (24 * TimeAttnKStride);
            float* vHead = vRing + h * (100 * 24);
            float* vDst = vHead + ringSlot * 24;
            float* outPtr = attendedOut + h * 24;

            for (int d = 0; d < 24; d++)
            {
                kHead[d * TimeAttnKStride + ringSlot] = kPtr[d];
            }

            Vector512.Load(vPtr).Store(vDst);
            Vector256.Load(vPtr + 16).Store(vDst + 16);

            Vector512<float> s0 = zero, s1 = zero, s2 = zero, s3 = zero, s4 = zero, s5 = zero;
            Vector128<float> s6 = Vector128<float>.Zero;
            float* kp = kHead;
            for (int d = 0; d < 24; d++, kp += TimeAttnKStride)
            {
                Vector512<float> qd = Vector512.Create(qPtr[d]);
                s0 = Avx512F.FusedMultiplyAdd(qd, Vector512.Load(kp + 0), s0);
                s1 = Avx512F.FusedMultiplyAdd(qd, Vector512.Load(kp + 16), s1);
                s2 = Avx512F.FusedMultiplyAdd(qd, Vector512.Load(kp + 32), s2);
                s3 = Avx512F.FusedMultiplyAdd(qd, Vector512.Load(kp + 48), s3);
                s4 = Avx512F.FusedMultiplyAdd(qd, Vector512.Load(kp + 64), s4);
                s5 = Avx512F.FusedMultiplyAdd(qd, Vector512.Load(kp + 80), s5);
                s6 = Fma.MultiplyAdd(qd.GetLower().GetLower(), Vector128.Load(kp + 96), s6);
            }

            if (validCount == 100)
            {
                Vector512<float> s6Full = Vector512.Create(Vector256.Create(s6, negInf128), negInf256);
                Vector512<float> m01 = Vector512.Max(s0, s1);
                Vector512<float> m23 = Vector512.Max(s2, s3);
                Vector512<float> m45 = Vector512.Max(s4, s5);
                Vector512<float> maxV = Vector512.Create(HorizontalMax512(Vector512.Max(Vector512.Max(m01, m23), Vector512.Max(m45, s6Full))));

                Vector512<float> w0 = Exp512(s0 - maxV);
                Vector512<float> w1 = Exp512(s1 - maxV);
                Vector512<float> w2 = Exp512(s2 - maxV);
                Vector512<float> w3 = Exp512(s3 - maxV);
                Vector512<float> w4 = Exp512(s4 - maxV);
                Vector512<float> w5 = Exp512(s5 - maxV);
                Vector512<float> w6 = Vector512.ConditionalSelect(mask4, Exp512(s6Full - maxV), zero);

                Vector512<float> invSum = Vector512.Create(1.0f / HorizontalSum512((w0 + w1) + (w2 + w3) + (w4 + w5) + w6));
                (w0 * invSum).Store(scores + 0);
                (w1 * invSum).Store(scores + 16);
                (w2 * invSum).Store(scores + 32);
                (w3 * invSum).Store(scores + 48);
                (w4 * invSum).Store(scores + 64);
                (w5 * invSum).Store(scores + 80);
                (w6 * invSum).GetLower().GetLower().Store(scores + 96);
            }
            else
            {
                s0.Store(scores + 0); s1.Store(scores + 16); s2.Store(scores + 32);
                s3.Store(scores + 48); s4.Store(scores + 64); s5.Store(scores + 80);
                s6.Store(scores + 96);
                SoftmaxInPlace(scores, validCount);
            }

            Vector512<float> oa0 = zero, ob0 = zero;
            Vector256<float> oa1 = Vector256<float>.Zero, ob1 = Vector256<float>.Zero;
            float* vp = vHead;
            int s = 0;
            for (; s + 2 <= validCount; s += 2, vp += 48)
            {
                Vector512<float> wa = Vector512.Create(scores[s]);
                Vector512<float> wb = Vector512.Create(scores[s + 1]);
                oa0 = Avx512F.FusedMultiplyAdd(wa, Vector512.Load(vp + 0), oa0);
                oa1 = Fma.MultiplyAdd(wa.GetLower(), Vector256.Load(vp + 16), oa1);
                ob0 = Avx512F.FusedMultiplyAdd(wb, Vector512.Load(vp + 24), ob0);
                ob1 = Fma.MultiplyAdd(wb.GetLower(), Vector256.Load(vp + 40), ob1);
            }

            if (s < validCount)
            {
                Vector512<float> wa = Vector512.Create(scores[s]);
                oa0 = Avx512F.FusedMultiplyAdd(wa, Vector512.Load(vp + 0), oa0);
                oa1 = Fma.MultiplyAdd(wa.GetLower(), Vector256.Load(vp + 16), oa1);
            }

            (oa0 + ob0).Store(outPtr);
            (oa1 + ob1).Store(outPtr + 16);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void TimeAttentionHeadsAvx2(
        float* qkv, float* kRing, float* vRing, float* attendedOut,
        int headStart, int headEnd, int ringSlot, int validCount)
    {
        float* scores = stackalloc float[TimeAttnKStride];
        for (int h = headStart; h < headEnd; h++)
        {
            int f = h >> 2;
            int localHead = h & 3;
            float* qkvRow = qkv + f * 288;
            float* qPtr = qkvRow + localHead * 24;
            float* kPtr = qkvRow + 96 + localHead * 24;
            float* vPtr = qkvRow + 192 + localHead * 24;
            float* kHead = kRing + h * (24 * TimeAttnKStride);
            float* vHead = vRing + h * (100 * 24);
            float* vDst = vHead + ringSlot * 24;
            float* outPtr = attendedOut + h * 24;

            for (int d = 0; d < 24; d++)
            {
                kHead[d * TimeAttnKStride + ringSlot] = kPtr[d];
            }

            Vector256.Load(vPtr).Store(vDst);
            Vector256.Load(vPtr + 8).Store(vDst + 8);
            Vector256.Load(vPtr + 16).Store(vDst + 16);

            // Two spill-free passes (6 YMM then 6 YMM + 1 XMM) keep all accumulators in registers on 16-YMM AVX2.
            Vector256<float> a0 = Vector256<float>.Zero, a1 = Vector256<float>.Zero, a2 = Vector256<float>.Zero;
            Vector256<float> a3 = Vector256<float>.Zero, a4 = Vector256<float>.Zero, a5 = Vector256<float>.Zero;
            float* kp = kHead;
            for (int d = 0; d < 24; d++, kp += TimeAttnKStride)
            {
                Vector256<float> qd = Vector256.Create(qPtr[d]);
                a0 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 0), a0);
                a1 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 8), a1);
                a2 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 16), a2);
                a3 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 24), a3);
                a4 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 32), a4);
                a5 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 40), a5);
            }

            a0.Store(scores + 0); a1.Store(scores + 8); a2.Store(scores + 16);
            a3.Store(scores + 24); a4.Store(scores + 32); a5.Store(scores + 40);

            a0 = Vector256<float>.Zero; a1 = Vector256<float>.Zero; a2 = Vector256<float>.Zero;
            a3 = Vector256<float>.Zero; a4 = Vector256<float>.Zero; a5 = Vector256<float>.Zero;
            Vector128<float> a6 = Vector128<float>.Zero;
            kp = kHead + 48;
            for (int d = 0; d < 24; d++, kp += TimeAttnKStride)
            {
                Vector256<float> qd = Vector256.Create(qPtr[d]);
                a0 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 0), a0);
                a1 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 8), a1);
                a2 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 16), a2);
                a3 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 24), a3);
                a4 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 32), a4);
                a5 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 40), a5);
                a6 = Fma.MultiplyAdd(qd.GetLower(), Vector128.Load(kp + 48), a6);
            }

            a0.Store(scores + 48); a1.Store(scores + 56); a2.Store(scores + 64);
            a3.Store(scores + 72); a4.Store(scores + 80); a5.Store(scores + 88);
            a6.Store(scores + 96);
            SoftmaxInPlace(scores, validCount);

            Vector256<float> o0a = Vector256<float>.Zero, o1a = Vector256<float>.Zero, o2a = Vector256<float>.Zero;
            Vector256<float> o0b = Vector256<float>.Zero, o1b = Vector256<float>.Zero, o2b = Vector256<float>.Zero;
            float* vp = vHead;
            int s = 0;
            for (; s + 2 <= validCount; s += 2, vp += 48)
            {
                Vector256<float> wa = Vector256.Create(scores[s]);
                Vector256<float> wb = Vector256.Create(scores[s + 1]);
                o0a = Fma.MultiplyAdd(wa, Vector256.Load(vp + 0), o0a);
                o1a = Fma.MultiplyAdd(wa, Vector256.Load(vp + 8), o1a);
                o2a = Fma.MultiplyAdd(wa, Vector256.Load(vp + 16), o2a);
                o0b = Fma.MultiplyAdd(wb, Vector256.Load(vp + 24), o0b);
                o1b = Fma.MultiplyAdd(wb, Vector256.Load(vp + 32), o1b);
                o2b = Fma.MultiplyAdd(wb, Vector256.Load(vp + 40), o2b);
            }

            if (s < validCount)
            {
                Vector256<float> wa = Vector256.Create(scores[s]);
                o0a = Fma.MultiplyAdd(wa, Vector256.Load(vp + 0), o0a);
                o1a = Fma.MultiplyAdd(wa, Vector256.Load(vp + 8), o1a);
                o2a = Fma.MultiplyAdd(wa, Vector256.Load(vp + 16), o2a);
            }

            (o0a + o0b).Store(outPtr); (o1a + o1b).Store(outPtr + 8); (o2a + o2b).Store(outPtr + 16);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void TimeAttentionHeadsScalar(
        float* qkv, float* kRing, float* vRing, float* attendedOut,
        int headStart, int headEnd, int ringSlot, int validCount)
    {
        float* scores = stackalloc float[TimeAttnKStride];
        for (int h = headStart; h < headEnd; h++)
        {
            int f = h >> 2;
            int localHead = h & 3;
            float* qkvRow = qkv + f * 288;
            float* qPtr = qkvRow + localHead * 24;
            float* kPtr = qkvRow + 96 + localHead * 24;
            float* vPtr = qkvRow + 192 + localHead * 24;
            float* kHead = kRing + h * (24 * TimeAttnKStride);
            float* vHead = vRing + h * (100 * 24);
            float* vDst = vHead + ringSlot * 24;
            float* outPtr = attendedOut + h * 24;

            for (int d = 0; d < 24; d++)
            {
                kHead[d * TimeAttnKStride + ringSlot] = kPtr[d];
                vDst[d] = vPtr[d];
            }

            for (int s = 0; s < validCount; s++)
            {
                scores[s] = 0f;
            }

            for (int d = 0; d < 24; d++)
            {
                float qd = qPtr[d];
                float* kp = kHead + d * TimeAttnKStride;
                for (int s = 0; s < validCount; s++)
                {
                    scores[s] = MathF.FusedMultiplyAdd(qd, kp[s], scores[s]);
                }
            }

            SoftmaxInPlace(scores, validCount);
            for (int d = 0; d < 24; d++)
            {
                outPtr[d] = 0f;
            }

            float* vp = vHead;
            for (int s = 0; s < validCount; s++, vp += 24)
            {
                float ws = scores[s];
                for (int d = 0; d < 24; d++)
                {
                    outPtr[d] = MathF.FusedMultiplyAdd(ws, vp[d], outPtr[d]);
                }
            }
        }
    }

    /// <summary>
    /// Fused Frequency Multi-Head Attention for one head h in 0..3 over 101 frequencies (headDim=24).
    /// Packs K_h transposed as [24, 112] on the stack and processes 2 queries simultaneously with
    /// zero horizontal sums and full AVX-512/AVX2 vectorization.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void FreqAttentionHead(float* qkv, float* attendedOut, int head)
    {
        if (UseAvx512)
        {
            FreqAttentionHeadAvx512(qkv, attendedOut, head);
        }
        else if (UseAvx2Fma)
        {
            FreqAttentionHeadAvx2(qkv, attendedOut, head);
        }
        else
        {
            FreqAttentionHeadScalar(qkv, attendedOut, head);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void FreqAttentionHeadAvx512(float* qkv, float* attendedOut, int head)
    {
        const int seq = 101;
        float* kh = stackalloc float[24 * FreqAttnKStride];
        float* vh = stackalloc float[seq * 24];
        float* wA = stackalloc float[FreqAttnKStride];
        float* wB = stackalloc float[FreqAttnKStride];
        int qOff = head * 24;
        int kOff = 96 + head * 24;
        int vOff = 192 + head * 24;

        for (int d = 0; d < 24; d++)
        {
            float* kd = kh + d * FreqAttnKStride;
            for (int s = 0; s < seq; s++)
            {
                kd[s] = qkv[s * 288 + kOff + d];
            }

            for (int s = seq; s < FreqAttnKStride; s++)
            {
                kd[s] = 0f;
            }
        }

        for (int s = 0; s < seq; s++)
        {
            Buffer.MemoryCopy(qkv + s * 288 + vOff, vh + s * 24, 24 * sizeof(float), 24 * sizeof(float));
        }

        Vector512<float> mask5 = Vector512.Create(-1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0).AsSingle();
        Vector512<float> negInf = Vector512.Create(float.NegativeInfinity);
        Vector512<float> zero = Vector512<float>.Zero;

        int qIdx = 0;
        for (; qIdx + 2 <= seq; qIdx += 2)
        {
            float* qA = qkv + qIdx * 288 + qOff;
            float* qB = qkv + (qIdx + 1) * 288 + qOff;
            Vector512<float> a0 = zero, a1 = zero, a2 = zero, a3 = zero, a4 = zero, a5 = zero, a6 = zero;
            Vector512<float> b0 = zero, b1 = zero, b2 = zero, b3 = zero, b4 = zero, b5 = zero, b6 = zero;
            float* kp = kh;
            for (int d = 0; d < 24; d++, kp += FreqAttnKStride)
            {
                Vector512<float> qa = Vector512.Create(qA[d]);
                Vector512<float> qb = Vector512.Create(qB[d]);
                Vector512<float> k0 = Vector512.Load(kp + 0);
                Vector512<float> k1 = Vector512.Load(kp + 16);
                Vector512<float> k2 = Vector512.Load(kp + 32);
                Vector512<float> k3 = Vector512.Load(kp + 48);
                Vector512<float> k4 = Vector512.Load(kp + 64);
                Vector512<float> k5 = Vector512.Load(kp + 80);
                Vector512<float> k6 = Vector512.Load(kp + 96);
                a0 = Avx512F.FusedMultiplyAdd(qa, k0, a0); b0 = Avx512F.FusedMultiplyAdd(qb, k0, b0);
                a1 = Avx512F.FusedMultiplyAdd(qa, k1, a1); b1 = Avx512F.FusedMultiplyAdd(qb, k1, b1);
                a2 = Avx512F.FusedMultiplyAdd(qa, k2, a2); b2 = Avx512F.FusedMultiplyAdd(qb, k2, b2);
                a3 = Avx512F.FusedMultiplyAdd(qa, k3, a3); b3 = Avx512F.FusedMultiplyAdd(qb, k3, b3);
                a4 = Avx512F.FusedMultiplyAdd(qa, k4, a4); b4 = Avx512F.FusedMultiplyAdd(qb, k4, b4);
                a5 = Avx512F.FusedMultiplyAdd(qa, k5, a5); b5 = Avx512F.FusedMultiplyAdd(qb, k5, b5);
                a6 = Avx512F.FusedMultiplyAdd(qa, k6, a6); b6 = Avx512F.FusedMultiplyAdd(qb, k6, b6);
            }

            a6 = Vector512.ConditionalSelect(mask5, a6, negInf);
            Vector512<float> maxA = Vector512.Create(HorizontalMax512(
                Vector512.Max(Vector512.Max(Vector512.Max(a0, a1), Vector512.Max(a2, a3)), Vector512.Max(Vector512.Max(a4, a5), a6))));
            a0 = Exp512(a0 - maxA); a1 = Exp512(a1 - maxA); a2 = Exp512(a2 - maxA); a3 = Exp512(a3 - maxA);
            a4 = Exp512(a4 - maxA); a5 = Exp512(a5 - maxA); a6 = Vector512.ConditionalSelect(mask5, Exp512(a6 - maxA), zero);
            Vector512<float> invA = Vector512.Create(1.0f / HorizontalSum512((a0 + a1) + (a2 + a3) + (a4 + a5) + a6));
            (a0 * invA).Store(wA + 0); (a1 * invA).Store(wA + 16); (a2 * invA).Store(wA + 32); (a3 * invA).Store(wA + 48);
            (a4 * invA).Store(wA + 64); (a5 * invA).Store(wA + 80); (a6 * invA).Store(wA + 96);

            b6 = Vector512.ConditionalSelect(mask5, b6, negInf);
            Vector512<float> maxB = Vector512.Create(HorizontalMax512(
                Vector512.Max(Vector512.Max(Vector512.Max(b0, b1), Vector512.Max(b2, b3)), Vector512.Max(Vector512.Max(b4, b5), b6))));
            b0 = Exp512(b0 - maxB); b1 = Exp512(b1 - maxB); b2 = Exp512(b2 - maxB); b3 = Exp512(b3 - maxB);
            b4 = Exp512(b4 - maxB); b5 = Exp512(b5 - maxB); b6 = Vector512.ConditionalSelect(mask5, Exp512(b6 - maxB), zero);
            Vector512<float> invB = Vector512.Create(1.0f / HorizontalSum512((b0 + b1) + (b2 + b3) + (b4 + b5) + b6));
            (b0 * invB).Store(wB + 0); (b1 * invB).Store(wB + 16); (b2 * invB).Store(wB + 32); (b3 * invB).Store(wB + 48);
            (b4 * invB).Store(wB + 64); (b5 * invB).Store(wB + 80); (b6 * invB).Store(wB + 96);

            Vector512<float> oa0 = zero, ob0 = zero;
            Vector256<float> oa1 = Vector256<float>.Zero, ob1 = Vector256<float>.Zero;
            float* vp = vh;
            for (int s = 0; s < seq; s++, vp += 24)
            {
                Vector512<float> v0 = Vector512.Load(vp + 0);
                Vector256<float> v1 = Vector256.Load(vp + 16);
                Vector512<float> waV = Vector512.Create(wA[s]);
                Vector512<float> wbV = Vector512.Create(wB[s]);
                oa0 = Avx512F.FusedMultiplyAdd(waV, v0, oa0); ob0 = Avx512F.FusedMultiplyAdd(wbV, v0, ob0);
                oa1 = Fma.MultiplyAdd(waV.GetLower(), v1, oa1); ob1 = Fma.MultiplyAdd(wbV.GetLower(), v1, ob1);
            }

            float* outA = attendedOut + qIdx * 96 + qOff;
            float* outB = attendedOut + (qIdx + 1) * 96 + qOff;
            oa0.Store(outA); oa1.Store(outA + 16);
            ob0.Store(outB); ob1.Store(outB + 16);
        }

        if (qIdx < seq)
        {
            float* qA = qkv + qIdx * 288 + qOff;
            Vector512<float> a0 = zero, a1 = zero, a2 = zero, a3 = zero, a4 = zero, a5 = zero, a6 = zero;
            float* kp = kh;
            for (int d = 0; d < 24; d++, kp += FreqAttnKStride)
            {
                Vector512<float> qa = Vector512.Create(qA[d]);
                a0 = Avx512F.FusedMultiplyAdd(qa, Vector512.Load(kp + 0), a0);
                a1 = Avx512F.FusedMultiplyAdd(qa, Vector512.Load(kp + 16), a1);
                a2 = Avx512F.FusedMultiplyAdd(qa, Vector512.Load(kp + 32), a2);
                a3 = Avx512F.FusedMultiplyAdd(qa, Vector512.Load(kp + 48), a3);
                a4 = Avx512F.FusedMultiplyAdd(qa, Vector512.Load(kp + 64), a4);
                a5 = Avx512F.FusedMultiplyAdd(qa, Vector512.Load(kp + 80), a5);
                a6 = Avx512F.FusedMultiplyAdd(qa, Vector512.Load(kp + 96), a6);
            }

            a6 = Vector512.ConditionalSelect(mask5, a6, negInf);
            Vector512<float> maxA = Vector512.Create(HorizontalMax512(
                Vector512.Max(Vector512.Max(Vector512.Max(a0, a1), Vector512.Max(a2, a3)), Vector512.Max(Vector512.Max(a4, a5), a6))));
            a0 = Exp512(a0 - maxA); a1 = Exp512(a1 - maxA); a2 = Exp512(a2 - maxA); a3 = Exp512(a3 - maxA);
            a4 = Exp512(a4 - maxA); a5 = Exp512(a5 - maxA); a6 = Vector512.ConditionalSelect(mask5, Exp512(a6 - maxA), zero);
            Vector512<float> invA = Vector512.Create(1.0f / HorizontalSum512((a0 + a1) + (a2 + a3) + (a4 + a5) + a6));
            (a0 * invA).Store(wA + 0); (a1 * invA).Store(wA + 16); (a2 * invA).Store(wA + 32); (a3 * invA).Store(wA + 48);
            (a4 * invA).Store(wA + 64); (a5 * invA).Store(wA + 80); (a6 * invA).Store(wA + 96);

            Vector512<float> oa0 = zero;
            Vector256<float> oa1 = Vector256<float>.Zero;
            float* vp = vh;
            for (int s = 0; s < seq; s++, vp += 24)
            {
                Vector512<float> waV = Vector512.Create(wA[s]);
                oa0 = Avx512F.FusedMultiplyAdd(waV, Vector512.Load(vp + 0), oa0);
                oa1 = Fma.MultiplyAdd(waV.GetLower(), Vector256.Load(vp + 16), oa1);
            }

            float* outA = attendedOut + qIdx * 96 + qOff;
            oa0.Store(outA); oa1.Store(outA + 16);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void FreqAttentionHeadAvx2(float* qkv, float* attendedOut, int head)
    {
        const int seq = 101;
        float* kh = stackalloc float[24 * FreqAttnKStride];
        float* vh = stackalloc float[seq * 24];
        float* wA = stackalloc float[FreqAttnKStride];
        float* wB = stackalloc float[FreqAttnKStride];
        int qOff = head * 24;
        int kOff = 96 + head * 24;
        int vOff = 192 + head * 24;

        for (int d = 0; d < 24; d++)
        {
            float* kd = kh + d * FreqAttnKStride;
            for (int s = 0; s < seq; s++)
            {
                kd[s] = qkv[s * 288 + kOff + d];
            }

            for (int s = seq; s < FreqAttnKStride; s++)
            {
                kd[s] = 0f;
            }
        }

        for (int s = 0; s < seq; s++)
        {
            Buffer.MemoryCopy(qkv + s * 288 + vOff, vh + s * 24, 24 * sizeof(float), 24 * sizeof(float));
        }

        int qIdx = 0;
        for (; qIdx + 2 <= seq; qIdx += 2)
        {
            ComputeFreqScoresAvx2(qkv + qIdx * 288 + qOff, kh, wA);
            SoftmaxInPlace(wA, seq);
            ComputeFreqScoresAvx2(qkv + (qIdx + 1) * 288 + qOff, kh, wB);
            SoftmaxInPlace(wB, seq);

            Vector256<float> oa0 = Vector256<float>.Zero, oa1 = Vector256<float>.Zero, oa2 = Vector256<float>.Zero;
            Vector256<float> ob0 = Vector256<float>.Zero, ob1 = Vector256<float>.Zero, ob2 = Vector256<float>.Zero;
            float* vp = vh;
            for (int s = 0; s < seq; s++, vp += 24)
            {
                Vector256<float> v0 = Vector256.Load(vp + 0);
                Vector256<float> v1 = Vector256.Load(vp + 8);
                Vector256<float> v2 = Vector256.Load(vp + 16);
                Vector256<float> waV = Vector256.Create(wA[s]);
                Vector256<float> wbV = Vector256.Create(wB[s]);
                oa0 = Fma.MultiplyAdd(waV, v0, oa0); ob0 = Fma.MultiplyAdd(wbV, v0, ob0);
                oa1 = Fma.MultiplyAdd(waV, v1, oa1); ob1 = Fma.MultiplyAdd(wbV, v1, ob1);
                oa2 = Fma.MultiplyAdd(waV, v2, oa2); ob2 = Fma.MultiplyAdd(wbV, v2, ob2);
            }

            float* outA = attendedOut + qIdx * 96 + qOff;
            float* outB = attendedOut + (qIdx + 1) * 96 + qOff;
            oa0.Store(outA); oa1.Store(outA + 8); oa2.Store(outA + 16);
            ob0.Store(outB); ob1.Store(outB + 8); ob2.Store(outB + 16);
        }

        if (qIdx < seq)
        {
            ComputeFreqScoresAvx2(qkv + qIdx * 288 + qOff, kh, wA);
            SoftmaxInPlace(wA, seq);
            Vector256<float> o0 = Vector256<float>.Zero, o1 = Vector256<float>.Zero, o2 = Vector256<float>.Zero;
            float* vp = vh;
            for (int s = 0; s < seq; s++, vp += 24)
            {
                Vector256<float> ws = Vector256.Create(wA[s]);
                o0 = Fma.MultiplyAdd(ws, Vector256.Load(vp + 0), o0);
                o1 = Fma.MultiplyAdd(ws, Vector256.Load(vp + 8), o1);
                o2 = Fma.MultiplyAdd(ws, Vector256.Load(vp + 16), o2);
            }

            float* outPtr = attendedOut + qIdx * 96 + qOff;
            o0.Store(outPtr); o1.Store(outPtr + 8); o2.Store(outPtr + 16);
        }
    }

    [MethodImpl(MethodImplOptions.NoInlining | MethodImplOptions.AggressiveOptimization)]
    private static void FreqAttentionHeadScalar(float* qkv, float* attendedOut, int head)
    {
        const int seq = 101;
        float* kh = stackalloc float[24 * FreqAttnKStride];
        float* vh = stackalloc float[seq * 24];
        float* wA = stackalloc float[FreqAttnKStride];
        int qOff = head * 24;
        int kOff = 96 + head * 24;
        int vOff = 192 + head * 24;

        for (int d = 0; d < 24; d++)
        {
            float* kd = kh + d * FreqAttnKStride;
            for (int s = 0; s < seq; s++)
            {
                kd[s] = qkv[s * 288 + kOff + d];
            }
        }

        for (int s = 0; s < seq; s++)
        {
            Buffer.MemoryCopy(qkv + s * 288 + vOff, vh + s * 24, 24 * sizeof(float), 24 * sizeof(float));
        }

        for (int qIdx = 0; qIdx < seq; qIdx++)
        {
            float* qPtr = qkv + qIdx * 288 + qOff;
            for (int s = 0; s < seq; s++)
            {
                wA[s] = 0f;
            }

            for (int d = 0; d < 24; d++)
            {
                float qd = qPtr[d];
                float* kp = kh + d * FreqAttnKStride;
                for (int s = 0; s < seq; s++)
                {
                    wA[s] = MathF.FusedMultiplyAdd(qd, kp[s], wA[s]);
                }
            }

            SoftmaxInPlace(wA, seq);
            float* outPtr = attendedOut + qIdx * 96 + qOff;
            for (int d = 0; d < 24; d++)
            {
                outPtr[d] = 0f;
            }

            for (int s = 0; s < seq; s++)
            {
                float ws = wA[s];
                float* vp = vh + s * 24;
                for (int d = 0; d < 24; d++)
                {
                    outPtr[d] = MathF.FusedMultiplyAdd(ws, vp[d], outPtr[d]);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ComputeFreqScoresAvx2(float* qPtr, float* kh, float* dst)
    {
        Vector256<float> a0 = Vector256<float>.Zero, a1 = Vector256<float>.Zero, a2 = Vector256<float>.Zero;
        Vector256<float> a3 = Vector256<float>.Zero, a4 = Vector256<float>.Zero, a5 = Vector256<float>.Zero;
        float* kp = kh;
        for (int d = 0; d < 24; d++, kp += FreqAttnKStride)
        {
            Vector256<float> qd = Vector256.Create(qPtr[d]);
            a0 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 0), a0);
            a1 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 8), a1);
            a2 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 16), a2);
            a3 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 24), a3);
            a4 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 32), a4);
            a5 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 40), a5);
        }

        a0.Store(dst + 0); a1.Store(dst + 8); a2.Store(dst + 16);
        a3.Store(dst + 24); a4.Store(dst + 32); a5.Store(dst + 40);

        a0 = Vector256<float>.Zero; a1 = Vector256<float>.Zero; a2 = Vector256<float>.Zero;
        a3 = Vector256<float>.Zero; a4 = Vector256<float>.Zero; a5 = Vector256<float>.Zero;
        Vector256<float> a6 = Vector256<float>.Zero;
        kp = kh + 48;
        for (int d = 0; d < 24; d++, kp += FreqAttnKStride)
        {
            Vector256<float> qd = Vector256.Create(qPtr[d]);
            a0 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 0), a0);
            a1 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 8), a1);
            a2 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 16), a2);
            a3 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 24), a3);
            a4 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 32), a4);
            a5 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 40), a5);
            a6 = Fma.MultiplyAdd(qd, Vector256.Load(kp + 48), a6);
        }

        a0.Store(dst + 48); a1.Store(dst + 56); a2.Store(dst + 64);
        a3.Store(dst + 72); a4.Store(dst + 80); a5.Store(dst + 88);
        a6.Store(dst + 96);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void SoftmaxInPlace(float* data, int count)
    {
        float maxScore = float.NegativeInfinity;
        int idx = 0;
        if (UseAvx2Fma)
        {
            Vector256<float> maxAcc = Vector256.Create(float.NegativeInfinity);
            for (; idx + 8 <= count; idx += 8)
            {
                maxAcc = Vector256.Max(maxAcc, Vector256.Load(data + idx));
            }

            maxScore = HorizontalMax256(maxAcc);
        }

        for (; idx < count; idx++)
        {
            if (data[idx] > maxScore)
            {
                maxScore = data[idx];
            }
        }

        float sum = 0f;
        idx = 0;
        if (UseAvx2Fma)
        {
            Vector256<float> maxV = Vector256.Create(maxScore);
            Vector256<float> sumV = Vector256<float>.Zero;
            for (; idx + 8 <= count; idx += 8)
            {
                Vector256<float> w = Exp256(Vector256.Load(data + idx) - maxV);
                w.Store(data + idx);
                sumV += w;
            }

            sum = HorizontalSum256(sumV);
        }

        for (; idx < count; idx++)
        {
            float w = MathF.Exp(data[idx] - maxScore);
            data[idx] = w;
            sum += w;
        }

        float invSum = 1.0f / sum;
        idx = 0;
        if (UseAvx2Fma)
        {
            Vector256<float> invV = Vector256.Create(invSum);
            for (; idx + 8 <= count; idx += 8)
            {
                (Vector256.Load(data + idx) * invV).Store(data + idx);
            }
        }

        for (; idx < count; idx++)
        {
            data[idx] *= invSum;
        }
    }

    /// <summary>
    /// Fused RMSNorm on packed [rows, 80] = [ang(32), amp(48)], with independent angle and amp scales/eps.
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void DualRmsNorm80(
        float* src, float* dst, float* angScale, float* ampScale,
        int rowStart, int rowEnd, float angEps, float ampEps)
    {
        const float inv32 = 1f / 32f;
        const float inv48 = 1f / 48f;
        if (UseAvx512)
        {
            Vector512<float> gs0 = Vector512.Load(angScale);
            Vector512<float> gs1 = Vector512.Load(angScale + 16);
            Vector512<float> ms0 = Vector512.Load(ampScale);
            Vector512<float> ms1 = Vector512.Load(ampScale + 16);
            Vector512<float> ms2 = Vector512.Load(ampScale + 32);

            for (int r = rowStart; r < rowEnd; r++)
            {
                float* s = src + r * 80;
                float* d = dst + r * 80;
                Vector512<float> a0 = Vector512.Load(s);
                Vector512<float> a1 = Vector512.Load(s + 16);
                float angSq = HorizontalSum512(a0 * a0 + a1 * a1);
                Vector512<float> angInv = Vector512.Create(1f / MathF.Sqrt(angSq * inv32 + angEps));
                (a0 * angInv * gs0).Store(d);
                (a1 * angInv * gs1).Store(d + 16);

                Vector512<float> m0 = Vector512.Load(s + 32);
                Vector512<float> m1 = Vector512.Load(s + 48);
                Vector512<float> m2 = Vector512.Load(s + 64);
                float ampSq = HorizontalSum512(m0 * m0 + m1 * m1 + m2 * m2);
                Vector512<float> ampInv = Vector512.Create(1f / MathF.Sqrt(ampSq * inv48 + ampEps));
                (m0 * ampInv * ms0).Store(d + 32);
                (m1 * ampInv * ms1).Store(d + 48);
                (m2 * ampInv * ms2).Store(d + 64);
            }
        }
        else if (UseAvx2Fma)
        {
            for (int r = rowStart; r < rowEnd; r++)
            {
                float* s = src + r * 80;
                float* d = dst + r * 80;
                Vector256<float> a0 = Vector256.Load(s), a1 = Vector256.Load(s + 8);
                Vector256<float> a2 = Vector256.Load(s + 16), a3 = Vector256.Load(s + 24);
                float angSq = HorizontalSum256(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
                Vector256<float> angInv = Vector256.Create(1f / MathF.Sqrt(angSq * inv32 + angEps));
                (a0 * angInv * Vector256.Load(angScale)).Store(d);
                (a1 * angInv * Vector256.Load(angScale + 8)).Store(d + 8);
                (a2 * angInv * Vector256.Load(angScale + 16)).Store(d + 16);
                (a3 * angInv * Vector256.Load(angScale + 24)).Store(d + 24);

                Vector256<float> m0 = Vector256.Load(s + 32), m1 = Vector256.Load(s + 40);
                Vector256<float> m2 = Vector256.Load(s + 48), m3 = Vector256.Load(s + 56);
                Vector256<float> m4 = Vector256.Load(s + 64), m5 = Vector256.Load(s + 72);
                float ampSq = HorizontalSum256(m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 + m4 * m4 + m5 * m5);
                Vector256<float> ampInv = Vector256.Create(1f / MathF.Sqrt(ampSq * inv48 + ampEps));
                (m0 * ampInv * Vector256.Load(ampScale)).Store(d + 32);
                (m1 * ampInv * Vector256.Load(ampScale + 8)).Store(d + 40);
                (m2 * ampInv * Vector256.Load(ampScale + 16)).Store(d + 48);
                (m3 * ampInv * Vector256.Load(ampScale + 24)).Store(d + 56);
                (m4 * ampInv * Vector256.Load(ampScale + 32)).Store(d + 64);
                (m5 * ampInv * Vector256.Load(ampScale + 40)).Store(d + 72);
            }
        }
        else
        {
            for (int r = rowStart; r < rowEnd; r++)
            {
                float* s = src + r * 80;
                float* d = dst + r * 80;
                float angSq = 0f;
                for (int j = 0; j < 32; j++)
                {
                    angSq += s[j] * s[j];
                }

                float angInv = 1f / MathF.Sqrt(angSq * inv32 + angEps);
                for (int j = 0; j < 32; j++)
                {
                    d[j] = s[j] * angInv * angScale[j];
                }

                float ampSq = 0f;
                for (int j = 0; j < 48; j++)
                {
                    ampSq += s[32 + j] * s[32 + j];
                }

                float ampInv = 1f / MathF.Sqrt(ampSq * inv48 + ampEps);
                for (int j = 0; j < 48; j++)
                {
                    d[32 + j] = s[32 + j] * ampInv * ampScale[j];
                }
            }
        }
    }

    /// <summary>
    /// Fused Skip + RMSNorm: h = x + delta; dst = RmsNorm(h). Operates on packed [rows, 80].
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void SkipDualRmsNorm80(
        float* x, float* delta, float* hOut, float* normOut,
        float* angScale, float* ampScale, int rowStart, int rowEnd, float angEps, float ampEps)
    {
        const float inv32 = 1f / 32f;
        const float inv48 = 1f / 48f;
        if (UseAvx512)
        {
            Vector512<float> gs0 = Vector512.Load(angScale);
            Vector512<float> gs1 = Vector512.Load(angScale + 16);
            Vector512<float> ms0 = Vector512.Load(ampScale);
            Vector512<float> ms1 = Vector512.Load(ampScale + 16);
            Vector512<float> ms2 = Vector512.Load(ampScale + 32);

            for (int r = rowStart; r < rowEnd; r++)
            {
                int off = r * 80;
                float* xp = x + off;
                float* dp = delta + off;
                float* hp = hOut + off;
                float* np = normOut + off;

                Vector512<float> a0 = Vector512.Load(xp) + Vector512.Load(dp);
                Vector512<float> a1 = Vector512.Load(xp + 16) + Vector512.Load(dp + 16);
                a0.Store(hp);
                a1.Store(hp + 16);
                float angSq = HorizontalSum512(a0 * a0 + a1 * a1);
                Vector512<float> angInv = Vector512.Create(1f / MathF.Sqrt(angSq * inv32 + angEps));
                (a0 * angInv * gs0).Store(np);
                (a1 * angInv * gs1).Store(np + 16);

                Vector512<float> m0 = Vector512.Load(xp + 32) + Vector512.Load(dp + 32);
                Vector512<float> m1 = Vector512.Load(xp + 48) + Vector512.Load(dp + 48);
                Vector512<float> m2 = Vector512.Load(xp + 64) + Vector512.Load(dp + 64);
                m0.Store(hp + 32);
                m1.Store(hp + 48);
                m2.Store(hp + 64);
                float ampSq = HorizontalSum512(m0 * m0 + m1 * m1 + m2 * m2);
                Vector512<float> ampInv = Vector512.Create(1f / MathF.Sqrt(ampSq * inv48 + ampEps));
                (m0 * ampInv * ms0).Store(np + 32);
                (m1 * ampInv * ms1).Store(np + 48);
                (m2 * ampInv * ms2).Store(np + 64);
            }
        }
        else if (UseAvx2Fma)
        {
            for (int r = rowStart; r < rowEnd; r++)
            {
                int off = r * 80;
                float* xp = x + off;
                float* dp = delta + off;
                float* hp = hOut + off;
                float* np = normOut + off;

                Vector256<float> a0 = Vector256.Load(xp) + Vector256.Load(dp);
                Vector256<float> a1 = Vector256.Load(xp + 8) + Vector256.Load(dp + 8);
                Vector256<float> a2 = Vector256.Load(xp + 16) + Vector256.Load(dp + 16);
                Vector256<float> a3 = Vector256.Load(xp + 24) + Vector256.Load(dp + 24);
                a0.Store(hp); a1.Store(hp + 8); a2.Store(hp + 16); a3.Store(hp + 24);
                float angSq = HorizontalSum256(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
                Vector256<float> angInv = Vector256.Create(1f / MathF.Sqrt(angSq * inv32 + angEps));
                (a0 * angInv * Vector256.Load(angScale)).Store(np);
                (a1 * angInv * Vector256.Load(angScale + 8)).Store(np + 8);
                (a2 * angInv * Vector256.Load(angScale + 16)).Store(np + 16);
                (a3 * angInv * Vector256.Load(angScale + 24)).Store(np + 24);

                Vector256<float> m0 = Vector256.Load(xp + 32) + Vector256.Load(dp + 32);
                Vector256<float> m1 = Vector256.Load(xp + 40) + Vector256.Load(dp + 40);
                Vector256<float> m2 = Vector256.Load(xp + 48) + Vector256.Load(dp + 48);
                Vector256<float> m3 = Vector256.Load(xp + 56) + Vector256.Load(dp + 56);
                Vector256<float> m4 = Vector256.Load(xp + 64) + Vector256.Load(dp + 64);
                Vector256<float> m5 = Vector256.Load(xp + 72) + Vector256.Load(dp + 72);
                m0.Store(hp + 32); m1.Store(hp + 40); m2.Store(hp + 48);
                m3.Store(hp + 56); m4.Store(hp + 64); m5.Store(hp + 72);
                float ampSq = HorizontalSum256(m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 + m4 * m4 + m5 * m5);
                Vector256<float> ampInv = Vector256.Create(1f / MathF.Sqrt(ampSq * inv48 + ampEps));
                (m0 * ampInv * Vector256.Load(ampScale)).Store(np + 32);
                (m1 * ampInv * Vector256.Load(ampScale + 8)).Store(np + 40);
                (m2 * ampInv * Vector256.Load(ampScale + 16)).Store(np + 48);
                (m3 * ampInv * Vector256.Load(ampScale + 24)).Store(np + 56);
                (m4 * ampInv * Vector256.Load(ampScale + 32)).Store(np + 64);
                (m5 * ampInv * Vector256.Load(ampScale + 40)).Store(np + 72);
            }
        }
        else
        {
            for (int r = rowStart; r < rowEnd; r++)
            {
                int off = r * 80;
                float* xp = x + off;
                float* dp = delta + off;
                float* hp = hOut + off;
                float* np = normOut + off;

                float angSq = 0f;
                for (int j = 0; j < 32; j++)
                {
                    float v = xp[j] + dp[j];
                    hp[j] = v;
                    angSq += v * v;
                }

                float angInv = 1f / MathF.Sqrt(angSq * inv32 + angEps);
                for (int j = 0; j < 32; j++)
                {
                    np[j] = hp[j] * angInv * angScale[j];
                }

                float ampSq = 0f;
                for (int j = 0; j < 48; j++)
                {
                    float v = xp[32 + j] + dp[32 + j];
                    hp[32 + j] = v;
                    ampSq += v * v;
                }

                float ampInv = 1f / MathF.Sqrt(ampSq * inv48 + ampEps);
                for (int j = 0; j < 48; j++)
                {
                    np[32 + j] = hp[32 + j] * ampInv * ampScale[j];
                }
            }
        }
    }

    /// <summary>
    /// Fused transformer residual exit: x[r, 0..31] += RmsNorm(h_ang + ffn_ang); x[r, 32..79] += RmsNorm(h_amp + ffn_amp).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ResidualDualRmsNorm80(
        float* xInOut, float* h, float* ffnAng, float* ffnAmp,
        float* angScale, float* ampScale, int rowStart, int rowEnd, float angEps, float ampEps)
    {
        const float inv32 = 1f / 32f;
        const float inv48 = 1f / 48f;
        if (UseAvx512)
        {
            Vector512<float> gs0 = Vector512.Load(angScale);
            Vector512<float> gs1 = Vector512.Load(angScale + 16);
            Vector512<float> ms0 = Vector512.Load(ampScale);
            Vector512<float> ms1 = Vector512.Load(ampScale + 16);
            Vector512<float> ms2 = Vector512.Load(ampScale + 32);

            for (int r = rowStart; r < rowEnd; r++)
            {
                float* xp = xInOut + r * 80;
                float* hp = h + r * 80;
                float* fa = ffnAng + r * 32;
                float* fm = ffnAmp + r * 48;

                Vector512<float> a0 = Vector512.Load(hp) + Vector512.Load(fa);
                Vector512<float> a1 = Vector512.Load(hp + 16) + Vector512.Load(fa + 16);
                float angSq = HorizontalSum512(a0 * a0 + a1 * a1);
                Vector512<float> angInv = Vector512.Create(1f / MathF.Sqrt(angSq * inv32 + angEps));
                Avx512F.FusedMultiplyAdd(a0 * angInv, gs0, Vector512.Load(xp)).Store(xp);
                Avx512F.FusedMultiplyAdd(a1 * angInv, gs1, Vector512.Load(xp + 16)).Store(xp + 16);

                Vector512<float> m0 = Vector512.Load(hp + 32) + Vector512.Load(fm);
                Vector512<float> m1 = Vector512.Load(hp + 48) + Vector512.Load(fm + 16);
                Vector512<float> m2 = Vector512.Load(hp + 64) + Vector512.Load(fm + 32);
                float ampSq = HorizontalSum512(m0 * m0 + m1 * m1 + m2 * m2);
                Vector512<float> ampInv = Vector512.Create(1f / MathF.Sqrt(ampSq * inv48 + ampEps));
                Avx512F.FusedMultiplyAdd(m0 * ampInv, ms0, Vector512.Load(xp + 32)).Store(xp + 32);
                Avx512F.FusedMultiplyAdd(m1 * ampInv, ms1, Vector512.Load(xp + 48)).Store(xp + 48);
                Avx512F.FusedMultiplyAdd(m2 * ampInv, ms2, Vector512.Load(xp + 64)).Store(xp + 64);
            }
        }
        else if (UseAvx2Fma)
        {
            for (int r = rowStart; r < rowEnd; r++)
            {
                float* xp = xInOut + r * 80;
                float* hp = h + r * 80;
                float* fa = ffnAng + r * 32;
                float* fm = ffnAmp + r * 48;

                Vector256<float> a0 = Vector256.Load(hp) + Vector256.Load(fa);
                Vector256<float> a1 = Vector256.Load(hp + 8) + Vector256.Load(fa + 8);
                Vector256<float> a2 = Vector256.Load(hp + 16) + Vector256.Load(fa + 16);
                Vector256<float> a3 = Vector256.Load(hp + 24) + Vector256.Load(fa + 24);
                float angSq = HorizontalSum256(a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3);
                Vector256<float> angInv = Vector256.Create(1f / MathF.Sqrt(angSq * inv32 + angEps));
                Fma.MultiplyAdd(a0 * angInv, Vector256.Load(angScale), Vector256.Load(xp)).Store(xp);
                Fma.MultiplyAdd(a1 * angInv, Vector256.Load(angScale + 8), Vector256.Load(xp + 8)).Store(xp + 8);
                Fma.MultiplyAdd(a2 * angInv, Vector256.Load(angScale + 16), Vector256.Load(xp + 16)).Store(xp + 16);
                Fma.MultiplyAdd(a3 * angInv, Vector256.Load(angScale + 24), Vector256.Load(xp + 24)).Store(xp + 24);

                Vector256<float> m0 = Vector256.Load(hp + 32) + Vector256.Load(fm);
                Vector256<float> m1 = Vector256.Load(hp + 40) + Vector256.Load(fm + 8);
                Vector256<float> m2 = Vector256.Load(hp + 48) + Vector256.Load(fm + 16);
                Vector256<float> m3 = Vector256.Load(hp + 56) + Vector256.Load(fm + 24);
                Vector256<float> m4 = Vector256.Load(hp + 64) + Vector256.Load(fm + 32);
                Vector256<float> m5 = Vector256.Load(hp + 72) + Vector256.Load(fm + 40);
                float ampSq = HorizontalSum256(m0 * m0 + m1 * m1 + m2 * m2 + m3 * m3 + m4 * m4 + m5 * m5);
                Vector256<float> ampInv = Vector256.Create(1f / MathF.Sqrt(ampSq * inv48 + ampEps));
                Fma.MultiplyAdd(m0 * ampInv, Vector256.Load(ampScale), Vector256.Load(xp + 32)).Store(xp + 32);
                Fma.MultiplyAdd(m1 * ampInv, Vector256.Load(ampScale + 8), Vector256.Load(xp + 40)).Store(xp + 40);
                Fma.MultiplyAdd(m2 * ampInv, Vector256.Load(ampScale + 16), Vector256.Load(xp + 48)).Store(xp + 48);
                Fma.MultiplyAdd(m3 * ampInv, Vector256.Load(ampScale + 24), Vector256.Load(xp + 56)).Store(xp + 56);
                Fma.MultiplyAdd(m4 * ampInv, Vector256.Load(ampScale + 32), Vector256.Load(xp + 64)).Store(xp + 64);
                Fma.MultiplyAdd(m5 * ampInv, Vector256.Load(ampScale + 40), Vector256.Load(xp + 72)).Store(xp + 72);
            }
        }
        else
        {
            for (int r = rowStart; r < rowEnd; r++)
            {
                float* xp = xInOut + r * 80;
                float* hp = h + r * 80;
                float* fa = ffnAng + r * 32;
                float* fm = ffnAmp + r * 48;

                float angSq = 0f;
                for (int j = 0; j < 32; j++)
                {
                    float v = hp[j] + fa[j];
                    angSq += v * v;
                }

                float angInv = 1f / MathF.Sqrt(angSq * inv32 + angEps);
                for (int j = 0; j < 32; j++)
                {
                    xp[j] += (hp[j] + fa[j]) * angInv * angScale[j];
                }

                float ampSq = 0f;
                for (int j = 0; j < 48; j++)
                {
                    float v = hp[32 + j] + fm[j];
                    ampSq += v * v;
                }

                float ampInv = 1f / MathF.Sqrt(ampSq * inv48 + ampEps);
                for (int j = 0; j < 48; j++)
                {
                    xp[32 + j] += (hp[32 + j] + fm[j]) * ampInv * ampScale[j];
                }
            }
        }
    }

    /// <summary>
    /// Fused ComplexFFN gating: takes proj [rows, 256] = [r(64), gr(64), i(64), gi(64)],
    /// computes mag = sqrt(gr^2 + gi^2 + 1e-9), LayerNorm(64, eps=1e-5), SiLU, and writes
    /// gated [rows, 128] = [r * gate, i * gate].
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ComplexFfnGate64(float* proj, float* lnW, float* lnB, float* dst, int rowStart, int rowEnd)
    {
        const float inv64 = 1f / 64f;
        const float eps = 1e-5f;
        const float magEps = 1e-9f;
        if (UseAvx512)
        {
            Vector512<float> epsV = Vector512.Create(magEps);
            Vector512<float> w0 = Vector512.Load(lnW + 0), w1 = Vector512.Load(lnW + 16);
            Vector512<float> w2 = Vector512.Load(lnW + 32), w3 = Vector512.Load(lnW + 48);
            Vector512<float> b0 = Vector512.Load(lnB + 0), b1 = Vector512.Load(lnB + 16);
            Vector512<float> b2 = Vector512.Load(lnB + 32), b3 = Vector512.Load(lnB + 48);

            for (int row = rowStart; row < rowEnd; row++)
            {
                float* p = proj + row * 256;
                float* gr = p + 64;
                float* gi = p + 192;
                Vector512<float> r0 = Vector512.Load(gr + 0), i0 = Vector512.Load(gi + 0);
                Vector512<float> r1 = Vector512.Load(gr + 16), i1 = Vector512.Load(gi + 16);
                Vector512<float> r2 = Vector512.Load(gr + 32), i2 = Vector512.Load(gi + 32);
                Vector512<float> r3 = Vector512.Load(gr + 48), i3 = Vector512.Load(gi + 48);
                Vector512<float> m0 = Avx512F.Sqrt(Avx512F.FusedMultiplyAdd(r0, r0, Avx512F.FusedMultiplyAdd(i0, i0, epsV)));
                Vector512<float> m1 = Avx512F.Sqrt(Avx512F.FusedMultiplyAdd(r1, r1, Avx512F.FusedMultiplyAdd(i1, i1, epsV)));
                Vector512<float> m2 = Avx512F.Sqrt(Avx512F.FusedMultiplyAdd(r2, r2, Avx512F.FusedMultiplyAdd(i2, i2, epsV)));
                Vector512<float> m3 = Avx512F.Sqrt(Avx512F.FusedMultiplyAdd(r3, r3, Avx512F.FusedMultiplyAdd(i3, i3, epsV)));

                Vector512<float> meanV = Vector512.Create(HorizontalSum512(m0 + m1 + m2 + m3) * inv64);
                Vector512<float> d0 = m0 - meanV, d1 = m1 - meanV, d2 = m2 - meanV, d3 = m3 - meanV;
                float var = HorizontalSum512(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) * inv64;
                Vector512<float> invStd = Vector512.Create(1f / MathF.Sqrt(var + eps));

                Vector512<float> g0 = Silu512(Avx512F.FusedMultiplyAdd(d0 * invStd, w0, b0));
                Vector512<float> g1 = Silu512(Avx512F.FusedMultiplyAdd(d1 * invStd, w1, b1));
                Vector512<float> g2 = Silu512(Avx512F.FusedMultiplyAdd(d2 * invStd, w2, b2));
                Vector512<float> g3 = Silu512(Avx512F.FusedMultiplyAdd(d3 * invStd, w3, b3));

                float* outRow = dst + row * 128;
                (Vector512.Load(p + 0) * g0).Store(outRow + 0);
                (Vector512.Load(p + 16) * g1).Store(outRow + 16);
                (Vector512.Load(p + 32) * g2).Store(outRow + 32);
                (Vector512.Load(p + 48) * g3).Store(outRow + 48);
                (Vector512.Load(p + 128) * g0).Store(outRow + 64);
                (Vector512.Load(p + 144) * g1).Store(outRow + 80);
                (Vector512.Load(p + 160) * g2).Store(outRow + 96);
                (Vector512.Load(p + 176) * g3).Store(outRow + 112);
            }
        }
        else if (UseAvx2Fma)
        {
            float* mag = stackalloc float[64];
            Vector256<float> epsV = Vector256.Create(magEps);
            for (int row = rowStart; row < rowEnd; row++)
            {
                float* p = proj + row * 256;
                float* gr = p + 64;
                float* gi = p + 192;
                Vector256<float> sumV = Vector256<float>.Zero;
                for (int j = 0; j < 64; j += 8)
                {
                    Vector256<float> vr = Vector256.Load(gr + j);
                    Vector256<float> vi = Vector256.Load(gi + j);
                    Vector256<float> m = Avx.Sqrt(Fma.MultiplyAdd(vr, vr, Fma.MultiplyAdd(vi, vi, epsV)));
                    m.Store(mag + j);
                    sumV += m;
                }

                Vector256<float> meanV = Vector256.Create(HorizontalSum256(sumV) * inv64);
                Vector256<float> varV = Vector256<float>.Zero;
                for (int j = 0; j < 64; j += 8)
                {
                    Vector256<float> d = Vector256.Load(mag + j) - meanV;
                    d.Store(mag + j);
                    varV = Fma.MultiplyAdd(d, d, varV);
                }

                Vector256<float> invStd = Vector256.Create(1f / MathF.Sqrt(HorizontalSum256(varV) * inv64 + eps));
                float* outRow = dst + row * 128;
                for (int j = 0; j < 64; j += 8)
                {
                    Vector256<float> d = Vector256.Load(mag + j) * invStd;
                    Vector256<float> g = Silu256(Fma.MultiplyAdd(d, Vector256.Load(lnW + j), Vector256.Load(lnB + j)));
                    (Vector256.Load(p + j) * g).Store(outRow + j);
                    (Vector256.Load(p + 128 + j) * g).Store(outRow + 64 + j);
                }
            }
        }
        else
        {
            float* mag = stackalloc float[64];
            for (int row = rowStart; row < rowEnd; row++)
            {
                float* p = proj + row * 256;
                float* gr = p + 64;
                float* gi = p + 192;
                float sum = 0f;
                for (int j = 0; j < 64; j++)
                {
                    float m = MathF.Sqrt(gr[j] * gr[j] + gi[j] * gi[j] + magEps);
                    mag[j] = m;
                    sum += m;
                }

                float mean = sum * inv64;
                float var = 0f;
                for (int j = 0; j < 64; j++)
                {
                    float d = mag[j] - mean;
                    mag[j] = d;
                    var += d * d;
                }

                float invStd = 1f / MathF.Sqrt(var * inv64 + eps);
                float* outRow = dst + row * 128;
                for (int j = 0; j < 64; j++)
                {
                    float x = mag[j] * invStd * lnW[j] + lnB[j];
                    float g = x / (1f + MathF.Exp(-x));
                    outRow[j] = p[j] * g;
                    outRow[64 + j] = p[128 + j] * g;
                }
            }
        }
    }

    /// <summary>
    /// Fused Time-GRU gate update across rows [rowStart..rowEnd], hidden=96, PyTorch gate order [r, z, n].
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void TimeGruGateUpdate96(
        float* inp288, float* hh288, float* prev96, float* next96, int rowStart, int rowEnd, bool applyLeakyRelu)
    {
        const float alpha = 0.01f;
        if (UseAvx512)
        {
            Vector512<float> alphaV = Vector512.Create(alpha);
            Vector512<float> zero = Vector512<float>.Zero;
            for (int row = rowStart; row < rowEnd; row++)
            {
                float* ip = inp288 + row * 288;
                float* hp = hh288 + row * 288;
                float* pp = prev96 + row * 96;
                float* np = next96 + row * 96;
                for (int j = 0; j < 96; j += 16)
                {
                    Vector512<float> r = Sigmoid512(Vector512.Load(ip + j) + Vector512.Load(hp + j));
                    Vector512<float> z = Sigmoid512(Vector512.Load(ip + 96 + j) + Vector512.Load(hp + 96 + j));
                    Vector512<float> cand = Tanh512(Avx512F.FusedMultiplyAdd(r, Vector512.Load(hp + 192 + j), Vector512.Load(ip + 192 + j)));
                    Vector512<float> prev = Vector512.Load(pp + j);
                    Vector512<float> nh = Avx512F.FusedMultiplyAdd(z, prev - cand, cand);
                    nh.Store(pp + j);
                    if (applyLeakyRelu)
                    {
                        nh = Vector512.ConditionalSelect(Vector512.GreaterThan(nh, zero), nh, nh * alphaV);
                    }

                    nh.Store(np + j);
                }
            }
        }
        else if (UseAvx2Fma)
        {
            Vector256<float> alphaV = Vector256.Create(alpha);
            Vector256<float> zero = Vector256<float>.Zero;
            for (int row = rowStart; row < rowEnd; row++)
            {
                float* ip = inp288 + row * 288;
                float* hp = hh288 + row * 288;
                float* pp = prev96 + row * 96;
                float* np = next96 + row * 96;
                for (int j = 0; j < 96; j += 8)
                {
                    Vector256<float> r = Sigmoid256(Vector256.Load(ip + j) + Vector256.Load(hp + j));
                    Vector256<float> z = Sigmoid256(Vector256.Load(ip + 96 + j) + Vector256.Load(hp + 96 + j));
                    Vector256<float> cand = Tanh256(Fma.MultiplyAdd(r, Vector256.Load(hp + 192 + j), Vector256.Load(ip + 192 + j)));
                    Vector256<float> prev = Vector256.Load(pp + j);
                    Vector256<float> nh = Fma.MultiplyAdd(z, prev - cand, cand);
                    nh.Store(pp + j);
                    if (applyLeakyRelu)
                    {
                        nh = Vector256.ConditionalSelect(Vector256.GreaterThan(nh, zero), nh, nh * alphaV);
                    }

                    nh.Store(np + j);
                }
            }
        }
        else
        {
            for (int row = rowStart; row < rowEnd; row++)
            {
                float* ip = inp288 + row * 288;
                float* hp = hh288 + row * 288;
                float* pp = prev96 + row * 96;
                float* np = next96 + row * 96;
                for (int j = 0; j < 96; j++)
                {
                    float r = 1f / (1f + MathF.Exp(-(ip[j] + hp[j])));
                    float z = 1f / (1f + MathF.Exp(-(ip[96 + j] + hp[96 + j])));
                    float cand = MathF.Tanh(ip[192 + j] + r * hp[192 + j]);
                    float nh = cand + z * (pp[j] - cand);
                    pp[j] = nh;
                    np[j] = applyLeakyRelu && nh < 0f ? nh * alpha : nh;
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HorizontalMax512(Vector512<float> v) => HorizontalMax256(Vector256.Max(v.GetLower(), v.GetUpper()));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HorizontalMax256(Vector256<float> v)
    {
        Vector128<float> m128 = Vector128.Max(v.GetLower(), v.GetUpper());
        Vector128<float> shuf = Sse3.IsSupported ? Sse3.MoveHighAndDuplicate(m128) : Vector128.Shuffle(m128, Vector128.Create(1, 1, 3, 3));
        m128 = Vector128.Max(m128, shuf);
        shuf = Sse.MoveHighToLow(shuf, m128);
        return Vector128.Max(m128, shuf).ToScalar();
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HorizontalSum512(Vector512<float> v) => HorizontalSum256(v.GetLower() + v.GetUpper());

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static float HorizontalSum256(Vector256<float> v)
    {
        Vector128<float> sum128 = v.GetLower() + v.GetUpper();
        Vector128<float> shuf = Sse3.IsSupported ? Sse3.MoveHighAndDuplicate(sum128) : Vector128.Shuffle(sum128, Vector128.Create(1, 1, 3, 3));
        Vector128<float> sums = sum128 + shuf;
        shuf = Sse.MoveHighToLow(shuf, sums);
        return (sums + shuf).ToScalar();
    }
}
