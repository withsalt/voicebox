using System.Diagnostics.CodeAnalysis;
using System.Runtime.InteropServices;

namespace VoiceBox.DNR.GRENet.Internal;

/// <summary>
/// Validated, pre-packed, 64-byte-aligned FP32 weights extracted directly from a bundled or
/// re-exported GRE-Net streaming ONNX graph. Returns null from <see cref="TryLoad"/> if the
/// ONNX model does not match the exact expected static 29-input GRE-Net architecture so the
/// factory can seamlessly fall back to ONNX Runtime.
/// </summary>
internal sealed unsafe class GRENetWeights : IDisposable
{
    internal sealed class NormParams
    {
        public float* AngGain; // [F, 16]
        public float* AmpGain; // [48]
        public float* AmpBias; // [48]
    }

    internal sealed class GateParams
    {
        public float* A2gW;  // packed [48, 16]
        public float* A2gB;  // [16]
        public float* SA2g;  // [F, 16]
        public float* G2aW;  // packed [16, 48]
        public float* G2aB;  // [48]
        public float* SG2a;  // [F, 48]
    }

    internal sealed class DenseBlockParams
    {
        public float*[] LevelAngW = new float*[4]; // packed K=96, N=(4-l)*64
        public float*[] LevelAmpW = new float*[4]; // packed K=144, N=(4-l)*96
        public float* AmpBiasAll;                  // [384]
        public NormParams[] Norms = new NormParams[4];
        public GateParams[] Gates = new GateParams[4];
    }

    internal sealed class TransformerBlockParams
    {
        // Time transformer
        public float* TAngScale1, TAmpScale1;
        public float* TAngScale2, TAmpScale2;
        public float* TAngScale3, TAmpScale3;
        public float* TQkvW;          // packed [80, 288]
        public float* TAttOutW;       // packed [96, 80]
        public float* TAttOutB;       // [80]
        public float* TGruWih0;       // packed [48, 288]
        public float* TGruBih0;       // [288]
        public float* TGruWih1;       // packed [96, 288]
        public float* TGruBih1;       // [288]
        public float* TGruWhh0;       // packed [96, 288]
        public float* TGruBhh0;       // [288]
        public float* TGruWhh1;       // packed [96, 288]
        public float* TGruBhh1;       // [288]
        public float* TAmpFfnOutW;    // packed [96, 48]
        public float* TAmpFfnOutB;    // [48]
        public float* TCffnW1;        // packed [128, 256]
        public float* TGateLnW;       // [64]
        public float* TGateLnB;       // [64]
        public float* TCffnW2;        // packed [128, 128]

        // Frequency transformer
        public float* FAngScale1, FAmpScale1;
        public float* FAngScale2, FAmpScale2;
        public float* FAngScale3, FAmpScale3;
        public float* FQkvW;          // packed [80, 288]
        public float* FAttOutW;       // packed [96, 80]
        public float* FAttOutB;       // [80]
        public float* FGruWih;        // packed [48, 576] (fwd 0..287, bwd 288..575)
        public float* FGruBihFolded;  // [576] (b_hh_z/r folded into b_ih_z/r)
        public float* FGruRFwd;       // [96, 288] (AVX-512) or [3, 96, 96] (others)
        public float* FGruRBwd;       // [96, 288] (AVX-512) or [3, 96, 96] (others)
        public float* FGruBhhNFwd;    // [96]
        public float* FGruBhhNBwd;    // [96]
        public float* FAmpFfnOutW;    // packed [192, 48]
        public float* FAmpFfnOutB;    // [48]
        public float* FCffnW1;        // packed [128, 256]
        public float* FGateLnW;       // [64]
        public float* FGateLnB;       // [64]
        public float* FCffnW2;        // packed [512, 32]
    }

    private static readonly string[] ExpectedInputNames =
    [
        "noisy_amp_t", "noisy_pha_t",
        "enc_cache_1", "enc_cache_2", "enc_cache_3", "enc_cache_4",
        "dec_cache_1", "dec_cache_2", "dec_cache_3", "dec_cache_4",
        "ts_k_cache_1", "ts_k_cache_2", "ts_k_cache_3", "ts_k_cache_4",
        "ts_v_cache_1", "ts_v_cache_2", "ts_v_cache_3", "ts_v_cache_4",
        "ts_attn_count", "ts_gru_cache",
        "ts_ang_in_history_1", "ts_ang_in_history_2", "ts_ang_in_history_3", "ts_ang_in_history_4",
        "ts_ang_mid_history_1", "ts_ang_mid_history_2", "ts_ang_mid_history_3", "ts_ang_mid_history_4",
        "norm_power_cache",
    ];

    private static readonly string[] ExpectedOutputNames =
    [
        "denoised_amp_t", "denoised_pha_t", "denoised_com_t",
        "enc_cache_1_out", "enc_cache_2_frame", "enc_cache_3_frame", "enc_cache_4_frame",
        "dec_cache_1_out", "dec_cache_2_frame", "dec_cache_3_frame", "dec_cache_4_frame",
        "ts_k_cache_1_frame", "ts_k_cache_2_frame", "ts_k_cache_3_frame", "ts_k_cache_4_frame",
        "ts_v_cache_1_frame", "ts_v_cache_2_frame", "ts_v_cache_3_frame", "ts_v_cache_4_frame",
        "ts_attn_count_out", "ts_gru_cache_out",
        "ts_ang_in_history_1_out", "ts_ang_in_history_2_out", "ts_ang_in_history_3_out", "ts_ang_in_history_4_out",
        "ts_ang_mid_history_1_out", "ts_ang_mid_history_2_out", "ts_ang_mid_history_3_out", "ts_ang_mid_history_4_out",
        "norm_power_cache_frame",
    ];

    private void* _arena;
    private bool _disposed;

    public float* AllPowerAdd;       // [705]
    public float* AllPriorPlusOff;   // [705]
    public float* NormEps;           // [64] (ang eps 16, amp eps 48)

    public float* HeadAngW;          // [2, 32] (row 0 = cos->32, row 1 = sin->32)
    public float* HeadAmpW;          // [48]
    public float* HeadAmpB;          // [48]
    public NormParams HeadNorm = new();

    public DenseBlockParams EncDense = new();

    public float* TailAngW;          // packed [96, 32]
    public float* TailAmpW;          // packed [144, 48]
    public float* TailAmpB;          // [48]
    public NormParams TailNorm = new();
    public GateParams TailGate = new();

    public TransformerBlockParams[] Blocks = new TransformerBlockParams[4];

    public DenseBlockParams DecDense = new();

    public float* UpAngW;            // packed [96, 64]
    public float* UpAmpW;            // packed [144, 96]
    public float* UpAmpB;            // [96]
    public NormParams UpNorm = new();
    public GateParams UpGate = new();

    public float* AngConvRealW;      // [64]
    public float* AngConvImagW;      // [64]
    public float* AmpConvW;          // [96]
    public float AmpConvBias;
    public int BiGruSplit;           // 1, 2, or 3 slices per direction (AVX-512)

    public static GRENetWeights? TryLoad(string modelPath, int biGruSplit = 1)
    {
        OnnxWeightReader.OnnxGraphData? graph = OnnxWeightReader.TryRead(modelPath);
        if (graph is null || !ValidateGraphSignature(graph))
        {
            return null;
        }

        // Collect anonymous MatMul weights and GRU weights in exact topological graph order.
        List<OnnxWeightReader.OnnxFloatTensor> anonMatMuls = [];
        List<(OnnxWeightReader.OnnxFloatTensor W, OnnxWeightReader.OnnxFloatTensor R, OnnxWeightReader.OnnxFloatTensor B)> grus = [];
        int mhaCount = 0;
        int skipRmsCount = 0;

        foreach (OnnxWeightReader.OnnxNodeInfo node in graph.Nodes)
        {
            if (node.OpType is "Conv" or "ConvTranspose")
            {
                return null;
            }

            if (node.OpType == "MultiHeadAttention")
            {
                mhaCount++;
            }
            else if (node.OpType == "SkipSimplifiedLayerNormalization")
            {
                skipRmsCount++;
            }
            else if (node.OpType == "MatMul" && node.Inputs.Count >= 2)
            {
                string weightName = node.Inputs[1];
                if (weightName.StartsWith("onnx::", StringComparison.Ordinal) &&
                    graph.FloatTensors.TryGetValue(weightName, out OnnxWeightReader.OnnxFloatTensor? mat))
                {
                    anonMatMuls.Add(mat);
                }
            }
            else if (node.OpType == "GRU" && node.Inputs.Count >= 4)
            {
                if (!graph.FloatTensors.TryGetValue(node.Inputs[1], out OnnxWeightReader.OnnxFloatTensor? w) ||
                    !graph.FloatTensors.TryGetValue(node.Inputs[2], out OnnxWeightReader.OnnxFloatTensor? r) ||
                    !graph.FloatTensors.TryGetValue(node.Inputs[3], out OnnxWeightReader.OnnxFloatTensor? b))
                {
                    return null;
                }

                grus.Add((w, r, b));
            }
        }

        if (mhaCount != 4 || skipRmsCount != 46 || grus.Count != 4 || anonMatMuls.Count != 20)
        {
            return null;
        }

        // Validate anonymous MatMul shapes.
        (int R, int C)[] expectedMatMulShapes =
        [
            (2, 32),
            (96, 64), (192, 64), (288, 64), (384, 64),
            (96, 32),
            (80, 288), (80, 288),
            (80, 288), (80, 288),
            (80, 288), (80, 288),
            (80, 288), (80, 288),
            (96, 64), (192, 64), (288, 64), (384, 64),
            (96, 64),
            (64, 2),
        ];
        for (int i = 0; i < expectedMatMulShapes.Length; i++)
        {
            if (!HasDims(anonMatMuls[i], expectedMatMulShapes[i].R, expectedMatMulShapes[i].C))
            {
                return null;
            }
        }

        for (int b = 0; b < 4; b++)
        {
            if (!HasDims(grus[b].W, 2, 288, 48) || !HasDims(grus[b].R, 2, 288, 96) || !HasDims(grus[b].B, 2, 576))
            {
                return null;
            }
        }

        // Fetch and validate all named tensors before allocating native memory.
        var t = graph.FloatTensors;
        if (!TryGet(t, "all_power_add", [1, 705], out float[]? allPowerAdd) ||
            !TryGet(t, "all_prior_plus_off", [1, 705], out float[]? allPriorPlusOff) ||
            !TryGet(t, "head_norm.eps", [1, 64], out float[]? headNormEps) ||
            !TryGet(t, "head_amp_w", [48, 1], out float[]? headAmpW) ||
            !TryGet(t, "head_amp_b", [48], out float[]? headAmpB) ||
            !TryGet(t, "tail_amp_w", [48, 144], out float[]? tailAmpW) ||
            !TryGet(t, "tail_amp_b", [48], out float[]? tailAmpB) ||
            !TryGet(t, "up_amp_w", [96, 144], out float[]? upAmpW) ||
            !TryGet(t, "up_amp_b", [96], out float[]? upAmpB) ||
            !TryGet(t, "amp_conv_w", [1, 96], out float[]? ampConvW) ||
            !TryGet(t, "amp_conv_b", [1], out float[]? ampConvB) ||
            !TryGet(t, "t_gru_w_hh", [8, 96, 288], out float[]? tGruWhh) ||
            !TryGet(t, "t_gru_b_hh", [8, 1, 288], out float[]? tGruBhh))
        {
            return null;
        }

        // Validate all block, norm, and gate tensors cleanly.
        if (!TryReadNorm(t, "head_norm", 201, out var headNormRaw) ||
            !TryReadNorm(t, "tail_norm", 101, out var tailNormRaw) ||
            !TryReadGate(t, "tail", 101, out var tailGateRaw) ||
            !TryReadNorm(t, "up_norm", 202, out var upNormRaw) ||
            !TryReadGate(t, "up", 202, out var upGateRaw))
        {
            return null;
        }

        var encAmpW = new float[4][];
        var encAmpB = new float[4][];
        var encNormsRaw = new (float[] AngGain, float[] AmpGain, float[] AmpBias)[4];
        var encGatesRaw = new (float[] A2gW, float[] A2gB, float[] SA2g, float[] G2aW, float[] G2aB, float[] SG2a)[4];
        var decAmpW = new float[4][];
        var decAmpB = new float[4][];
        var decNormsRaw = new (float[] AngGain, float[] AmpGain, float[] AmpBias)[4];
        var decGatesRaw = new (float[] A2gW, float[] A2gB, float[] SA2g, float[] G2aW, float[] G2aB, float[] SG2a)[4];

        for (int i = 0; i < 4; i++)
        {
            int ampK = (i + 1) * 144;
            if (!TryGet(t, $"enc_amp_w.{i}", [96, ampK], out encAmpW[i]!) ||
                !TryGet(t, $"enc_amp_b.{i}", [96], out encAmpB[i]!) ||
                !TryReadNorm(t, $"enc_norms.{i}", 201, out encNormsRaw[i]) ||
                !TryReadGateIndexed(t, "enc", i, 201, out encGatesRaw[i]) ||
                !TryGet(t, $"dec_amp_w.{i}", [96, ampK], out decAmpW[i]!) ||
                !TryGet(t, $"dec_amp_b.{i}", [96], out decAmpB[i]!) ||
                !TryReadNorm(t, $"dec_norms.{i}", 101, out decNormsRaw[i]) ||
                !TryReadGateIndexed(t, "dec", i, 101, out decGatesRaw[i]))
            {
                return null;
            }
        }

        var tsRaw = new TsBlockRaw[4];
        for (int b = 0; b < 4; b++)
        {
            string tp = $"net.TSTransformer.{b}.time_transformer";
            string fp = $"net.TSTransformer.{b}.freq_transformer";
            var raw = new TsBlockRaw();
            if (!TryGet(t, $"{tp}.merged1.angle_scale", [32], out raw.TAng1!) ||
                !TryGet(t, $"{tp}.merged1.amp_scale", [48], out raw.TAmp1!) ||
                !TryGet(t, $"{tp}.merged2.angle_scale", [32], out raw.TAng2!) ||
                !TryGet(t, $"{tp}.merged2.amp_scale", [48], out raw.TAmp2!) ||
                !TryGet(t, $"{tp}.merged3.angle_scale", [32], out raw.TAng3!) ||
                !TryGet(t, $"{tp}.merged3.amp_scale", [48], out raw.TAmp3!) ||
                !TryGet(t, $"{tp}.att.out", [80, 96], out raw.TAttOutW!) ||
                !TryGet(t, $"{tp}.att.out_bias", [80], out raw.TAttOutB!) ||
                !TryGet(t, $"{tp}.amp_ffn.gru.weight_ih_l0", [288, 48], out raw.TGruWih0!) ||
                !TryGet(t, $"{tp}.amp_ffn.gru.bias_ih_l0", [288], out raw.TGruBih0!) ||
                !TryGet(t, $"{tp}.amp_ffn.gru.weight_ih_l1", [288, 96], out raw.TGruWih1!) ||
                !TryGet(t, $"{tp}.amp_ffn.gru.bias_ih_l1", [288], out raw.TGruBih1!) ||
                !TryGet(t, $"{tp}.amp_ffn.linear.weight", [48, 96], out raw.TAmpOutW!) ||
                !TryGet(t, $"{tp}.amp_ffn.linear.bias", [48], out raw.TAmpOutB!) ||
                !TryGet(t, $"t_cffn_w1.{b}", [128, 256], out raw.TCffnW1!) ||
                !TryGet(t, $"{tp}.ang_ffn.gate_ln.weight", [64], out raw.TGateLnW!) ||
                !TryGet(t, $"{tp}.ang_ffn.gate_ln.bias", [64], out raw.TGateLnB!) ||
                !TryGet(t, $"t_cffn_w2.{b}", [128, 128], out raw.TCffnW2!) ||
                !TryGet(t, $"{fp}.merged1.angle_scale", [32], out raw.FAng1!) ||
                !TryGet(t, $"{fp}.merged1.amp_scale", [48], out raw.FAmp1!) ||
                !TryGet(t, $"{fp}.merged2.angle_scale", [32], out raw.FAng2!) ||
                !TryGet(t, $"{fp}.merged2.amp_scale", [48], out raw.FAmp2!) ||
                !TryGet(t, $"{fp}.merged3.angle_scale", [32], out raw.FAng3!) ||
                !TryGet(t, $"{fp}.merged3.amp_scale", [48], out raw.FAmp3!) ||
                !TryGet(t, $"{fp}.att.out", [80, 96], out raw.FAttOutW!) ||
                !TryGet(t, $"{fp}.att.out_bias", [80], out raw.FAttOutB!) ||
                !TryGet(t, $"{fp}.amp_ffn.linear.weight", [48, 192], out raw.FAmpOutW!) ||
                !TryGet(t, $"{fp}.amp_ffn.linear.bias", [48], out raw.FAmpOutB!) ||
                !TryGet(t, $"f_cffn_w1.{b}", [128, 256], out raw.FCffnW1!) ||
                !TryGet(t, $"{fp}.ang_ffn.gate_ln.weight", [64], out raw.FGateLnW!) ||
                !TryGet(t, $"{fp}.ang_ffn.gate_ln.bias", [64], out raw.FGateLnB!) ||
                !TryGet(t, $"f_cffn_w2.{b}", [512, 32], out raw.FCffnW2!))
            {
                return null;
            }

            tsRaw[b] = raw;
        }

        // Compute total 64-byte-aligned arena size with generous margin (all GRE-Net weights are ~8.5 MB).
        const int arenaFloats = 3 * 1024 * 1024;
        var weights = new GRENetWeights();
        weights._arena = NativeMemory.AlignedAlloc((nuint)arenaFloats * sizeof(float), 64);
        int cursor = 0;
        float* basePtr = (float*)weights._arena;

        float* Alloc(int count)
        {
            cursor = (cursor + 15) & ~15; // 64-byte align every block
            if (cursor + count > arenaFloats)
            {
                throw new InvalidOperationException("GRE-Net weight arena overflow.");
            }

            float* p = basePtr + cursor;
            cursor += count;
            return p;
        }

        float* CopyVec(ReadOnlySpan<float> src)
        {
            float* dst = Alloc(src.Length);
            src.CopyTo(new Span<float>(dst, src.Length));
            return dst;
        }

        float* PackGemm(ReadOnlySpan<float> src, int k, int n, bool srcTransposed)
        {
            int packedLen = GRENetSimdKernels.GetPackedLength(k, n);
            float* dst = Alloc(packedLen);
            GRENetSimdKernels.PackB(src, k, n, srcTransposed, new Span<float>(dst, packedLen));
            return dst;
        }

        NormParams CopyNorm((float[] AngGain, float[] AmpGain, float[] AmpBias) n) => new()
        {
            AngGain = CopyVec(n.AngGain),
            AmpGain = CopyVec(n.AmpGain),
            AmpBias = CopyVec(n.AmpBias),
        };

        GateParams CopyGate((float[] A2gW, float[] A2gB, float[] SA2g, float[] G2aW, float[] G2aB, float[] SG2a) g) => new()
        {
            A2gW = PackGemm(g.A2gW, 48, 16, true),
            A2gB = CopyVec(g.A2gB),
            SA2g = CopyVec(g.SA2g),
            G2aW = PackGemm(g.G2aW, 16, 48, true),
            G2aB = CopyVec(g.G2aB),
            SG2a = CopyVec(g.SG2a),
        };

        void BuildDenseBlock(
            DenseBlockParams dst, int angBaseIndex, float[][] ampWs, float[][] ampBs,
            (float[] AngGain, float[] AmpGain, float[] AmpBias)[] normsRaw,
            (float[] A2gW, float[] A2gB, float[] SA2g, float[] G2aW, float[] G2aB, float[] SG2a)[] gatesRaw)
        {
            // Reorganize weights by source level l = 0..3 -> destination layers i = l..3.
            for (int l = 0; l < 4; l++)
            {
                int destCount = 4 - l;
                int angN = destCount * 64;
                var angMat = new float[96 * angN];
                for (int d = 0; d < destCount; d++)
                {
                    int i = l + d;
                    int blk = i - l;
                    float[] srcAng = anonMatMuls[angBaseIndex + i].Data; // [(i+1)*96, 64]
                    for (int r = 0; r < 96; r++)
                    {
                        int srcOff = (blk * 96 + r) * 64;
                        int dstOff = r * angN + d * 64;
                        Array.Copy(srcAng, srcOff, angMat, dstOff, 64);
                    }
                }

                dst.LevelAngW[l] = PackGemm(angMat, 96, angN, false);

                int ampN = destCount * 96;
                var ampMat = new float[144 * ampN];
                for (int d = 0; d < destCount; d++)
                {
                    int i = l + d;
                    int blk = i - l;
                    int srcK = (i + 1) * 144;
                    float[] srcAmp = ampWs[i]; // [96, (i+1)*144]
                    for (int outCh = 0; outCh < 96; outCh++)
                    {
                        int srcRowOff = outCh * srcK + blk * 144;
                        for (int r = 0; r < 144; r++)
                        {
                            ampMat[r * ampN + d * 96 + outCh] = srcAmp[srcRowOff + r];
                        }
                    }
                }

                dst.LevelAmpW[l] = PackGemm(ampMat, 144, ampN, false);
                dst.Norms[l] = CopyNorm(normsRaw[l]);
                dst.Gates[l] = CopyGate(gatesRaw[l]);
            }

            float* biasAll = Alloc(384);
            for (int i = 0; i < 4; i++)
            {
                ampBs[i].AsSpan().CopyTo(new Span<float>(biasAll + i * 96, 96));
            }

            dst.AmpBiasAll = biasAll;
        }

        try
        {
            weights.AllPowerAdd = CopyVec(allPowerAdd);
            weights.AllPriorPlusOff = CopyVec(allPriorPlusOff);
            weights.NormEps = CopyVec(headNormEps);

            weights.HeadAngW = CopyVec(anonMatMuls[0].Data); // [2, 32]
            weights.HeadAmpW = CopyVec(headAmpW);            // [48]
            weights.HeadAmpB = CopyVec(headAmpB);            // [48]
            weights.HeadNorm = CopyNorm(headNormRaw);

            BuildDenseBlock(weights.EncDense, 1, encAmpW, encAmpB, encNormsRaw, encGatesRaw);

            weights.TailAngW = PackGemm(anonMatMuls[5].Data, 96, 32, false);
            weights.TailAmpW = PackGemm(tailAmpW, 144, 48, true);
            weights.TailAmpB = CopyVec(tailAmpB);
            weights.TailNorm = CopyNorm(tailNormRaw);
            weights.TailGate = CopyGate(tailGateRaw);

            for (int b = 0; b < 4; b++)
            {
                TsBlockRaw raw = tsRaw[b];
                var bp = new TransformerBlockParams
                {
                    TAngScale1 = CopyVec(raw.TAng1),
                    TAmpScale1 = CopyVec(raw.TAmp1),
                    TAngScale2 = CopyVec(raw.TAng2),
                    TAmpScale2 = CopyVec(raw.TAmp2),
                    TAngScale3 = CopyVec(raw.TAng3),
                    TAmpScale3 = CopyVec(raw.TAmp3),
                    TQkvW = PackGemm(anonMatMuls[6 + 2 * b].Data, 80, 288, false),
                    TAttOutW = PackGemm(raw.TAttOutW, 96, 80, true),
                    TAttOutB = CopyVec(raw.TAttOutB),
                    TGruWih0 = PackGemm(raw.TGruWih0, 48, 288, true),
                    TGruBih0 = CopyVec(raw.TGruBih0),
                    TGruWih1 = PackGemm(raw.TGruWih1, 96, 288, true),
                    TGruBih1 = CopyVec(raw.TGruBih1),
                    TGruWhh0 = PackGemm(tGruWhh.AsSpan((2 * b + 0) * (96 * 288), 96 * 288), 96, 288, false),
                    TGruBhh0 = CopyVec(tGruBhh.AsSpan((2 * b + 0) * 288, 288)),
                    TGruWhh1 = PackGemm(tGruWhh.AsSpan((2 * b + 1) * (96 * 288), 96 * 288), 96, 288, false),
                    TGruBhh1 = CopyVec(tGruBhh.AsSpan((2 * b + 1) * 288, 288)),
                    TAmpFfnOutW = PackGemm(raw.TAmpOutW, 96, 48, true),
                    TAmpFfnOutB = CopyVec(raw.TAmpOutB),
                    TCffnW1 = PackGemm(raw.TCffnW1, 128, 256, false),
                    TGateLnW = CopyVec(raw.TGateLnW),
                    TGateLnB = CopyVec(raw.TGateLnB),
                    TCffnW2 = PackGemm(raw.TCffnW2, 128, 128, false),

                    FAngScale1 = CopyVec(raw.FAng1),
                    FAmpScale1 = CopyVec(raw.FAmp1),
                    FAngScale2 = CopyVec(raw.FAng2),
                    FAmpScale2 = CopyVec(raw.FAmp2),
                    FAngScale3 = CopyVec(raw.FAng3),
                    FAmpScale3 = CopyVec(raw.FAmp3),
                    FQkvW = PackGemm(anonMatMuls[7 + 2 * b].Data, 80, 288, false),
                    FAttOutW = PackGemm(raw.FAttOutW, 96, 80, true),
                    FAttOutB = CopyVec(raw.FAttOutB),
                    FAmpFfnOutW = PackGemm(raw.FAmpOutW, 192, 48, true),
                    FAmpFfnOutB = CopyVec(raw.FAmpOutB),
                    FCffnW1 = PackGemm(raw.FCffnW1, 128, 256, false),
                    FGateLnW = CopyVec(raw.FGateLnW),
                    FGateLnB = CopyVec(raw.FGateLnB),
                    FCffnW2 = PackGemm(raw.FCffnW2, 512, 32, false),
                };

                // Pack bidirectional Frequency GRU weights (W [2, 288, 48], R [2, 288, 96], B [2, 576]).
                float[] gruW = grus[b].W.Data;
                float[] gruR = grus[b].R.Data;
                float[] gruB = grus[b].B.Data;

                // Combine W[0] and W[1] into [576, 48] and pack for [101, 48] @ [48, 576].
                bp.FGruWih = PackGemm(gruW, 48, 576, true);

                float* bihFolded = Alloc(576);
                float* bhhNFwd = Alloc(96);
                float* bhhNBwd = Alloc(96);
                for (int d = 0; d < 2; d++)
                {
                    int srcOff = d * 576;
                    int dstOff = d * 288;
                    for (int j = 0; j < 192; j++)
                    {
                        // Fold b_hh_z and b_hh_r into b_ih_z and b_ih_r.
                        bihFolded[dstOff + j] = gruB[srcOff + j] + gruB[srcOff + 288 + j];
                    }

                    for (int j = 0; j < 96; j++)
                    {
                        bihFolded[dstOff + 192 + j] = gruB[srcOff + 192 + j];
                        (d == 0 ? bhhNFwd : bhhNBwd)[j] = gruB[srcOff + 480 + j];
                    }
                }

                bp.FGruBihFolded = bihFolded;
                bp.FGruBhhNFwd = bhhNFwd;
                bp.FGruBhhNBwd = bhhNBwd;

                bp.FGruRFwd = PackFreqGruR(gruR.AsSpan(0, 288 * 96), Alloc(96 * 288), biGruSplit);
                bp.FGruRBwd = PackFreqGruR(gruR.AsSpan(288 * 96, 288 * 96), Alloc(96 * 288), biGruSplit);
                weights.Blocks[b] = bp;
            }

            weights.BiGruSplit = GRENetSimdKernels.UseAvx512 && (biGruSplit == 2 || biGruSplit == 3) ? biGruSplit : 1;

            BuildDenseBlock(weights.DecDense, 14, decAmpW, decAmpB, decNormsRaw, decGatesRaw);

            weights.UpAngW = PackGemm(anonMatMuls[18].Data, 96, 64, false);
            weights.UpAmpW = PackGemm(upAmpW, 144, 96, true);
            weights.UpAmpB = CopyVec(upAmpB);
            weights.UpNorm = CopyNorm(upNormRaw);
            weights.UpGate = CopyGate(upGateRaw);

            // Split ang_conv_w^T [64, 2] into contiguous real[64] and imag[64] dot-product vectors.
            float[] angConv = anonMatMuls[19].Data;
            weights.AngConvRealW = Alloc(64);
            weights.AngConvImagW = Alloc(64);
            for (int k = 0; k < 64; k++)
            {
                weights.AngConvRealW[k] = angConv[k * 2];
                weights.AngConvImagW[k] = angConv[k * 2 + 1];
            }

            weights.AmpConvW = CopyVec(ampConvW);
            weights.AmpConvBias = ampConvB[0];
            return weights;
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        if (_arena is not null)
        {
            NativeMemory.AlignedFree(_arena);
            _arena = null;
        }
    }

    private static float* PackFreqGruR(ReadOnlySpan<float> srcR, float* dst, int biGruSplit)
    {
        // srcR is [288, 96] (row-major [gateOut, hIn]).
        if (GRENetSimdKernels.UseAvx512 && biGruSplit == 3)
        {
            // 3 contiguous [96, 96] slices (each slice = 32 hidden units x 3 gates = 36.8 KB, fits in L1D cache).
            for (int s = 0; s < 3; s++)
            {
                int hOff = s * 32;
                float* sliceDst = dst + s * (96 * 96);
                for (int k = 0; k < 96; k++)
                {
                    for (int j = 0; j < 32; j++)
                    {
                        sliceDst[k * 96 + j] = srcR[(hOff + j) * 96 + k];
                        sliceDst[k * 96 + 32 + j] = srcR[(96 + hOff + j) * 96 + k];
                        sliceDst[k * 96 + 64 + j] = srcR[(192 + hOff + j) * 96 + k];
                    }
                }
            }
        }
        else if (GRENetSimdKernels.UseAvx512 && biGruSplit == 2)
        {
            // 2 contiguous [96, 144] slices (each slice = 48 hidden units x 3 gates = 55.3 KB).
            for (int s = 0; s < 2; s++)
            {
                int hOff = s * 48;
                float* sliceDst = dst + s * (96 * 144);
                for (int k = 0; k < 96; k++)
                {
                    for (int j = 0; j < 48; j++)
                    {
                        sliceDst[k * 144 + j] = srcR[(hOff + j) * 96 + k];
                        sliceDst[k * 144 + 48 + j] = srcR[(96 + hOff + j) * 96 + k];
                        sliceDst[k * 144 + 96 + j] = srcR[(192 + hOff + j) * 96 + k];
                    }
                }
            }
        }
        else if (GRENetSimdKernels.UseAvx512)
        {
            // AVX-512 single-thread-per-direction uses [96, 288] so all 288 outputs stay in 18 ZMM registers across k=0..95.
            for (int k = 0; k < 96; k++)
            {
                for (int j = 0; j < 288; j++)
                {
                    dst[k * 288 + j] = srcR[j * 96 + k];
                }
            }
        }
        else
        {
            // AVX2 / NEON / Scalar uses [3, 96, 96] (z, r, n blocks) so each 96-wide gate fits in 12 YMM registers.
            for (int g = 0; g < 3; g++)
            {
                int dstBase = g * (96 * 96);
                int srcGateBase = g * 96;
                for (int k = 0; k < 96; k++)
                {
                    for (int j = 0; j < 96; j++)
                    {
                        dst[dstBase + k * 96 + j] = srcR[(srcGateBase + j) * 96 + k];
                    }
                }
            }
        }

        return dst;
    }

    private static bool ValidateGraphSignature(OnnxWeightReader.OnnxGraphData graph)
    {
        if (graph.InputNames.Count != ExpectedInputNames.Length || graph.OutputNames.Count != ExpectedOutputNames.Length)
        {
            return false;
        }

        for (int i = 0; i < ExpectedInputNames.Length; i++)
        {
            if (!string.Equals(graph.InputNames[i], ExpectedInputNames[i], StringComparison.Ordinal))
            {
                return false;
            }
        }

        for (int i = 0; i < ExpectedOutputNames.Length; i++)
        {
            if (!string.Equals(graph.OutputNames[i], ExpectedOutputNames[i], StringComparison.Ordinal))
            {
                return false;
            }
        }

        return true;
    }

    private static bool HasDims(OnnxWeightReader.OnnxFloatTensor tensor, params long[] expected)
    {
        if (tensor.Dims.Length != expected.Length)
        {
            return false;
        }

        for (int i = 0; i < expected.Length; i++)
        {
            if (tensor.Dims[i] != expected[i])
            {
                return false;
            }
        }

        return true;
    }

    private static bool TryGet(
        Dictionary<string, OnnxWeightReader.OnnxFloatTensor> tensors,
        string name,
        long[] expectedDims,
        [NotNullWhen(true)] out float[]? data)
    {
        if (!tensors.TryGetValue(name, out OnnxWeightReader.OnnxFloatTensor? tensor) || tensor is null || !HasDims(tensor, expectedDims))
        {
            data = null;
            return false;
        }

        data = tensor.Data;
        return true;
    }

    private static bool TryReadNorm(
        Dictionary<string, OnnxWeightReader.OnnxFloatTensor> t, string prefix, int fBins,
        out (float[] AngGain, float[] AmpGain, float[] AmpBias) norm)
    {
        if (TryGet(t, $"{prefix}.ang_gain", [fBins, 16], out float[]? angGain) &&
            TryGet(t, $"{prefix}.amp_gain", [1, 48], out float[]? ampGain) &&
            TryGet(t, $"{prefix}.amp_bias", [1, 48], out float[]? ampBias))
        {
            norm = (angGain!, ampGain!, ampBias!);
            return true;
        }

        norm = default;
        return false;
    }

    private static bool TryReadGate(
        Dictionary<string, OnnxWeightReader.OnnxFloatTensor> t, string prefix, int fBins,
        out (float[] A2gW, float[] A2gB, float[] SA2g, float[] G2aW, float[] G2aB, float[] SG2a) gate)
    {
        if (TryGet(t, $"{prefix}_a2g_w", [16, 48], out float[]? a2gW) &&
            TryGet(t, $"{prefix}_a2g_b", [16], out float[]? a2gB) &&
            TryGet(t, $"{prefix}_s_a2g", [fBins, 16], out float[]? sA2g) &&
            TryGet(t, $"{prefix}_g2a_w", [48, 16], out float[]? g2aW) &&
            TryGet(t, $"{prefix}_g2a_b", [48], out float[]? g2aB) &&
            TryGet(t, $"{prefix}_s_g2a", [fBins, 48], out float[]? sG2a))
        {
            gate = (a2gW!, a2gB!, sA2g!, g2aW!, g2aB!, sG2a!);
            return true;
        }

        gate = default;
        return false;
    }

    private static bool TryReadGateIndexed(
        Dictionary<string, OnnxWeightReader.OnnxFloatTensor> t, string prefix, int index, int fBins,
        out (float[] A2gW, float[] A2gB, float[] SA2g, float[] G2aW, float[] G2aB, float[] SG2a) gate)
    {
        if (TryGet(t, $"{prefix}_a2g_w.{index}", [16, 48], out float[]? a2gW) &&
            TryGet(t, $"{prefix}_a2g_b.{index}", [16], out float[]? a2gB) &&
            TryGet(t, $"{prefix}_s_a2g.{index}", [fBins, 16], out float[]? sA2g) &&
            TryGet(t, $"{prefix}_g2a_w.{index}", [48, 16], out float[]? g2aW) &&
            TryGet(t, $"{prefix}_g2a_b.{index}", [48], out float[]? g2aB) &&
            TryGet(t, $"{prefix}_s_g2a.{index}", [fBins, 48], out float[]? sG2a))
        {
            gate = (a2gW!, a2gB!, sA2g!, g2aW!, g2aB!, sG2a!);
            return true;
        }

        gate = default;
        return false;
    }

    private sealed class TsBlockRaw
    {
        public float[] TAng1 = null!, TAmp1 = null!, TAng2 = null!, TAmp2 = null!, TAng3 = null!, TAmp3 = null!;
        public float[] TAttOutW = null!, TAttOutB = null!;
        public float[] TGruWih0 = null!, TGruBih0 = null!, TGruWih1 = null!, TGruBih1 = null!;
        public float[] TAmpOutW = null!, TAmpOutB = null!;
        public float[] TCffnW1 = null!, TGateLnW = null!, TGateLnB = null!, TCffnW2 = null!;
        public float[] FAng1 = null!, FAmp1 = null!, FAng2 = null!, FAmp2 = null!, FAng3 = null!, FAmp3 = null!;
        public float[] FAttOutW = null!, FAttOutB = null!;
        public float[] FAmpOutW = null!, FAmpOutB = null!;
        public float[] FCffnW1 = null!, FGateLnW = null!, FGateLnB = null!, FCffnW2 = null!;
    }
}
