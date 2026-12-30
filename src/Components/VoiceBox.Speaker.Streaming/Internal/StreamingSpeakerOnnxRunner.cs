using System.Buffers;
using Microsoft.ML.OnnxRuntime;
using VoiceBox.Core.Onnx;
using VoiceBox.Speaker.Streaming.Models;

namespace VoiceBox.Speaker.Streaming.Internal;

/// <summary>
/// ONNX Runtime wrapper for the single dynamic <c>stream_sv_encoder.onnx</c> graph. Pre-binds
/// zero-allocation pinned <see cref="OrtIoBinding"/> slots for hot causal chunk geometries
/// (<c>batch=1/2</c>, <c>T=8/12</c> frames = 80/120ms) while supporting arbitrary dynamic lengths
/// via pooled buffers for offline enrollment and variable first chunks.
/// </summary>
internal sealed class StreamingSpeakerOnnxRunner : IDisposable
{
    private const string FbankInputName = "fbank_chunk";
    private const string CacheInputName = "cache_in";
    private const string HOutputName = "h";
    private const string WOutputName = "w";
    private const string QOutputName = "q_prob";
    private const string CacheOutputName = "cache_out";
    private static readonly string[] InputNames = [FbankInputName, CacheInputName];
    private static readonly string[] OutputNames = [HOutputName, WOutputName, QOutputName, CacheOutputName];

    private readonly SessionOptions _sessionOptions;
    private readonly InferenceSession _session;
    private readonly RunOptions _runOptions;
    private readonly bool _useCpuIoBinding;
    private readonly int _featureDim;
    private readonly int _frameDim;
    private readonly int _cacheFloats;
    private readonly Dictionary<(int Batch, int Frames), FixedSlot> _fixedSlots = [];
    private bool _disposed;

    public StreamingSpeakerOnnxRunner(string modelPath, StreamingSpeakerOptions options, StreamingSpeakerModelConfig config)
    {
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Streaming speaker encoder ONNX not found: {modelPath}", modelPath);

        _featureDim = config.FeatureDimension;
        _frameDim = config.FrameEmbeddingDimension;
        _cacheFloats = config.CacheFloatCount;
        _useCpuIoBinding = options.ExecutionProvider == OnnxExecutionProvider.Cpu && options.SessionOptionsFactory is null;

        SessionOptions? sessionOptions = null;
        InferenceSession? session = null;
        RunOptions? runOptions = null;
        try
        {
            sessionOptions = OnnxSessionFactory.Create(options, SessionPurpose.Dynamic);
            session = new InferenceSession(modelPath, sessionOptions);
            ValidateContract(session, config, modelPath);
            runOptions = new RunOptions();

            _sessionOptions = sessionOptions;
            _session = session;
            _runOptions = runOptions;
        }
        catch
        {
            runOptions?.Dispose();
            session?.Dispose();
            sessionOptions?.Dispose();
            throw;
        }
    }

    /// <summary>Executes single-stream causal inference (<c>batch=1</c>) and updates <paramref name="cacheInOut"/> in place.</summary>
    public void RunSingle(ReadOnlySpan<float> fbankFrames, int frames, Span<float> cacheInOut, Span<float> dstH, Span<float> dstW, Span<float> dstQ)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int steps = frames / 2;
        if (steps <= 0 || (frames & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(frames), frames, "frames must be a positive even integer.");

        if (IsHotFixedShape(batch: 1, frames))
        {
            FixedSlot slot = GetOrCreateSlot(batch: 1, frames);
            fbankFrames.Slice(0, frames * _featureDim).CopyTo(slot.Fbank);
            cacheInOut.Slice(0, _cacheFloats).CopyTo(slot.CacheIn);
            ExecuteSlot(slot);
            slot.H.AsSpan(0, steps * _frameDim).CopyTo(dstH);
            slot.W.AsSpan(0, steps * _frameDim).CopyTo(dstW);
            slot.Q.AsSpan(0, steps).CopyTo(dstQ);
            slot.CacheOut.AsSpan(0, _cacheFloats).CopyTo(cacheInOut);
            return;
        }

        RunDynamic(batch: 1, frames, fbankFrames, cacheInOut, dstH, dstW, dstQ, cacheInOut);
    }

    /// <summary>Executes synchronized dual-stream <c>batch=2</c> causal inference and updates both caches in place.</summary>
    public void RunBatch2(
        ReadOnlySpan<float> fbank0,
        ReadOnlySpan<float> fbank1,
        int frames,
        Span<float> cache0,
        Span<float> cache1,
        Span<float> dstH0,
        Span<float> dstW0,
        Span<float> dstQ0,
        Span<float> dstH1,
        Span<float> dstW1,
        Span<float> dstQ1)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int steps = frames / 2;
        if (steps <= 0 || (frames & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(frames), frames, "frames must be a positive even integer.");

        int fbLen = frames * _featureDim;
        int hwLen = steps * _frameDim;
        if (IsHotFixedShape(batch: 2, frames))
        {
            FixedSlot slot = GetOrCreateSlot(batch: 2, frames);
            fbank0.Slice(0, fbLen).CopyTo(slot.Fbank.AsSpan(0, fbLen));
            fbank1.Slice(0, fbLen).CopyTo(slot.Fbank.AsSpan(fbLen, fbLen));
            cache0.Slice(0, _cacheFloats).CopyTo(slot.CacheIn.AsSpan(0, _cacheFloats));
            cache1.Slice(0, _cacheFloats).CopyTo(slot.CacheIn.AsSpan(_cacheFloats, _cacheFloats));
            ExecuteSlot(slot);
            slot.H.AsSpan(0, hwLen).CopyTo(dstH0);
            slot.H.AsSpan(hwLen, hwLen).CopyTo(dstH1);
            slot.W.AsSpan(0, hwLen).CopyTo(dstW0);
            slot.W.AsSpan(hwLen, hwLen).CopyTo(dstW1);
            slot.Q.AsSpan(0, steps).CopyTo(dstQ0);
            slot.Q.AsSpan(steps, steps).CopyTo(dstQ1);
            slot.CacheOut.AsSpan(0, _cacheFloats).CopyTo(cache0);
            slot.CacheOut.AsSpan(_cacheFloats, _cacheFloats).CopyTo(cache1);
            return;
        }

        float[] rentedFb = ArrayPool<float>.Shared.Rent(fbLen * 2);
        float[] rentedCache = ArrayPool<float>.Shared.Rent(_cacheFloats * 2);
        float[] rentedH = ArrayPool<float>.Shared.Rent(hwLen * 2);
        float[] rentedW = ArrayPool<float>.Shared.Rent(hwLen * 2);
        float[] rentedQ = ArrayPool<float>.Shared.Rent(steps * 2);
        try
        {
            fbank0.Slice(0, fbLen).CopyTo(rentedFb.AsSpan(0, fbLen));
            fbank1.Slice(0, fbLen).CopyTo(rentedFb.AsSpan(fbLen, fbLen));
            cache0.Slice(0, _cacheFloats).CopyTo(rentedCache.AsSpan(0, _cacheFloats));
            cache1.Slice(0, _cacheFloats).CopyTo(rentedCache.AsSpan(_cacheFloats, _cacheFloats));

            RunDynamic(batch: 2, frames, rentedFb.AsSpan(0, fbLen * 2), rentedCache.AsSpan(0, _cacheFloats * 2), rentedH, rentedW, rentedQ, rentedCache);

            rentedH.AsSpan(0, hwLen).CopyTo(dstH0);
            rentedH.AsSpan(hwLen, hwLen).CopyTo(dstH1);
            rentedW.AsSpan(0, hwLen).CopyTo(dstW0);
            rentedW.AsSpan(hwLen, hwLen).CopyTo(dstW1);
            rentedQ.AsSpan(0, steps).CopyTo(dstQ0);
            rentedQ.AsSpan(steps, steps).CopyTo(dstQ1);
            rentedCache.AsSpan(0, _cacheFloats).CopyTo(cache0);
            rentedCache.AsSpan(_cacheFloats, _cacheFloats).CopyTo(cache1);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(rentedQ);
            ArrayPool<float>.Shared.Return(rentedW);
            ArrayPool<float>.Shared.Return(rentedH);
            ArrayPool<float>.Shared.Return(rentedCache);
            ArrayPool<float>.Shared.Return(rentedFb);
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        foreach (FixedSlot slot in _fixedSlots.Values)
            slot.Dispose();
        _fixedSlots.Clear();
        _runOptions.Dispose();
        _session.Dispose();
        _sessionOptions.Dispose();
    }

    private static bool IsHotFixedShape(int batch, int frames) => (batch is 1 or 2) && (frames is 8 or 12);

    private FixedSlot GetOrCreateSlot(int batch, int frames)
    {
        if (_fixedSlots.TryGetValue((batch, frames), out FixedSlot? slot))
            return slot;
        slot = new FixedSlot(_session, _useCpuIoBinding, batch, frames, _featureDim, _frameDim, _cacheFloats);
        _fixedSlots[(batch, frames)] = slot;
        return slot;
    }

    private void ExecuteSlot(FixedSlot slot)
    {
        if (slot.Binding is not null)
            _session.RunWithBinding(_runOptions, slot.Binding);
        else
            _session.Run(_runOptions, InputNames, slot.Inputs, OutputNames, slot.Outputs);
    }

    private void RunDynamic(
        int batch,
        int frames,
        ReadOnlySpan<float> fbank,
        ReadOnlySpan<float> cacheIn,
        Span<float> dstH,
        Span<float> dstW,
        Span<float> dstQ,
        Span<float> dstCacheOut)
    {
        int steps = frames / 2;
        int fbLen = checked(batch * frames * _featureDim);
        int cLen = checked(batch * _cacheFloats);
        int hwLen = checked(batch * steps * _frameDim);
        int qLen = checked(batch * steps);

        float[] fbArr = ArrayPool<float>.Shared.Rent(fbLen);
        float[] cInArr = ArrayPool<float>.Shared.Rent(cLen);
        float[] hArr = ArrayPool<float>.Shared.Rent(hwLen);
        float[] wArr = ArrayPool<float>.Shared.Rent(hwLen);
        float[] qArr = ArrayPool<float>.Shared.Rent(qLen);
        float[] cOutArr = ArrayPool<float>.Shared.Rent(cLen);
        try
        {
            fbank.Slice(0, fbLen).CopyTo(fbArr);
            cacheIn.Slice(0, cLen).CopyTo(cInArr);

            using OrtValue fbVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, fbArr.AsMemory(0, fbLen), [batch, frames, _featureDim]);
            using OrtValue cInVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, cInArr.AsMemory(0, cLen), [batch, _cacheFloats]);
            using OrtValue hVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, hArr.AsMemory(0, hwLen), [batch, steps, _frameDim]);
            using OrtValue wVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, wArr.AsMemory(0, hwLen), [batch, steps, _frameDim]);
            using OrtValue qVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, qArr.AsMemory(0, qLen), [batch, steps]);
            using OrtValue cOutVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, cOutArr.AsMemory(0, cLen), [batch, _cacheFloats]);

            _session.Run(_runOptions, InputNames, [fbVal, cInVal], OutputNames, [hVal, wVal, qVal, cOutVal]);

            hArr.AsSpan(0, hwLen).CopyTo(dstH);
            wArr.AsSpan(0, hwLen).CopyTo(dstW);
            qArr.AsSpan(0, qLen).CopyTo(dstQ);
            cOutArr.AsSpan(0, cLen).CopyTo(dstCacheOut);
        }
        finally
        {
            ArrayPool<float>.Shared.Return(cOutArr);
            ArrayPool<float>.Shared.Return(qArr);
            ArrayPool<float>.Shared.Return(wArr);
            ArrayPool<float>.Shared.Return(hArr);
            ArrayPool<float>.Shared.Return(cInArr);
            ArrayPool<float>.Shared.Return(fbArr);
        }
    }

    private static void ValidateContract(InferenceSession session, StreamingSpeakerModelConfig config, string modelPath)
    {
        RequireTensor(session.InputMetadata, FbankInputName, expectedRank: 3, lastDim: config.FeatureDimension, "input", modelPath);
        RequireTensor(session.InputMetadata, CacheInputName, expectedRank: 2, lastDim: config.CacheFloatCount, "input", modelPath);
        RequireTensor(session.OutputMetadata, HOutputName, expectedRank: 3, lastDim: config.FrameEmbeddingDimension, "output", modelPath);
        RequireTensor(session.OutputMetadata, WOutputName, expectedRank: 3, lastDim: config.FrameEmbeddingDimension, "output", modelPath);
        RequireTensor(session.OutputMetadata, QOutputName, expectedRank: 2, lastDim: -1, "output", modelPath);
        RequireTensor(session.OutputMetadata, CacheOutputName, expectedRank: 2, lastDim: config.CacheFloatCount, "output", modelPath);
    }

    private static void RequireTensor(IReadOnlyDictionary<string, NodeMetadata> meta, string name, int expectedRank, int lastDim, string kind, string path)
    {
        if (!meta.TryGetValue(name, out NodeMetadata? node))
            throw new InvalidOperationException($"Streaming speaker {kind} '{name}' is missing in '{path}'.");
        if (node.ElementType != typeof(float) || node.Dimensions.Length != expectedRank)
            throw new InvalidOperationException($"Streaming speaker {kind} '{name}' must be rank-{expectedRank} float32 in '{path}'.");
        if (lastDim > 0 && node.Dimensions[^1] > 0 && node.Dimensions[^1] != lastDim)
            throw new InvalidOperationException($"Streaming speaker {kind} '{name}' trailing dim {node.Dimensions[^1]} != {lastDim} in '{path}'.");
    }

    private sealed class FixedSlot : IDisposable
    {
        public readonly float[] Fbank;
        public readonly float[] CacheIn;
        public readonly float[] H;
        public readonly float[] W;
        public readonly float[] Q;
        public readonly float[] CacheOut;
        public readonly OrtValue[] Inputs;
        public readonly OrtValue[] Outputs;
        public readonly OrtIoBinding? Binding;

        public FixedSlot(InferenceSession session, bool useIoBinding, int batch, int frames, int featureDim, int frameDim, int cacheFloats)
        {
            int steps = frames / 2;
            Fbank = new float[checked(batch * frames * featureDim)];
            CacheIn = new float[checked(batch * cacheFloats)];
            H = new float[checked(batch * steps * frameDim)];
            W = new float[checked(batch * steps * frameDim)];
            Q = new float[checked(batch * steps)];
            CacheOut = new float[checked(batch * cacheFloats)];

            OrtValue? fbVal = null;
            OrtValue? cInVal = null;
            OrtValue? hVal = null;
            OrtValue? wVal = null;
            OrtValue? qVal = null;
            OrtValue? cOutVal = null;
            OrtIoBinding? binding = null;
            try
            {
                fbVal = OrtValue.CreateTensorValueFromMemory(Fbank, [batch, frames, featureDim]);
                cInVal = OrtValue.CreateTensorValueFromMemory(CacheIn, [batch, cacheFloats]);
                hVal = OrtValue.CreateTensorValueFromMemory(H, [batch, steps, frameDim]);
                wVal = OrtValue.CreateTensorValueFromMemory(W, [batch, steps, frameDim]);
                qVal = OrtValue.CreateTensorValueFromMemory(Q, [batch, steps]);
                cOutVal = OrtValue.CreateTensorValueFromMemory(CacheOut, [batch, cacheFloats]);

                if (useIoBinding)
                {
                    binding = session.CreateIoBinding();
                    binding.BindInput(FbankInputName, fbVal);
                    binding.BindInput(CacheInputName, cInVal);
                    binding.BindOutput(HOutputName, hVal);
                    binding.BindOutput(WOutputName, wVal);
                    binding.BindOutput(QOutputName, qVal);
                    binding.BindOutput(CacheOutputName, cOutVal);
                }

                Inputs = [fbVal, cInVal];
                Outputs = [hVal, wVal, qVal, cOutVal];
                Binding = binding;
            }
            catch
            {
                binding?.Dispose();
                cOutVal?.Dispose();
                qVal?.Dispose();
                wVal?.Dispose();
                hVal?.Dispose();
                cInVal?.Dispose();
                fbVal?.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            Binding?.Dispose();
            for (int i = 0; i < Outputs.Length; i++)
                Outputs[i].Dispose();
            for (int i = 0; i < Inputs.Length; i++)
                Inputs[i].Dispose();
        }
    }
}
