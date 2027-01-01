using System.Buffers;
using Microsoft.ML.OnnxRuntime;
using VoiceBox.Core.Onnx;
using VoiceBox.Speaker.Streaming.Models;

namespace VoiceBox.Speaker.Streaming.Internal;

/// <summary>
/// ONNX Runtime wrapper for the single dynamic <c>stream_sv_encoder.onnx</c> graph. Uses shared
/// POH-pinned IO buffers and lazily cached <see cref="OrtIoBinding"/> slots across all hot streaming
/// chunk shapes (including first/flush/steady/custom chunks), zero-copy ping-pong single-stream cache
/// bindings, and direct zero-state offline extraction without intermediate buffer copies.
/// Non-thread-safe: callers must serialize invocations externally.
/// </summary>
internal sealed class StreamingSpeakerOnnxRunner : IDisposable
{
    private const string FbankInputName = "fbank_chunk";
    private const string CacheInputName = "cache_in";
    private const string HOutputName = "h";
    private const string WOutputName = "w";
    private const string QOutputName = "q_prob";
    private const string CacheOutputName = "cache_out";
    private const int MinHotFrames = 16;
    private static readonly string[] InputNames = [FbankInputName, CacheInputName];
    private static readonly string[] OutputNames = [HOutputName, WOutputName, QOutputName, CacheOutputName];

    private readonly SessionOptions _sessionOptions;
    private readonly InferenceSession _session;
    private readonly RunOptions _runOptions;
    private readonly bool _useCpuIoBinding;
    private readonly int _featureDim;
    private readonly int _frameDim;
    private readonly int _cacheFloats;
    private readonly int _maxHotFrames;

    // Shared POH-pinned buffers avoid SOH pinning fragmentation and keep per-shape slot memory near zero.
    private readonly float[] _sharedFbank;
    private readonly float[] _sharedH;
    private readonly float[] _sharedW;
    private readonly float[] _sharedQ;
    private readonly float[] _sharedCacheIn;
    private readonly float[] _sharedCacheOut;
    private readonly float[] _zeroCacheIn;

    private readonly OrtValue _zeroCacheInVal;
    private readonly OrtValue _singleScratchCacheOutVal;
    private readonly OrtValue _batch2CacheInVal;
    private readonly OrtValue _batch2CacheOutVal;

    private readonly OrtValue[] _dynInputs = new OrtValue[2];
    private readonly OrtValue[] _dynOutputs = new OrtValue[4];
    private readonly Dictionary<int, SingleFrameTensors> _singleFrameTensors = [];
    private readonly Dictionary<int, Batch2Slot> _batch2Slots = [];
    private BoundSingleState? _boundState0;
    private BoundSingleState? _boundState1;
    private bool _disposed;

    public StreamingSpeakerOnnxRunner(string modelPath, StreamingSpeakerOptions options, StreamingSpeakerModelConfig config)
    {
        if (!File.Exists(modelPath))
            throw new FileNotFoundException($"Streaming speaker encoder ONNX not found: {modelPath}", modelPath);

        _featureDim = config.FeatureDimension;
        _frameDim = config.FrameEmbeddingDimension;
        _cacheFloats = config.CacheFloatCount;
        _useCpuIoBinding = options.ExecutionProvider == OnnxExecutionProvider.Cpu && options.SessionOptionsFactory is null;

        int configuredMaxFrames = Math.Max(options.ChunkMs, options.PlaybackChunkMs) / 10;
        _maxHotFrames = Math.Max(MinHotFrames, configuredMaxFrames);
        int maxHotSteps = _maxHotFrames / 2;

        SessionOptions? sessionOptions = null;
        InferenceSession? session = null;
        RunOptions? runOptions = null;
        OrtValue? zeroCacheInVal = null;
        OrtValue? singleScratchCacheOutVal = null;
        OrtValue? batch2CacheInVal = null;
        OrtValue? batch2CacheOutVal = null;
        try
        {
            sessionOptions = OnnxSessionFactory.Create(options, SessionPurpose.Dynamic);
            session = new InferenceSession(modelPath, sessionOptions);
            ValidateContract(session, config, modelPath);
            runOptions = new RunOptions();

            _sharedFbank = GC.AllocateUninitializedArray<float>(checked(2 * _maxHotFrames * _featureDim), pinned: true);
            _sharedH = GC.AllocateUninitializedArray<float>(checked(2 * maxHotSteps * _frameDim), pinned: true);
            _sharedW = GC.AllocateUninitializedArray<float>(checked(2 * maxHotSteps * _frameDim), pinned: true);
            _sharedQ = GC.AllocateUninitializedArray<float>(checked(2 * maxHotSteps), pinned: true);
            _sharedCacheIn = GC.AllocateUninitializedArray<float>(checked(2 * _cacheFloats), pinned: true);
            _sharedCacheOut = GC.AllocateUninitializedArray<float>(checked(2 * _cacheFloats), pinned: true);
            _zeroCacheIn = GC.AllocateArray<float>(_cacheFloats, pinned: true);

            zeroCacheInVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, _zeroCacheIn.AsMemory(0, _cacheFloats), [1, _cacheFloats]);
            singleScratchCacheOutVal = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                _sharedCacheOut.AsMemory(0, _cacheFloats),
                [1, _cacheFloats]);
            batch2CacheInVal = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                _sharedCacheIn.AsMemory(0, 2 * _cacheFloats),
                [2, _cacheFloats]);
            batch2CacheOutVal = OrtValue.CreateTensorValueFromMemory(
                OrtMemoryInfo.DefaultInstance,
                _sharedCacheOut.AsMemory(0, 2 * _cacheFloats),
                [2, _cacheFloats]);

            _sessionOptions = sessionOptions;
            _session = session;
            _runOptions = runOptions;
            _zeroCacheInVal = zeroCacheInVal;
            _singleScratchCacheOutVal = singleScratchCacheOutVal;
            _batch2CacheInVal = batch2CacheInVal;
            _batch2CacheOutVal = batch2CacheOutVal;
        }
        catch
        {
            batch2CacheOutVal?.Dispose();
            batch2CacheInVal?.Dispose();
            singleScratchCacheOutVal?.Dispose();
            zeroCacheInVal?.Dispose();
            runOptions?.Dispose();
            session?.Dispose();
            sessionOptions?.Dispose();
            throw;
        }
    }

    /// <summary>Executes single-stream causal inference (<c>batch=1</c>) directly on <paramref name="state"/>'s ping-pong caches.</summary>
    public void RunSingle(ReadOnlySpan<float> fbankFrames, int frames, StreamingSpeakerState state, Span<float> dstH, Span<float> dstW, Span<float> dstQ)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int steps = frames / 2;
        if (steps <= 0 || (frames & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(frames), frames, "frames must be a positive even integer.");

        int fbLen = checked(frames * _featureDim);
        int hwLen = checked(steps * _frameDim);
        if (frames <= _maxHotFrames)
        {
            fbankFrames.Slice(0, fbLen).CopyTo(_sharedFbank);
            float[] cacheB = state.EnsureCacheB();
            BoundSingleState boundState = GetOrBindSingleState(state.CacheA, cacheB);
            SingleStateBinding binding = GetOrCreateSingleBinding(boundState, frames);

            if (binding.BindingAtoB is not null)
                _session.RunWithBinding(_runOptions, state.ActiveIsA ? binding.BindingAtoB : binding.BindingBtoA!);
            else if (state.ActiveIsA)
                _session.Run(_runOptions, InputNames, binding.InputsA, OutputNames, binding.OutputsB);
            else
                _session.Run(_runOptions, InputNames, binding.InputsB, OutputNames, binding.OutputsA);

            _sharedH.AsSpan(0, hwLen).CopyTo(dstH);
            _sharedW.AsSpan(0, hwLen).CopyTo(dstW);
            _sharedQ.AsSpan(0, steps).CopyTo(dstQ);
            state.SwapCache();
            return;
        }

        RunSingleDynamic(fbankFrames, frames, state, dstH, dstW, dstQ);
    }

    /// <summary>
    /// Executes zero-state single-stream inference directly over caller-rented buffers for offline
    /// utterance extraction, skipping cache zeroing, cache copy-out, and intermediate buffer copies.
    /// </summary>
    public void RunSingleZeroState(float[] fbankArr, int frames, float[] hArr, float[] wArr, float[] qArr)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        int steps = frames / 2;
        if (steps <= 0 || (frames & 1) != 0)
            throw new ArgumentOutOfRangeException(nameof(frames), frames, "frames must be a positive even integer.");

        int fbLen = checked(frames * _featureDim);
        int hwLen = checked(steps * _frameDim);
        using OrtValue fbVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, fbankArr.AsMemory(0, fbLen), [1, frames, _featureDim]);
        using OrtValue hVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, hArr.AsMemory(0, hwLen), [1, steps, _frameDim]);
        using OrtValue wVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, wArr.AsMemory(0, hwLen), [1, steps, _frameDim]);
        using OrtValue qVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, qArr.AsMemory(0, steps), [1, steps]);

        _dynInputs[0] = fbVal;
        _dynInputs[1] = _zeroCacheInVal;
        _dynOutputs[0] = hVal;
        _dynOutputs[1] = wVal;
        _dynOutputs[2] = qVal;
        _dynOutputs[3] = _singleScratchCacheOutVal;
        try
        {
            _session.Run(_runOptions, InputNames, _dynInputs, OutputNames, _dynOutputs);
        }
        finally
        {
            Array.Clear(_dynInputs);
            Array.Clear(_dynOutputs);
        }
    }

    /// <summary>Executes synchronized dual-stream <c>batch=2</c> causal inference from contiguous <paramref name="fbankBatch2"/>.</summary>
    public void RunBatch2(
        ReadOnlySpan<float> fbankBatch2,
        int frames,
        StreamingSpeakerState state0,
        StreamingSpeakerState state1,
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

        int fbLen = checked(frames * _featureDim);
        int hwLen = checked(steps * _frameDim);
        float[] cache0 = state0.ActiveCache;
        float[] cache1 = state1.ActiveCache;

        if (frames <= _maxHotFrames)
        {
            Batch2Slot slot = GetOrCreateBatch2Slot(frames);
            fbankBatch2.Slice(0, checked(fbLen * 2)).CopyTo(_sharedFbank);
            cache0.AsSpan(0, _cacheFloats).CopyTo(_sharedCacheIn.AsSpan(0, _cacheFloats));
            cache1.AsSpan(0, _cacheFloats).CopyTo(_sharedCacheIn.AsSpan(_cacheFloats, _cacheFloats));

            if (slot.Binding is not null)
                _session.RunWithBinding(_runOptions, slot.Binding);
            else
                _session.Run(_runOptions, InputNames, slot.Inputs, OutputNames, slot.Outputs);

            _sharedH.AsSpan(0, hwLen).CopyTo(dstH0);
            _sharedH.AsSpan(hwLen, hwLen).CopyTo(dstH1);
            _sharedW.AsSpan(0, hwLen).CopyTo(dstW0);
            _sharedW.AsSpan(hwLen, hwLen).CopyTo(dstW1);
            _sharedQ.AsSpan(0, steps).CopyTo(dstQ0);
            _sharedQ.AsSpan(steps, steps).CopyTo(dstQ1);
            _sharedCacheOut.AsSpan(0, _cacheFloats).CopyTo(cache0);
            _sharedCacheOut.AsSpan(_cacheFloats, _cacheFloats).CopyTo(cache1);
            return;
        }

        RunBatch2Dynamic(fbankBatch2, frames, cache0, cache1, dstH0, dstW0, dstQ0, dstH1, dstW1, dstQ1);
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;

        // Dispose bindings before the OrtValues they reference, and all OrtValues before the session.
        _boundState0?.Dispose();
        _boundState0 = null;
        _boundState1?.Dispose();
        _boundState1 = null;

        foreach (Batch2Slot slot in _batch2Slots.Values)
            slot.Dispose();
        _batch2Slots.Clear();

        foreach (SingleFrameTensors ft in _singleFrameTensors.Values)
            ft.Dispose();
        _singleFrameTensors.Clear();

        _batch2CacheOutVal.Dispose();
        _batch2CacheInVal.Dispose();
        _singleScratchCacheOutVal.Dispose();
        _zeroCacheInVal.Dispose();
        _runOptions.Dispose();
        _session.Dispose();
        _sessionOptions.Dispose();
    }

    private BoundSingleState GetOrBindSingleState(float[] cacheA, float[] cacheB)
    {
        if (_boundState0 is not null && ReferenceEquals(_boundState0.CacheA, cacheA))
            return _boundState0;

        if (_boundState1 is not null && ReferenceEquals(_boundState1.CacheA, cacheA))
        {
            (_boundState0, _boundState1) = (_boundState1, _boundState0);
            return _boundState0!;
        }

        var created = new BoundSingleState(cacheA, cacheB, _cacheFloats);
        _boundState1?.Dispose();
        _boundState1 = _boundState0;
        _boundState0 = created;
        return created;
    }

    private SingleFrameTensors GetOrCreateSingleFrameTensors(int frames)
    {
        if (_singleFrameTensors.TryGetValue(frames, out SingleFrameTensors? ft))
            return ft;
        ft = new SingleFrameTensors(_sharedFbank, _sharedH, _sharedW, _sharedQ, frames, _featureDim, _frameDim);
        _singleFrameTensors[frames] = ft;
        return ft;
    }

    private SingleStateBinding GetOrCreateSingleBinding(BoundSingleState state, int frames)
    {
        if (state.BindingsByFrames.TryGetValue(frames, out SingleStateBinding? binding))
            return binding;
        SingleFrameTensors ft = GetOrCreateSingleFrameTensors(frames);
        binding = new SingleStateBinding(_session, _useCpuIoBinding, ft, state.CacheAVal, state.CacheBVal);
        state.BindingsByFrames[frames] = binding;
        return binding;
    }

    private Batch2Slot GetOrCreateBatch2Slot(int frames)
    {
        if (_batch2Slots.TryGetValue(frames, out Batch2Slot? slot))
            return slot;
        slot = new Batch2Slot(
            _session,
            _useCpuIoBinding,
            _sharedFbank,
            _sharedH,
            _sharedW,
            _sharedQ,
            _batch2CacheInVal,
            _batch2CacheOutVal,
            frames,
            _featureDim,
            _frameDim);
        _batch2Slots[frames] = slot;
        return slot;
    }

    private void RunSingleDynamic(
        ReadOnlySpan<float> fbankFrames,
        int frames,
        StreamingSpeakerState state,
        Span<float> dstH,
        Span<float> dstW,
        Span<float> dstQ)
    {
        int steps = frames / 2;
        int fbLen = checked(frames * _featureDim);
        int hwLen = checked(steps * _frameDim);
        float[] cacheIn = state.ActiveCache;
        float[] cacheOut = state.InactiveCache;

        float[] fbArr = ArrayPool<float>.Shared.Rent(fbLen);
        float[] hArr = ArrayPool<float>.Shared.Rent(hwLen);
        float[] wArr = ArrayPool<float>.Shared.Rent(hwLen);
        float[] qArr = ArrayPool<float>.Shared.Rent(steps);
        try
        {
            fbankFrames.Slice(0, fbLen).CopyTo(fbArr);

            using OrtValue fbVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, fbArr.AsMemory(0, fbLen), [1, frames, _featureDim]);
            using OrtValue cInVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, cacheIn.AsMemory(0, _cacheFloats), [1, _cacheFloats]);
            using OrtValue hVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, hArr.AsMemory(0, hwLen), [1, steps, _frameDim]);
            using OrtValue wVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, wArr.AsMemory(0, hwLen), [1, steps, _frameDim]);
            using OrtValue qVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, qArr.AsMemory(0, steps), [1, steps]);
            using OrtValue cOutVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, cacheOut.AsMemory(0, _cacheFloats), [1, _cacheFloats]);

            _dynInputs[0] = fbVal;
            _dynInputs[1] = cInVal;
            _dynOutputs[0] = hVal;
            _dynOutputs[1] = wVal;
            _dynOutputs[2] = qVal;
            _dynOutputs[3] = cOutVal;
            _session.Run(_runOptions, InputNames, _dynInputs, OutputNames, _dynOutputs);

            hArr.AsSpan(0, hwLen).CopyTo(dstH);
            wArr.AsSpan(0, hwLen).CopyTo(dstW);
            qArr.AsSpan(0, steps).CopyTo(dstQ);
            state.SwapCache();
        }
        finally
        {
            Array.Clear(_dynInputs);
            Array.Clear(_dynOutputs);
            ArrayPool<float>.Shared.Return(qArr);
            ArrayPool<float>.Shared.Return(wArr);
            ArrayPool<float>.Shared.Return(hArr);
            ArrayPool<float>.Shared.Return(fbArr);
        }
    }

    private void RunBatch2Dynamic(
        ReadOnlySpan<float> fbankBatch2,
        int frames,
        float[] cache0,
        float[] cache1,
        Span<float> dstH0,
        Span<float> dstW0,
        Span<float> dstQ0,
        Span<float> dstH1,
        Span<float> dstW1,
        Span<float> dstQ1)
    {
        int steps = frames / 2;
        int fbLen = checked(frames * _featureDim);
        int totalFbLen = checked(fbLen * 2);
        int hwLen = checked(steps * _frameDim);
        int totalHwLen = checked(hwLen * 2);
        int totalQLen = checked(steps * 2);

        float[] fbArr = ArrayPool<float>.Shared.Rent(totalFbLen);
        float[] hArr = ArrayPool<float>.Shared.Rent(totalHwLen);
        float[] wArr = ArrayPool<float>.Shared.Rent(totalHwLen);
        float[] qArr = ArrayPool<float>.Shared.Rent(totalQLen);
        try
        {
            fbankBatch2.Slice(0, totalFbLen).CopyTo(fbArr);
            cache0.AsSpan(0, _cacheFloats).CopyTo(_sharedCacheIn.AsSpan(0, _cacheFloats));
            cache1.AsSpan(0, _cacheFloats).CopyTo(_sharedCacheIn.AsSpan(_cacheFloats, _cacheFloats));

            using OrtValue fbVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, fbArr.AsMemory(0, totalFbLen), [2, frames, _featureDim]);
            using OrtValue hVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, hArr.AsMemory(0, totalHwLen), [2, steps, _frameDim]);
            using OrtValue wVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, wArr.AsMemory(0, totalHwLen), [2, steps, _frameDim]);
            using OrtValue qVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, qArr.AsMemory(0, totalQLen), [2, steps]);

            _dynInputs[0] = fbVal;
            _dynInputs[1] = _batch2CacheInVal;
            _dynOutputs[0] = hVal;
            _dynOutputs[1] = wVal;
            _dynOutputs[2] = qVal;
            _dynOutputs[3] = _batch2CacheOutVal;
            _session.Run(_runOptions, InputNames, _dynInputs, OutputNames, _dynOutputs);

            hArr.AsSpan(0, hwLen).CopyTo(dstH0);
            hArr.AsSpan(hwLen, hwLen).CopyTo(dstH1);
            wArr.AsSpan(0, hwLen).CopyTo(dstW0);
            wArr.AsSpan(hwLen, hwLen).CopyTo(dstW1);
            qArr.AsSpan(0, steps).CopyTo(dstQ0);
            qArr.AsSpan(steps, steps).CopyTo(dstQ1);
            _sharedCacheOut.AsSpan(0, _cacheFloats).CopyTo(cache0);
            _sharedCacheOut.AsSpan(_cacheFloats, _cacheFloats).CopyTo(cache1);
        }
        finally
        {
            Array.Clear(_dynInputs);
            Array.Clear(_dynOutputs);
            ArrayPool<float>.Shared.Return(qArr);
            ArrayPool<float>.Shared.Return(wArr);
            ArrayPool<float>.Shared.Return(hArr);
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

    private sealed class SingleFrameTensors : IDisposable
    {
        public readonly OrtValue FbankVal;
        public readonly OrtValue HVal;
        public readonly OrtValue WVal;
        public readonly OrtValue QVal;

        public SingleFrameTensors(float[] sharedFbank, float[] sharedH, float[] sharedW, float[] sharedQ, int frames, int featureDim, int frameDim)
        {
            int steps = frames / 2;
            OrtValue? fbVal = null;
            OrtValue? hVal = null;
            OrtValue? wVal = null;
            OrtValue? qVal = null;
            try
            {
                fbVal = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance,
                    sharedFbank.AsMemory(0, checked(frames * featureDim)),
                    [1, frames, featureDim]);
                hVal = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance,
                    sharedH.AsMemory(0, checked(steps * frameDim)),
                    [1, steps, frameDim]);
                wVal = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance,
                    sharedW.AsMemory(0, checked(steps * frameDim)),
                    [1, steps, frameDim]);
                qVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, sharedQ.AsMemory(0, steps), [1, steps]);

                FbankVal = fbVal;
                HVal = hVal;
                WVal = wVal;
                QVal = qVal;
            }
            catch
            {
                qVal?.Dispose();
                wVal?.Dispose();
                hVal?.Dispose();
                fbVal?.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            QVal.Dispose();
            WVal.Dispose();
            HVal.Dispose();
            FbankVal.Dispose();
        }
    }

    private sealed class SingleStateBinding : IDisposable
    {
        public readonly OrtIoBinding? BindingAtoB;
        public readonly OrtIoBinding? BindingBtoA;
        public readonly OrtValue[] InputsA;
        public readonly OrtValue[] OutputsB;
        public readonly OrtValue[] InputsB;
        public readonly OrtValue[] OutputsA;

        public SingleStateBinding(InferenceSession session, bool useIoBinding, SingleFrameTensors ft, OrtValue cacheAVal, OrtValue cacheBVal)
        {
            OrtIoBinding? aToB = null;
            OrtIoBinding? bToA = null;
            try
            {
                if (useIoBinding)
                {
                    aToB = session.CreateIoBinding();
                    aToB.BindInput(FbankInputName, ft.FbankVal);
                    aToB.BindInput(CacheInputName, cacheAVal);
                    aToB.BindOutput(HOutputName, ft.HVal);
                    aToB.BindOutput(WOutputName, ft.WVal);
                    aToB.BindOutput(QOutputName, ft.QVal);
                    aToB.BindOutput(CacheOutputName, cacheBVal);

                    bToA = session.CreateIoBinding();
                    bToA.BindInput(FbankInputName, ft.FbankVal);
                    bToA.BindInput(CacheInputName, cacheBVal);
                    bToA.BindOutput(HOutputName, ft.HVal);
                    bToA.BindOutput(WOutputName, ft.WVal);
                    bToA.BindOutput(QOutputName, ft.QVal);
                    bToA.BindOutput(CacheOutputName, cacheAVal);
                }

                BindingAtoB = aToB;
                BindingBtoA = bToA;
                InputsA = [ft.FbankVal, cacheAVal];
                OutputsB = [ft.HVal, ft.WVal, ft.QVal, cacheBVal];
                InputsB = [ft.FbankVal, cacheBVal];
                OutputsA = [ft.HVal, ft.WVal, ft.QVal, cacheAVal];
            }
            catch
            {
                bToA?.Dispose();
                aToB?.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            BindingBtoA?.Dispose();
            BindingAtoB?.Dispose();
        }
    }

    private sealed class BoundSingleState : IDisposable
    {
        // Keep strong references to both POH-pinned state arrays for the lifetime of CacheAVal/CacheBVal.
        public readonly float[] CacheA;
        public readonly float[] CacheB;
        public readonly OrtValue CacheAVal;
        public readonly OrtValue CacheBVal;
        public readonly Dictionary<int, SingleStateBinding> BindingsByFrames = [];

        public BoundSingleState(float[] cacheA, float[] cacheB, int cacheFloats)
        {
            CacheA = cacheA;
            CacheB = cacheB;
            OrtValue? aVal = null;
            OrtValue? bVal = null;
            try
            {
                aVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, cacheA.AsMemory(0, cacheFloats), [1, cacheFloats]);
                bVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, cacheB.AsMemory(0, cacheFloats), [1, cacheFloats]);
                CacheAVal = aVal;
                CacheBVal = bVal;
            }
            catch
            {
                bVal?.Dispose();
                aVal?.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            foreach (SingleStateBinding binding in BindingsByFrames.Values)
                binding.Dispose();
            BindingsByFrames.Clear();
            CacheBVal.Dispose();
            CacheAVal.Dispose();
        }
    }

    private sealed class Batch2Slot : IDisposable
    {
        private readonly OrtValue _fbankVal;
        private readonly OrtValue _hVal;
        private readonly OrtValue _wVal;
        private readonly OrtValue _qVal;
        public readonly OrtValue[] Inputs;
        public readonly OrtValue[] Outputs;
        public readonly OrtIoBinding? Binding;

        public Batch2Slot(
            InferenceSession session,
            bool useIoBinding,
            float[] sharedFbank,
            float[] sharedH,
            float[] sharedW,
            float[] sharedQ,
            OrtValue batch2CacheInVal,
            OrtValue batch2CacheOutVal,
            int frames,
            int featureDim,
            int frameDim)
        {
            int steps = frames / 2;
            OrtValue? fbVal = null;
            OrtValue? hVal = null;
            OrtValue? wVal = null;
            OrtValue? qVal = null;
            OrtIoBinding? binding = null;
            try
            {
                fbVal = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance,
                    sharedFbank.AsMemory(0, checked(2 * frames * featureDim)),
                    [2, frames, featureDim]);
                hVal = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance,
                    sharedH.AsMemory(0, checked(2 * steps * frameDim)),
                    [2, steps, frameDim]);
                wVal = OrtValue.CreateTensorValueFromMemory(
                    OrtMemoryInfo.DefaultInstance,
                    sharedW.AsMemory(0, checked(2 * steps * frameDim)),
                    [2, steps, frameDim]);
                qVal = OrtValue.CreateTensorValueFromMemory(OrtMemoryInfo.DefaultInstance, sharedQ.AsMemory(0, checked(2 * steps)), [2, steps]);

                if (useIoBinding)
                {
                    binding = session.CreateIoBinding();
                    binding.BindInput(FbankInputName, fbVal);
                    binding.BindInput(CacheInputName, batch2CacheInVal);
                    binding.BindOutput(HOutputName, hVal);
                    binding.BindOutput(WOutputName, wVal);
                    binding.BindOutput(QOutputName, qVal);
                    binding.BindOutput(CacheOutputName, batch2CacheOutVal);
                }

                _fbankVal = fbVal;
                _hVal = hVal;
                _wVal = wVal;
                _qVal = qVal;
                Inputs = [fbVal, batch2CacheInVal];
                Outputs = [hVal, wVal, qVal, batch2CacheOutVal];
                Binding = binding;
            }
            catch
            {
                binding?.Dispose();
                qVal?.Dispose();
                wVal?.Dispose();
                hVal?.Dispose();
                fbVal?.Dispose();
                throw;
            }
        }

        public void Dispose()
        {
            Binding?.Dispose();
            _qVal.Dispose();
            _wVal.Dispose();
            _hVal.Dispose();
            _fbankVal.Dispose();
        }
    }
}
