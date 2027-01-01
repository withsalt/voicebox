using System.Buffers;
using System.Collections.ObjectModel;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;
using System.Security.Cryptography;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;
using VoiceBox.Speaker.Streaming.Internal;
using VoiceBox.Speaker.Streaming.Models;

namespace VoiceBox.Speaker.Streaming;

/// <summary>
/// True causal streaming 256-dim speaker verification service backed by the VoiceBox streaming
/// speaker encoder (<c>F_L_12M</c>). Uses a single BN-folded dynamic ONNX encoder for 80/120ms
/// single- and dual-stream (<c>batch=2</c>) causal inference as well as zero-state offline
/// utterance embedding extraction.
/// Thread-safe: ONNX invocations are serialized internally; pure FBank/head projection is lock-free.
/// </summary>
public sealed class StreamingSpeakerService : IStreamingSpeakerService
{
    private const string EncoderFileName = "stream_sv_encoder.onnx";
    private const string HeadFileName = "stream_sv_head.bin";
    private const string ConfigFileName = "config.ini";
    private const string CohortFileName = "cohort.bin";
    private const int MaxStackFbankFloats = 2560; // 10 KB: covers up to 32 single-stream or 16 dual-stream frames.
    private const int MaxStackStandaloneSteps = 16;

    private static readonly IReadOnlyDictionary<string, float> EmptyScores =
        new ReadOnlyDictionary<string, float>(new Dictionary<string, float>(StringComparer.Ordinal));

    private readonly ILogger<StreamingSpeakerService> _logger;
    private readonly StreamingSpeakerModelConfig _config;
    private readonly string _modelDigest;
    private readonly string? _cohortPath;
    private readonly StatelessKaldiFbank _fbank;
    private readonly StreamingSpeakerHeadProjector _head;
    private readonly float[] _globalFbankInvStd;
    private readonly StreamingSpeakerOnnxRunner _runner;
    private readonly float _threshold;
    private readonly int _chunkSamples;
    private readonly int _playbackChunkSamples;
    private readonly int _minEnrollSamples;
    private readonly Lock _onnxLock = new();
    private readonly Lock _standaloneLock = new();
    private readonly object _stateOwner = new();
    private readonly Dictionary<string, float[]> _profiles = new(StringComparer.Ordinal);
    private readonly StreamingSpeakerState _standaloneState;
    private long _standaloneSamplesFed;
    private int _disposed;

    public StreamingSpeakerService(IOptions<StreamingSpeakerOptions> options) : this(options, NullLogger<StreamingSpeakerService>.Instance)
    {
    }

    public StreamingSpeakerService(IOptions<StreamingSpeakerOptions> options, ILogger<StreamingSpeakerService> logger)
    {
        StreamingSpeakerOptions opt = options?.Value ?? throw new ArgumentNullException(nameof(options));
        _logger = logger ?? NullLogger<StreamingSpeakerService>.Instance;

        if (opt.SampleRate != StatelessKaldiFbank.SampleRate)
            throw new NotSupportedException($"Streaming speaker service only supports {StatelessKaldiFbank.SampleRate}Hz audio, got {opt.SampleRate}Hz.");
        if (opt.ChannelCount != 1)
            throw new NotSupportedException($"Streaming speaker service only supports mono audio, got {opt.ChannelCount} channels.");
        if (opt.SampleFormat != SampleFormat.Float32)
            throw new NotSupportedException($"Streaming speaker service only supports Float32 samples, got {opt.SampleFormat}.");
        if (opt.ChunkMs is < 20 or > 1000 || opt.ChunkMs % 20 != 0)
            throw new ArgumentOutOfRangeException(nameof(options), opt.ChunkMs, "ChunkMs must be a multiple of 20ms in [20, 1000].");
        if (opt.PlaybackChunkMs is < 20 or > 1000 || opt.PlaybackChunkMs % 20 != 0)
            throw new ArgumentOutOfRangeException(nameof(options), opt.PlaybackChunkMs, "PlaybackChunkMs must be a multiple of 20ms in [20, 1000].");
        long minEnrollSamples = (long)opt.MinEnrollMs * StatelessKaldiFbank.SampleRate / 1000;
        if (opt.MinEnrollMs < 300 || minEnrollSamples > int.MaxValue)
        {
            throw new ArgumentOutOfRangeException(
                nameof(options),
                opt.MinEnrollMs,
                "MinEnrollMs must be >= 300ms and representable as an audio sample count.");
        }
        if (opt.Threshold is { } th && !(th >= -1f && th <= 1f))
            throw new ArgumentOutOfRangeException(nameof(options), th, "Threshold must be in [-1, 1].");

        string modelDir = ResolveModelDir(opt);
        string configPath = Path.Combine(modelDir, ConfigFileName);
        string encoderPath = Path.Combine(modelDir, EncoderFileName);
        string headPath = Path.Combine(modelDir, HeadFileName);
        string cohortPath = Path.Combine(modelDir, CohortFileName);

        _config = StreamingSpeakerModelConfig.Load(configPath);
        _threshold = opt.Threshold ?? _config.DefaultThreshold;
        _chunkSamples = checked(opt.ChunkMs * _config.SampleRate / 1000);
        _playbackChunkSamples = checked(opt.PlaybackChunkMs * _config.SampleRate / 1000);
        _minEnrollSamples = (int)minEnrollSamples;

        // Overlap SHA-256 hashing of the 41 MB ONNX file with ORT session initialization.
        Task<string> digestTask = Task.Run(() => ComputeCombinedDigest(encoderPath, headPath, configPath));
        StreamingSpeakerOnnxRunner? runner = null;
        StreamingSpeakerState? standaloneState = null;
        try
        {
            _head = StreamingSpeakerHeadProjector.Load(headPath, _config.FrameEmbeddingDimension, _config.EmbeddingDimension, _config.FeatureDimension);
            _globalFbankInvStd = ComputeInverseStd(_head.GlobalFbankStd, _config.CmvnStdFloor);
            _fbank = new StatelessKaldiFbank();
            standaloneState = new StreamingSpeakerState(_config.CacheFloatCount, _stateOwner);
            runner = new StreamingSpeakerOnnxRunner(encoderPath, opt, _config);
            _modelDigest = digestTask.GetAwaiter().GetResult();
            _standaloneState = standaloneState;
            standaloneState = null;
            _runner = runner;
            runner = null;
        }
        finally
        {
            runner?.Dispose();
            standaloneState?.Dispose();
            ObserveDigestTaskOnFailure(digestTask);
        }
        _cohortPath = File.Exists(cohortPath) ? cohortPath : null;

        _logger.LogInformation(
            "Streaming speaker loaded: id={ModelId}, variant={Variant}, dim={Dim}, cache={CacheFloatCount}, chunk={ChunkMs}ms/{PlaybackChunkMs}ms, digest={Digest}",
            _config.ModelId,
            _config.Variant,
            _config.EmbeddingDimension,
            _config.CacheFloatCount,
            opt.ChunkMs,
            opt.PlaybackChunkMs,
            _modelDigest[..12]);
    }

    public event EventHandler<SpeakerEventArgs>? SpeakerVerified;

    public int EmbeddingDimension => _config.EmbeddingDimension;
    public int SampleRate => _config.SampleRate;
    public float Threshold => _threshold;
    public int StreamingWindowSamples => _chunkSamples;
    public int StreamingHopSamples => _config.StepSamples;
    public string? ModelId => _config.ModelId;
    public string? ModelDigest => _modelDigest;
    public string? CohortPath => _cohortPath;
    public int FeatureDimension => _config.FeatureDimension;
    public int FrameEmbeddingDimension => _config.FrameEmbeddingDimension;
    public int CacheFloatCount => _config.CacheFloatCount;
    public int FrameLengthSamples => StatelessKaldiFbank.FrameLength;
    public int FrameShiftSamples => StatelessKaldiFbank.FrameShift;
    public int StepSamples => _config.StepSamples;
    public int StreamingChunkSamples => _chunkSamples;
    public int PlaybackChunkSamples => _playbackChunkSamples;
    public float AttentionUniformFloor => _config.AttentionUniformFloor;

    public IReadOnlyCollection<string> EnrolledSpeakers
    {
        get { lock (_standaloneLock) return _profiles.Keys.ToArray(); }
    }

    public IStreamingSpeakerState CreateState()
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return new StreamingSpeakerState(_config.CacheFloatCount, _stateOwner);
    }

    public int ProcessChunk(
        ReadOnlySpan<float> pcmSamples,
        IStreamingSpeakerState state,
        StreamingSpeakerChunkOutput output,
        ReadOnlySpan<float> deviceResidualPrior = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (state is not StreamingSpeakerState s || !ReferenceEquals(s.Owner, _stateOwner))
            throw new ArgumentException("State must be created by this StreamingSpeakerService instance.", nameof(state));
        s.ThrowIfDisposed();

        ReadOnlySpan<float> anchor = ResolveAnchor(deviceResidualPrior);
        int prevBuffered = s.BufferedSampleCount;
        int steps = StatelessKaldiFbank.CountSteps(checked(prevBuffered + pcmSamples.Length));
        if (steps <= 0)
        {
            s.AppendPcm(pcmSamples);
            return 0;
        }

        int frames = steps * 2;
        ValidateDestinations(steps, output.FrameEmbeddings, output.AttentionWeights, output.QualityProbabilities, output.StepRms);

        int fbLen = checked(frames * _config.FeatureDimension);
        float[]? rentedFbank = fbLen > MaxStackFbankFloats ? ArrayPool<float>.Shared.Rent(fbLen) : null;
        bool appended = false;
        bool consumed = false;
        try
        {
            Span<float> fbankSpan = rentedFbank is not null ? rentedFbank.AsSpan(0, fbLen) : stackalloc float[fbLen];
            s.AppendPcm(pcmSamples);
            appended = true;
            _fbank.ComputeNormalizedFramesWithInvStd(s.BufferedPcm, frames, anchor, _globalFbankInvStd, _config.CmvnClamp, fbankSpan, output.StepRms);

            lock (_onnxLock)
            {
                ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
                _runner.RunSingle(fbankSpan, frames, s, output.FrameEmbeddings, output.AttentionWeights, output.QualityProbabilities);
            }

            s.ConsumeSteps(steps);
            consumed = true;
            return steps;
        }
        finally
        {
            if (appended && !consumed)
                s.RestoreBufferedSampleCount(prevBuffered);
            if (rentedFbank is not null)
                ArrayPool<float>.Shared.Return(rentedFbank);
        }
    }

    public int ProcessDualChunk(
        ReadOnlySpan<float> primarySamples,
        IStreamingSpeakerState primaryState,
        ReadOnlySpan<float> secondarySamples,
        IStreamingSpeakerState secondaryState,
        StreamingSpeakerChunkOutput primaryOutput,
        StreamingSpeakerChunkOutput secondaryOutput,
        ReadOnlySpan<float> deviceResidualPrior = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (primaryState is not StreamingSpeakerState s0 || !ReferenceEquals(s0.Owner, _stateOwner))
            throw new ArgumentException("primaryState must be created by this StreamingSpeakerService instance.", nameof(primaryState));
        if (secondaryState is not StreamingSpeakerState s1 || !ReferenceEquals(s1.Owner, _stateOwner))
            throw new ArgumentException("secondaryState must be created by this StreamingSpeakerService instance.", nameof(secondaryState));
        if (ReferenceEquals(s0, s1))
            throw new ArgumentException("primaryState and secondaryState must be distinct streaming state instances.", nameof(secondaryState));
        s0.ThrowIfDisposed();
        s1.ThrowIfDisposed();

        ReadOnlySpan<float> anchor = ResolveAnchor(deviceResidualPrior);
        int prevBuf0 = s0.BufferedSampleCount;
        int prevBuf1 = s1.BufferedSampleCount;
        int steps = Math.Min(
            StatelessKaldiFbank.CountSteps(checked(prevBuf0 + primarySamples.Length)),
            StatelessKaldiFbank.CountSteps(checked(prevBuf1 + secondarySamples.Length)));
        if (steps <= 0)
        {
            s0.AppendPcm(primarySamples);
            try
            {
                s1.AppendPcm(secondarySamples);
            }
            catch
            {
                s0.RestoreBufferedSampleCount(prevBuf0);
                throw;
            }
            return 0;
        }

        int frames = steps * 2;
        ValidateDestinations(steps, primaryOutput.FrameEmbeddings, primaryOutput.AttentionWeights, primaryOutput.QualityProbabilities, primaryOutput.StepRms);
        ValidateDestinations(
            steps,
            secondaryOutput.FrameEmbeddings,
            secondaryOutput.AttentionWeights,
            secondaryOutput.QualityProbabilities,
            secondaryOutput.StepRms);

        int fbLen = checked(frames * _config.FeatureDimension);
        int totalFbLen = checked(fbLen * 2);
        float[]? rentedFbank = totalFbLen > MaxStackFbankFloats ? ArrayPool<float>.Shared.Rent(totalFbLen) : null;
        bool appended0 = false;
        bool appended1 = false;
        bool consumed = false;
        try
        {
            Span<float> fbankSpan = rentedFbank is not null ? rentedFbank.AsSpan(0, totalFbLen) : stackalloc float[totalFbLen];
            s0.AppendPcm(primarySamples);
            appended0 = true;
            s1.AppendPcm(secondarySamples);
            appended1 = true;
            _fbank.ComputeNormalizedFramesWithInvStd(
                s0.BufferedPcm,
                frames,
                anchor,
                _globalFbankInvStd,
                _config.CmvnClamp,
                fbankSpan.Slice(0, fbLen),
                primaryOutput.StepRms);
            _fbank.ComputeNormalizedFramesWithInvStd(
                s1.BufferedPcm,
                frames,
                anchor,
                _globalFbankInvStd,
                _config.CmvnClamp,
                fbankSpan.Slice(fbLen, fbLen),
                secondaryOutput.StepRms);

            lock (_onnxLock)
            {
                ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
                _runner.RunBatch2(
                    fbankSpan,
                    frames,
                    s0,
                    s1,
                    primaryOutput.FrameEmbeddings,
                    primaryOutput.AttentionWeights,
                    primaryOutput.QualityProbabilities,
                    secondaryOutput.FrameEmbeddings,
                    secondaryOutput.AttentionWeights,
                    secondaryOutput.QualityProbabilities);
            }

            s0.ConsumeSteps(steps);
            s1.ConsumeSteps(steps);
            consumed = true;
            return steps;
        }
        finally
        {
            if (!consumed)
            {
                if (appended0)
                    s0.RestoreBufferedSampleCount(prevBuf0);
                if (appended1)
                    s1.RestoreBufferedSampleCount(prevBuf1);
            }
            if (rentedFbank is not null)
                ArrayPool<float>.Shared.Return(rentedFbank);
        }
    }

    public bool ProjectPooledStats(ReadOnlySpan<double> mean, ReadOnlySpan<double> std, Span<float> dstEmbedding)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _head.ProjectPooledStats(mean, std, dstEmbedding);
    }

    public float[] ExtractUtteranceEmbedding(
        ReadOnlySpan<float> pcmSamples,
        ReadOnlySpan<float> activeStepMask = default,
        ReadOnlySpan<float> deviceResidualPrior = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        int steps = StatelessKaldiFbank.CountSteps(pcmSamples.Length);
        if (steps <= 0)
            throw new ArgumentException($"Audio too short: {pcmSamples.Length} samples < one 20ms step (560 samples).", nameof(pcmSamples));
        if (!activeStepMask.IsEmpty && activeStepMask.Length < steps)
            throw new ArgumentException($"activeStepMask length {activeStepMask.Length} < required {steps} steps.", nameof(activeStepMask));

        ReadOnlySpan<float> anchor = ResolveAnchor(deviceResidualPrior);
        int frames = steps * 2;
        int fbLen = checked(frames * _config.FeatureDimension);
        int hwLen = checked(steps * _config.FrameEmbeddingDimension);

        float[] fbBuf = ArrayPool<float>.Shared.Rent(fbLen);
        float[] hBuf = ArrayPool<float>.Shared.Rent(hwLen);
        float[] wBuf = ArrayPool<float>.Shared.Rent(hwLen);
        float[] qBuf = ArrayPool<float>.Shared.Rent(steps);
        try
        {
            _fbank.ComputeNormalizedFramesWithInvStd(pcmSamples, frames, anchor, _globalFbankInvStd, _config.CmvnClamp, fbBuf, Span<float>.Empty);

            lock (_onnxLock)
            {
                ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
                _runner.RunSingleZeroState(fbBuf, frames, hBuf, wBuf, qBuf);
            }

            var embedding = new float[_config.EmbeddingDimension];
            ReadOnlySpan<float> mask = activeStepMask.IsEmpty ? ReadOnlySpan<float>.Empty : activeStepMask.Slice(0, steps);
            if (!_head.PoolAndProject(hBuf, wBuf, steps, mask, _config.AttentionUniformFloor, embedding))
                throw new ArgumentException("Audio produced a non-finite or degenerate speaker embedding.", nameof(pcmSamples));
            return embedding;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(qBuf);
            ArrayPool<float>.Shared.Return(wBuf);
            ArrayPool<float>.Shared.Return(hBuf);
            ArrayPool<float>.Shared.Return(fbBuf);
        }
    }

    public bool TryAccumulateDeviceResidual(ReadOnlySpan<float> pcmSamples, float minFrameRms, Span<double> dstResidualSum, out int frameCount)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        return _fbank.TryAccumulateDeviceResidual(pcmSamples, minFrameRms, dstResidualSum, out frameCount);
    }

    public float[] ExtractEmbedding(ReadOnlySpan<float> samples) => ExtractUtteranceEmbedding(samples);

    public float CompareEmbeddings(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2)
    {
        int len = embedding1.Length;
        if (len == 0 || len != embedding2.Length)
            throw new ArgumentException($"Embedding dimensions mismatch: {len} vs {embedding2.Length}.");

        ref float ref1 = ref MemoryMarshal.GetReference(embedding1);
        ref float ref2 = ref MemoryMarshal.GetReference(embedding2);
        double dot = 0;
        double n1 = 0;
        double n2 = 0;
        int i = 0;

        if (Avx512F.IsSupported && len >= 8)
        {
            Vector512<double> vDot = Vector512<double>.Zero;
            Vector512<double> vN1 = Vector512<double>.Zero;
            Vector512<double> vN2 = Vector512<double>.Zero;
            for (; i + 8 <= len; i += 8)
            {
                Vector512<double> a = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref ref1, (nuint)i));
                Vector512<double> b = Avx512F.ConvertToVector512Double(Vector256.LoadUnsafe(ref ref2, (nuint)i));
                vDot = Avx512F.FusedMultiplyAdd(a, b, vDot);
                vN1 = Avx512F.FusedMultiplyAdd(a, a, vN1);
                vN2 = Avx512F.FusedMultiplyAdd(b, b, vN2);
            }
            dot = Vector512.Sum(vDot);
            n1 = Vector512.Sum(vN1);
            n2 = Vector512.Sum(vN2);
        }
        else if (Avx2.IsSupported && Fma.IsSupported && len >= 4)
        {
            Vector256<double> vDot = Vector256<double>.Zero;
            Vector256<double> vN1 = Vector256<double>.Zero;
            Vector256<double> vN2 = Vector256<double>.Zero;
            for (; i + 4 <= len; i += 4)
            {
                Vector256<double> a = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref ref1, (nuint)i));
                Vector256<double> b = Avx.ConvertToVector256Double(Vector128.LoadUnsafe(ref ref2, (nuint)i));
                vDot = Fma.MultiplyAdd(a, b, vDot);
                vN1 = Fma.MultiplyAdd(a, a, vN1);
                vN2 = Fma.MultiplyAdd(b, b, vN2);
            }
            dot = Vector256.Sum(vDot);
            n1 = Vector256.Sum(vN1);
            n2 = Vector256.Sum(vN2);
        }

        for (; i < len; i++)
        {
            double a = Unsafe.Add(ref ref1, i);
            double b = Unsafe.Add(ref ref2, i);
            dot += a * b;
            n1 += a * a;
            n2 += b * b;
        }
        if (!double.IsFinite(dot) || !double.IsFinite(n1) || !double.IsFinite(n2))
            throw new ArgumentException("Embeddings must contain only finite values.");
        if (n1 <= 0 || n2 <= 0)
            return 0f;
        return Math.Clamp((float)(dot / (Math.Sqrt(n1) * Math.Sqrt(n2))), -1f, 1f);
    }

    public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2)
        => CompareEmbeddings(ExtractUtteranceEmbedding(samples1), ExtractUtteranceEmbedding(samples2));

    public void Enroll(string speakerName, ReadOnlySpan<float> samples)
    {
        if (string.IsNullOrWhiteSpace(speakerName))
            throw new ArgumentException("Speaker name cannot be null or empty.", nameof(speakerName));
        if (samples.Length < _minEnrollSamples)
            throw new ArgumentException($"Enrollment audio too short: {samples.Length} samples < {_minEnrollSamples}.", nameof(samples));

        float[] embedding = ExtractUtteranceEmbedding(samples);
        lock (_standaloneLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            _profiles[speakerName] = embedding;
        }
    }

    public bool Unenroll(string speakerName)
    {
        if (string.IsNullOrWhiteSpace(speakerName))
            return false;
        lock (_standaloneLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            return _profiles.Remove(speakerName);
        }
    }

    public void FeedAudio(ReadOnlySpan<float> samples)
    {
        SpeakerEventArgs? eventArgs = null;
        lock (_standaloneLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            int maxSteps = StatelessKaldiFbank.CountSteps(checked(_standaloneState.BufferedSampleCount + samples.Length));
            if (maxSteps <= 0)
            {
                _standaloneState.AppendPcm(samples);
                _standaloneSamplesFed += samples.Length;
                return;
            }

            float[] h = ArrayPool<float>.Shared.Rent(checked(maxSteps * _config.FrameEmbeddingDimension));
            float[] w = ArrayPool<float>.Shared.Rent(checked(maxSteps * _config.FrameEmbeddingDimension));
            float[]? rentedQ = maxSteps > MaxStackStandaloneSteps ? ArrayPool<float>.Shared.Rent(maxSteps) : null;
            float[]? rentedRms = maxSteps > MaxStackStandaloneSteps ? ArrayPool<float>.Shared.Rent(maxSteps) : null;
            try
            {
                Span<float> q = rentedQ is not null ? rentedQ.AsSpan(0, maxSteps) : stackalloc float[maxSteps];
                Span<float> rms = rentedRms is not null ? rentedRms.AsSpan(0, maxSteps) : stackalloc float[maxSteps];
                var output = new StreamingSpeakerChunkOutput(h, w, q, rms);
                int emitted = ProcessChunk(samples, _standaloneState, output);
                _standaloneSamplesFed += samples.Length;
                if (emitted > 0 && SpeakerVerified is not null)
                {
                    var emb = new float[_config.EmbeddingDimension];
                    if (_head.PoolAndProject(h, w, emitted, ReadOnlySpan<float>.Empty, _config.AttentionUniformFloor, emb))
                    {
                        string? best = null;
                        float bestScore = 0f;
                        Dictionary<string, float>? scores = _profiles.Count == 0
                            ? null
                            : new Dictionary<string, float>(_profiles.Count, StringComparer.Ordinal);
                        foreach ((string name, float[] proto) in _profiles)
                        {
                            float score = CompareEmbeddings(emb, proto);
                            scores![name] = score;
                            if (best is null || score > bestScore)
                            {
                                best = name;
                                bestScore = score;
                            }
                        }

                        var audioTime = TimeSpan.FromSeconds(_standaloneSamplesFed / (double)_config.SampleRate);
                        eventArgs = new SpeakerEventArgs(audioTime, best, bestScore, best is not null && bestScore > _threshold, scores ?? EmptyScores, emb);
                    }
                }
            }
            finally
            {
                if (rentedRms is not null)
                    ArrayPool<float>.Shared.Return(rentedRms);
                if (rentedQ is not null)
                    ArrayPool<float>.Shared.Return(rentedQ);
                ArrayPool<float>.Shared.Return(w);
                ArrayPool<float>.Shared.Return(h);
            }
        }

        if (eventArgs is not null)
            SpeakerVerified?.Invoke(this, eventArgs);
    }

    public void Reset()
    {
        lock (_standaloneLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            _standaloneState.Reset();
            _standaloneSamplesFed = 0;
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;
        lock (_onnxLock)
            _runner.Dispose();
        lock (_standaloneLock)
        {
            _standaloneState.Dispose();
            _profiles.Clear();
            SpeakerVerified = null;
        }
    }

    private ReadOnlySpan<float> ResolveAnchor(ReadOnlySpan<float> deviceResidualPrior)
    {
        if (deviceResidualPrior.IsEmpty)
            return _head.GlobalFbankMean;
        if (deviceResidualPrior.Length != _config.FeatureDimension)
        {
            throw new ArgumentException(
                $"deviceResidualPrior length {deviceResidualPrior.Length} != expected {_config.FeatureDimension}.",
                nameof(deviceResidualPrior));
        }
        return deviceResidualPrior;
    }

    private void ValidateDestinations(int steps, Span<float> dstH, Span<float> dstW, Span<float> dstQ, Span<float> dstStepRms)
    {
        int hwReq = checked(steps * _config.FrameEmbeddingDimension);
        if (dstH.Length < hwReq)
            throw new ArgumentException($"dstH length {dstH.Length} < required {hwReq}.", nameof(dstH));
        if (dstW.Length < hwReq)
            throw new ArgumentException($"dstW length {dstW.Length} < required {hwReq}.", nameof(dstW));
        if (dstQ.Length < steps)
            throw new ArgumentException($"dstQ length {dstQ.Length} < required {steps}.", nameof(dstQ));
        if (!dstStepRms.IsEmpty && dstStepRms.Length < steps)
            throw new ArgumentException($"dstStepRms length {dstStepRms.Length} < required {steps}.", nameof(dstStepRms));
    }

    private static float[] ComputeInverseStd(ReadOnlySpan<float> globalStd, float stdFloor)
    {
        var inv = new float[globalStd.Length];
        for (int b = 0; b < globalStd.Length; b++)
            inv[b] = 1f / MathF.Max(globalStd[b], stdFloor);
        return inv;
    }

    private static void ObserveDigestTaskOnFailure(Task<string> digestTask)
    {
        if (digestTask.IsCompletedSuccessfully)
            return;
        try { digestTask.GetAwaiter().GetResult(); }
        catch { }
    }

    private static string ComputeCombinedDigest(string encoderPath, string headPath, string configPath)
    {
        using var sha = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
        AppendFile(sha, encoderPath);
        AppendFile(sha, headPath);
        AppendFile(sha, configPath);
        return Convert.ToHexString(sha.GetHashAndReset()).ToLowerInvariant();
    }

    private static void AppendFile(IncrementalHash sha, string path)
    {
        using FileStream fs = File.OpenRead(path);
        byte[] buf = ArrayPool<byte>.Shared.Rent(65536);
        try
        {
            int read;
            while ((read = fs.Read(buf, 0, buf.Length)) > 0)
                sha.AppendData(buf, 0, read);
        }
        finally
        {
            ArrayPool<byte>.Shared.Return(buf);
        }
    }

    private static string ResolveModelDir(StreamingSpeakerOptions options)
    {
        if (!string.IsNullOrWhiteSpace(options.ModelDirectory))
        {
            if (!Directory.Exists(options.ModelDirectory))
                throw new DirectoryNotFoundException($"Streaming speaker model directory not found: {options.ModelDirectory}");
            return options.ModelDirectory;
        }

        string dir = Path.Combine(AppContext.BaseDirectory, "runtimes", "models", "speaker", "streaming");
        if (!Directory.Exists(dir))
            throw new DirectoryNotFoundException($"Built-in streaming speaker model not found at '{dir}'. Set StreamingSpeakerOptions.ModelDirectory.");
        return dir;
    }
}
