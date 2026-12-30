using System.Buffers;
using System.Collections.ObjectModel;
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

    private static readonly IReadOnlyDictionary<string, float> EmptyScores =
        new ReadOnlyDictionary<string, float>(new Dictionary<string, float>(StringComparer.Ordinal));

    private readonly ILogger<StreamingSpeakerService> _logger;
    private readonly StreamingSpeakerModelConfig _config;
    private readonly string _modelDigest;
    private readonly string? _cohortPath;
    private readonly StatelessKaldiFbank _fbank;
    private readonly StreamingSpeakerHeadProjector _head;
    private readonly StreamingSpeakerOnnxRunner _runner;
    private readonly float _threshold;
    private readonly int _chunkSamples;
    private readonly int _playbackChunkSamples;
    private readonly int _minEnrollSamples;
    private readonly object _onnxLock = new();
    private readonly object _standaloneLock = new();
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
        if (opt.MinEnrollMs < 300)
            throw new ArgumentOutOfRangeException(nameof(options), opt.MinEnrollMs, "MinEnrollMs must be >= 300ms.");
        if (opt.Threshold is { } th && !(th >= -1f && th <= 1f))
            throw new ArgumentOutOfRangeException(nameof(options), th, "Threshold must be in [-1, 1].");

        string modelDir = ResolveModelDir(opt);
        string configPath = Path.Combine(modelDir, ConfigFileName);
        string encoderPath = Path.Combine(modelDir, EncoderFileName);
        string headPath = Path.Combine(modelDir, HeadFileName);
        string cohortPath = Path.Combine(modelDir, CohortFileName);

        _config = StreamingSpeakerModelConfig.Load(configPath);
        _head = StreamingSpeakerHeadProjector.Load(headPath, _config.FrameEmbeddingDimension, _config.EmbeddingDimension, _config.FeatureDimension);
        _fbank = new StatelessKaldiFbank();
        StreamingSpeakerOnnxRunner? runner = null;
        try
        {
            runner = new StreamingSpeakerOnnxRunner(encoderPath, opt, _config);
            _modelDigest = ComputeCombinedDigest(encoderPath, headPath, configPath);
            _runner = runner;
            runner = null;
        }
        finally
        {
            runner?.Dispose();
        }
        _cohortPath = File.Exists(cohortPath) ? cohortPath : null;

        _threshold = opt.Threshold ?? _config.DefaultThreshold;
        _chunkSamples = checked(opt.ChunkMs * _config.SampleRate / 1000);
        _playbackChunkSamples = checked(opt.PlaybackChunkMs * _config.SampleRate / 1000);
        _minEnrollSamples = checked(opt.MinEnrollMs * _config.SampleRate / 1000);
        _standaloneState = new StreamingSpeakerState(_config.CacheFloatCount);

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
        return new StreamingSpeakerState(_config.CacheFloatCount);
    }

    public int ProcessChunk(
        ReadOnlySpan<float> pcmSamples,
        IStreamingSpeakerState state,
        StreamingSpeakerChunkOutput output,
        ReadOnlySpan<float> deviceResidualPrior = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (state is not StreamingSpeakerState s || s.CacheFloatCount != _config.CacheFloatCount)
            throw new ArgumentException("State must be created by this StreamingSpeakerService instance.", nameof(state));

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

        int fbLen = frames * _config.FeatureDimension;
        float[] fbankBuf = ArrayPool<float>.Shared.Rent(fbLen);
        bool appended = false;
        bool consumed = false;
        try
        {
            s.AppendPcm(pcmSamples);
            appended = true;
            _fbank.ComputeNormalizedFrames(s.BufferedPcm, frames, anchor, _head.GlobalFbankStd, _config.CmvnStdFloor, _config.CmvnClamp, fbankBuf, output.StepRms);

            lock (_onnxLock)
            {
                ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
                _runner.RunSingle(fbankBuf.AsSpan(0, fbLen), frames, s.Cache, output.FrameEmbeddings, output.AttentionWeights, output.QualityProbabilities);
            }

            s.ConsumeSteps(steps);
            consumed = true;
            return steps;
        }
        finally
        {
            if (appended && !consumed)
                s.RestoreBufferedSampleCount(prevBuffered);
            ArrayPool<float>.Shared.Return(fbankBuf);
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
        if (primaryState is not StreamingSpeakerState s0 || s0.CacheFloatCount != _config.CacheFloatCount)
            throw new ArgumentException("primaryState must be created by this StreamingSpeakerService instance.", nameof(primaryState));
        if (secondaryState is not StreamingSpeakerState s1 || s1.CacheFloatCount != _config.CacheFloatCount)
            throw new ArgumentException("secondaryState must be created by this StreamingSpeakerService instance.", nameof(secondaryState));
        if (ReferenceEquals(s0, s1))
            throw new ArgumentException("primaryState and secondaryState must be distinct streaming state instances.", nameof(secondaryState));

        ReadOnlySpan<float> anchor = ResolveAnchor(deviceResidualPrior);
        int prevBuf0 = s0.BufferedSampleCount;
        int prevBuf1 = s1.BufferedSampleCount;
        int steps = Math.Min(
            StatelessKaldiFbank.CountSteps(checked(prevBuf0 + primarySamples.Length)),
            StatelessKaldiFbank.CountSteps(checked(prevBuf1 + secondarySamples.Length)));
        if (steps <= 0)
        {
            s0.AppendPcm(primarySamples);
            s1.AppendPcm(secondarySamples);
            return 0;
        }

        int frames = steps * 2;
        ValidateDestinations(steps, primaryOutput.FrameEmbeddings, primaryOutput.AttentionWeights, primaryOutput.QualityProbabilities, primaryOutput.StepRms);
        ValidateDestinations(steps, secondaryOutput.FrameEmbeddings, secondaryOutput.AttentionWeights, secondaryOutput.QualityProbabilities, secondaryOutput.StepRms);

        int fbLen = frames * _config.FeatureDimension;
        float[] fb0 = ArrayPool<float>.Shared.Rent(fbLen);
        float[] fb1 = ArrayPool<float>.Shared.Rent(fbLen);
        bool appended = false;
        bool consumed = false;
        try
        {
            s0.AppendPcm(primarySamples);
            s1.AppendPcm(secondarySamples);
            appended = true;
            _fbank.ComputeNormalizedFrames(s0.BufferedPcm, frames, anchor, _head.GlobalFbankStd, _config.CmvnStdFloor, _config.CmvnClamp, fb0, primaryOutput.StepRms);
            _fbank.ComputeNormalizedFrames(s1.BufferedPcm, frames, anchor, _head.GlobalFbankStd, _config.CmvnStdFloor, _config.CmvnClamp, fb1, secondaryOutput.StepRms);

            lock (_onnxLock)
            {
                ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
                _runner.RunBatch2(
                    fb0.AsSpan(0, fbLen),
                    fb1.AsSpan(0, fbLen),
                    frames,
                    s0.Cache,
                    s1.Cache,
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
            if (appended && !consumed)
            {
                s0.RestoreBufferedSampleCount(prevBuf0);
                s1.RestoreBufferedSampleCount(prevBuf1);
            }
            ArrayPool<float>.Shared.Return(fb1);
            ArrayPool<float>.Shared.Return(fb0);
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
        float[] cacheBuf = ArrayPool<float>.Shared.Rent(_config.CacheFloatCount);
        try
        {
            cacheBuf.AsSpan(0, _config.CacheFloatCount).Clear();
            _fbank.ComputeNormalizedFrames(pcmSamples, frames, anchor, _head.GlobalFbankStd, _config.CmvnStdFloor, _config.CmvnClamp, fbBuf, Span<float>.Empty);

            lock (_onnxLock)
            {
                ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
                _runner.RunSingle(fbBuf.AsSpan(0, fbLen), frames, cacheBuf.AsSpan(0, _config.CacheFloatCount), hBuf, wBuf, qBuf);
            }

            var embedding = new float[_config.EmbeddingDimension];
            ReadOnlySpan<float> mask = activeStepMask.IsEmpty ? ReadOnlySpan<float>.Empty : activeStepMask.Slice(0, steps);
            if (!_head.PoolAndProject(hBuf, wBuf, steps, mask, _config.AttentionUniformFloor, embedding))
                throw new ArgumentException("Audio produced a non-finite or degenerate speaker embedding.", nameof(pcmSamples));
            return embedding;
        }
        finally
        {
            ArrayPool<float>.Shared.Return(cacheBuf);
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
        if (embedding1.Length == 0 || embedding1.Length != embedding2.Length)
            throw new ArgumentException($"Embedding dimensions mismatch: {embedding1.Length} vs {embedding2.Length}.");

        double dot = 0;
        double n1 = 0;
        double n2 = 0;
        for (int i = 0; i < embedding1.Length; i++)
        {
            double a = embedding1[i];
            double b = embedding2[i];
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
            _standaloneSamplesFed += samples.Length;
            int maxSteps = StatelessKaldiFbank.CountSteps(_standaloneState.BufferedSampleCount + samples.Length);
            if (maxSteps <= 0)
            {
                _standaloneState.AppendPcm(samples);
                return;
            }

            float[] h = ArrayPool<float>.Shared.Rent(maxSteps * _config.FrameEmbeddingDimension);
            float[] w = ArrayPool<float>.Shared.Rent(maxSteps * _config.FrameEmbeddingDimension);
            float[] q = ArrayPool<float>.Shared.Rent(maxSteps);
            float[] rms = ArrayPool<float>.Shared.Rent(maxSteps);
            try
            {
                var output = new StreamingSpeakerChunkOutput(h, w, q, rms);
                int emitted = ProcessChunk(samples, _standaloneState, output);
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
                ArrayPool<float>.Shared.Return(rms);
                ArrayPool<float>.Shared.Return(q);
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
