using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

/// <summary>
/// Deterministic in-memory <see cref="IStreamSpeakerService"/> fake for unit tests. Implements
/// exact 20ms step buffering (<c>[320k, 320k + 560)</c>), single-stream and <c>batch=2</c> dual-stream
/// processing, identity head projection (<c>mean[0..embDim)</c> L2-normalized), configurable per-step
/// quality <c>q_t</c>, and optional synchronous gating hooks.
/// </summary>
internal sealed class FakeSpeakerService : IStreamSpeakerService
{
    private int _extractCallCount;
    private int _chunkCallCount;
    private int _dualBatch2CallCount;
    private float[] _captureEmbedding;
    private float[]? _linearAecEmbedding;
    private float _stepQualityQ = 0.85f;
    private bool _hasCohortPathOverride;
    private string? _cohortPathOverride;

    public FakeSpeakerService(
        int sampleRate = 16000,
        int embeddingSize = 4,
        int chunkSamples = 1280,
        int stepSamples = 320,
        float threshold = 0.65f,
        int featureDim = 8)
    {
        SampleRate = sampleRate;
        EmbeddingSize = embeddingSize;
        FrameEmbeddingDim = embeddingSize;
        FeatureDim = featureDim;
        FrameLengthSamples = sampleRate * 25 / 1000;
        FrameShiftSamples = sampleRate * 10 / 1000;
        StepSamples = stepSamples;
        StreamingChunkSamples = chunkSamples;
        PlaybackChunkSamples = chunkSamples;
        Threshold = threshold;
        _captureEmbedding = Normalize(CreateUnitVector(embeddingSize, 0));
    }

    public int EmbeddingSize { get; }
    public int SampleRate { get; }
    public float Threshold { get; }
    public int StreamingWindowSamples => StreamingChunkSamples;
    public int StreamingHopSamples => StepSamples;
    public int FeatureDim { get; }
    public int FrameEmbeddingDim { get; }
    public int CacheFloats => 16;
    public int FrameLengthSamples { get; }
    public int FrameShiftSamples { get; }
    public int StepSamples { get; }
    public int StreamingChunkSamples { get; }
    public int PlaybackChunkSamples { get; }
    public float AttentionUniformFloor => 0.1f;
    public string? ModelId { get; set; } = "fake-streaming-speaker";
    public string? ModelDigest { get; set; }
    public string? CohortPath
    {
        get => _hasCohortPathOverride ? _cohortPathOverride : TestSpeakerCohort.GetOrCreatePath(EmbeddingSize, ModelDigest);
        set
        {
            _hasCohortPathOverride = true;
            _cohortPathOverride = value;
        }
    }

    public int ExtractCallCount => Volatile.Read(ref _extractCallCount);
    public int ChunkCallCount => Volatile.Read(ref _chunkCallCount);
    public int DualBatch2CallCount => Volatile.Read(ref _dualBatch2CallCount);
    public float[]? LastDeviceResidualPrior { get; private set; }
    public Action<ReadOnlySpan<float>>? OnProcessChunk { get; set; }
    public Func<ReadOnlySpan<float>, float[]>? StepEmbeddingSelector { get; set; }
    public Func<ReadOnlySpan<float>, float>? StepQualitySelector { get; set; }
    public IReadOnlyCollection<string> EnrolledSpeakers => Array.Empty<string>();
    public event EventHandler<SpeakerEventArgs>? OnResult;

    public void SetCaptureEmbedding(float[] embedding) => Volatile.Write(ref _captureEmbedding, Normalize(embedding));
    public void SetLinearAecEmbedding(float[]? embedding) => Volatile.Write(ref _linearAecEmbedding, embedding is null ? null : Normalize(embedding));
    public void SetStepQualityQ(float q) => _stepQualityQ = q;

    public IStreamingSpeakerState CreateState() => new FakeStreamingState(CacheFloats, StepSamples);

    public int ProcessChunk(
        ReadOnlySpan<float> pcmSamples,
        IStreamingSpeakerState state,
        Span<float> dstH,
        Span<float> dstW,
        Span<float> dstQ,
        Span<float> dstStepRms,
        ReadOnlySpan<float> deviceResidualPrior = default)
    {
        if (state is not FakeStreamingState s)
            throw new ArgumentException("Invalid state.", nameof(state));
        if (!deviceResidualPrior.IsEmpty)
            LastDeviceResidualPrior = deviceResidualPrior.ToArray();

        s.Append(pcmSamples);
        int steps = CountSteps(s.BufferedSampleCount);
        if (steps <= 0)
            return 0;

        Interlocked.Increment(ref _chunkCallCount);
        OnProcessChunk?.Invoke(s.BufferedSpan);
        EmitSteps(s.BufferedSpan, steps, Volatile.Read(ref _captureEmbedding), dstH, dstW, dstQ, dstStepRms);
        s.ConsumeSteps(steps);
        return steps;
    }

    public int ProcessDualChunkBatch2(
        ReadOnlySpan<float> pcmStream0,
        IStreamingSpeakerState state0,
        ReadOnlySpan<float> pcmStream1,
        IStreamingSpeakerState state1,
        Span<float> dstH0,
        Span<float> dstW0,
        Span<float> dstQ0,
        Span<float> dstStepRms0,
        Span<float> dstH1,
        Span<float> dstW1,
        Span<float> dstQ1,
        Span<float> dstStepRms1,
        ReadOnlySpan<float> deviceResidualPrior = default)
    {
        if (state0 is not FakeStreamingState s0 || state1 is not FakeStreamingState s1)
            throw new ArgumentException("Invalid state.");
        if (!deviceResidualPrior.IsEmpty)
            LastDeviceResidualPrior = deviceResidualPrior.ToArray();

        s0.Append(pcmStream0);
        s1.Append(pcmStream1);
        int steps = Math.Min(CountSteps(s0.BufferedSampleCount), CountSteps(s1.BufferedSampleCount));
        if (steps <= 0)
            return 0;

        Interlocked.Increment(ref _dualBatch2CallCount);
        OnProcessChunk?.Invoke(s0.BufferedSpan);
        float[] emb0 = Volatile.Read(ref _captureEmbedding);
        float[] emb1 = Volatile.Read(ref _linearAecEmbedding) ?? emb0;
        EmitSteps(s0.BufferedSpan, steps, emb0, dstH0, dstW0, dstQ0, dstStepRms0);
        EmitSteps(s1.BufferedSpan, steps, emb1, dstH1, dstW1, dstQ1, dstStepRms1);
        s0.ConsumeSteps(steps);
        s1.ConsumeSteps(steps);
        return steps;
    }

    public bool ProjectPooledStats(ReadOnlySpan<double> mean, ReadOnlySpan<double> std, Span<float> dstEmbedding)
    {
        if (mean.Length < EmbeddingSize || std.Length < EmbeddingSize || dstEmbedding.Length < EmbeddingSize)
            return false;
        for (int i = 0; i < EmbeddingSize; i++)
            dstEmbedding[i] = (float)mean[i];
        return SpeakerEmbeddingMath.TryNormalizeInPlace(dstEmbedding.Slice(0, EmbeddingSize));
    }

    public float[] ExtractUtteranceEmbedding(
        ReadOnlySpan<float> pcmSamples,
        ReadOnlySpan<float> activeStepMask = default,
        ReadOnlySpan<float> deviceResidualPrior = default)
    {
        Interlocked.Increment(ref _extractCallCount);
        if (!deviceResidualPrior.IsEmpty)
            LastDeviceResidualPrior = deviceResidualPrior.ToArray();
        if (StepEmbeddingSelector is { } sel)
            return Normalize(sel(pcmSamples));
        return (float[])Volatile.Read(ref _captureEmbedding).Clone();
    }

    public bool TryAccumulateDeviceResidual(ReadOnlySpan<float> pcmSamples, float minFrameRms, Span<double> dstResidualSum, out int frameCount)
    {
        frameCount = 0;
        if (pcmSamples.Length < FrameLengthSamples || dstResidualSum.Length < FeatureDim)
            return false;

        int frames = (pcmSamples.Length - FrameLengthSamples) / FrameShiftSamples + 1;
        double minEnergy = (double)minFrameRms * minFrameRms;
        for (int f = 0; f < frames; f++)
        {
            int off = f * FrameShiftSamples;
            double energy = 0;
            for (int k = 0; k < FrameLengthSamples; k++)
            {
                double v = pcmSamples[off + k];
                energy += v * v;
            }
            if (energy / FrameLengthSamples < minEnergy)
                continue;
            for (int d = 0; d < FeatureDim; d++)
                dstResidualSum[d] += (d + 1) * 0.05;
            frameCount++;
        }
        return frameCount > 0;
    }

    public float[] ExtractEmbedding(ReadOnlySpan<float> samples) => ExtractUtteranceEmbedding(samples);
    public float CompareEmbeddings(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2)
        => SpeakerEmbeddingMath.CosineSimilarity(embedding1, embedding2);
    public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2)
        => CompareEmbeddings(ExtractEmbedding(samples1), ExtractEmbedding(samples2));
    public void Enroll(string speakerName, ReadOnlySpan<float> samples) { }
    public bool Unenroll(string speakerName) => false;
    public void FeedAudio(ReadOnlySpan<float> samples) => _ = OnResult;
    public void Reset() { }
    public void Dispose() { }

    public static float[] Normalize(float[] vector)
    {
        float[] copy = (float[])vector.Clone();
        if (!SpeakerEmbeddingMath.TryNormalizeInPlace(copy))
            throw new ArgumentException("Vector must be finite and non-zero.", nameof(vector));
        return copy;
    }

    private void EmitSteps(ReadOnlySpan<float> pcm, int steps, float[] defaultEmb, Span<float> dstH, Span<float> dstW, Span<float> dstQ, Span<float> dstRms)
    {
        int support = FrameShiftSamples + FrameLengthSamples;
        for (int s = 0; s < steps; s++)
        {
            int start = s * StepSamples;
            ReadOnlySpan<float> span = pcm.Slice(start, Math.Min(support, pcm.Length - start));
            double energy = 0;
            for (int k = 0; k < span.Length; k++)
                energy += (double)span[k] * span[k];
            float rms = (float)Math.Sqrt(energy / Math.Max(1, span.Length));
            float[] emb = StepEmbeddingSelector is { } sel ? Normalize(sel(span)) : defaultEmb;
            float q = StepQualitySelector is { } qSel ? qSel(span) : _stepQualityQ;

            emb.AsSpan(0, FrameEmbeddingDim).CopyTo(dstH.Slice(s * FrameEmbeddingDim, FrameEmbeddingDim));
            dstW.Slice(s * FrameEmbeddingDim, FrameEmbeddingDim).Fill(1f);
            dstQ[s] = q;
            if (!dstRms.IsEmpty)
                dstRms[s] = rms;
        }
    }

    private int CountSteps(int totalSamples) => totalSamples < FrameLengthSamples ? 0 : ((totalSamples - FrameLengthSamples) / FrameShiftSamples + 1) / 2;

    private static float[] CreateUnitVector(int length, int axis)
    {
        var vector = new float[length];
        vector[axis] = 1f;
        return vector;
    }

    private sealed class FakeStreamingState(int cacheFloats, int stepSamples) : IStreamingSpeakerState
    {
        private readonly List<float> _pcm = [];
        public int CacheFloats { get; } = cacheFloats;
        public int BufferedSampleCount => _pcm.Count;
        public ReadOnlySpan<float> BufferedSpan => System.Runtime.InteropServices.CollectionsMarshal.AsSpan(_pcm);
        public void Append(ReadOnlySpan<float> samples) { for (int i = 0; i < samples.Length; i++) _pcm.Add(samples[i]); }
        public void ConsumeSteps(int steps) => _pcm.RemoveRange(0, Math.Min(_pcm.Count, steps * stepSamples));
        public void Reset() => _pcm.Clear();
        public void Dispose() => _pcm.Clear();
    }
}
