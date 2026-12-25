using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeSpeakerFeatureService : ISpeakerFeatureService
{
    private int _waveformExtractCallCount;
    private int _featureExtractCallCount;
    private int _computedFrameCount;
    private int _lastFeatureFrameCount;
    private int _lastChannelMeanLength;
    private float[]? _lastChannelMean;
    private float _lastCmnShrinkageFrames;
    private float[] _captureEmbedding;
    private bool _hasCohortPathOverride;
    private string? _cohortPathOverride;

    public FakeSpeakerFeatureService(
        int sampleRate = 16000,
        int embeddingSize = 4,
        int windowSamples = 4000,
        int hopSamples = 2000,
        float threshold = 0.65f,
        int featureDim = 8)
    {
        SampleRate = sampleRate;
        EmbeddingSize = embeddingSize;
        StreamingWindowSamples = windowSamples;
        StreamingHopSamples = hopSamples;
        Threshold = threshold;
        FeatureDim = featureDim;
        FrameLengthSamples = sampleRate * 25 / 1000;
        FrameShiftSamples = sampleRate * 10 / 1000;
        _captureEmbedding = FakeSpeakerService.Normalize(CreateUnitVector(embeddingSize, 0));
    }

    public int EmbeddingSize { get; }
    public int SampleRate { get; }
    public float Threshold { get; }
    public int StreamingWindowSamples { get; }
    public int StreamingHopSamples { get; }
    public int FeatureDim { get; }
    public int FrameLengthSamples { get; }
    public int FrameShiftSamples { get; }
    public string? ModelId { get; set; }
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
    public int WaveformExtractCallCount => Volatile.Read(ref _waveformExtractCallCount);
    public int FeatureExtractCallCount => Volatile.Read(ref _featureExtractCallCount);
    public int ComputedFrameCount => Volatile.Read(ref _computedFrameCount);
    public int LastFeatureFrameCount => Volatile.Read(ref _lastFeatureFrameCount);
    public int LastChannelMeanLength => Volatile.Read(ref _lastChannelMeanLength);
    public float[]? LastChannelMean => Volatile.Read(ref _lastChannelMean);
    public float LastCmnShrinkageFrames => Volatile.Read(ref _lastCmnShrinkageFrames);
    public IReadOnlyCollection<string> EnrolledSpeakers => Array.Empty<string>();
    public event EventHandler<SpeakerEventArgs>? OnResult;

    public void SetCaptureEmbedding(float[] embedding) => Volatile.Write(ref _captureEmbedding, FakeSpeakerService.Normalize(embedding));

    public void ComputeRawFrameFeatures(ReadOnlySpan<float> samples, Span<float> destination, out int frameCount)
    {
        if (samples.Length < FrameLengthSamples)
        {
            frameCount = 0;
            return;
        }

        frameCount = (samples.Length - FrameLengthSamples) / FrameShiftSamples + 1;
        if (destination.Length < frameCount * FeatureDim)
            throw new ArgumentException("Destination buffer is too small.", nameof(destination));

        for (int f = 0; f < frameCount; f++)
        {
            int offset = f * FrameShiftSamples;
            float energy = 0f;
            for (int i = 0; i < FrameLengthSamples; i++)
            {
                float s = samples[offset + i];
                energy += s * s;
            }
            float rms = MathF.Sqrt(energy / FrameLengthSamples);
            int row = f * FeatureDim;
            for (int d = 0; d < FeatureDim; d++)
                destination[row + d] = rms + (d + 1) * 0.1f;
        }

        Interlocked.Add(ref _computedFrameCount, frameCount);
    }

    public float[] ExtractEmbeddingFromFeatures(
        ReadOnlySpan<float> rawFbankFrames,
        int frameCount,
        ReadOnlySpan<float> channelMeanReference = default,
        float cmnShrinkageReferenceFrames = 0f)
    {
        Interlocked.Increment(ref _featureExtractCallCount);
        Volatile.Write(ref _lastFeatureFrameCount, frameCount);
        Volatile.Write(ref _lastChannelMeanLength, channelMeanReference.Length);
        Volatile.Write(ref _lastChannelMean, channelMeanReference.IsEmpty ? null : channelMeanReference.ToArray());
        Volatile.Write(ref _lastCmnShrinkageFrames, cmnShrinkageReferenceFrames);
        float[] vector = Volatile.Read(ref _captureEmbedding);
        return (float[])vector.Clone();
    }

    public float[] ExtractEmbedding(ReadOnlySpan<float> samples)
    {
        Interlocked.Increment(ref _waveformExtractCallCount);
        float[] vector = Volatile.Read(ref _captureEmbedding);
        return (float[])vector.Clone();
    }

    public float CompareEmbeddings(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2)
        => SpeakerEmbeddingMath.CosineSimilarity(embedding1, embedding2);

    public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2)
        => CompareEmbeddings(ExtractEmbedding(samples1), ExtractEmbedding(samples2));

    public void Enroll(string speakerName, ReadOnlySpan<float> samples) { }

    public bool Unenroll(string speakerName) => false;

    public void FeedAudio(ReadOnlySpan<float> samples) => _ = OnResult;

    public void Reset() { }

    public void Dispose() { }

    private static float[] CreateUnitVector(int length, int axis)
    {
        var vector = new float[length];
        vector[axis] = 1f;
        return vector;
    }
}
