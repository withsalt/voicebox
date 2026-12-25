using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeSpeakerService : ISpeakerService
{
    private int _extractCallCount;
    private float[] _captureEmbedding;
    private bool _hasCohortPathOverride;
    private string? _cohortPathOverride;

    public FakeSpeakerService(int sampleRate = 16000, int embeddingSize = 4, int windowSamples = 4000, int hopSamples = 2000, float threshold = 0.65f)
    {
        SampleRate = sampleRate;
        EmbeddingSize = embeddingSize;
        StreamingWindowSamples = windowSamples;
        StreamingHopSamples = hopSamples;
        Threshold = threshold;
        _captureEmbedding = Normalize(CreateUnitVector(embeddingSize, 0));
    }

    public int EmbeddingSize { get; }
    public int SampleRate { get; }
    public float Threshold { get; }
    public int StreamingWindowSamples { get; }
    public int StreamingHopSamples { get; }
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
    public int ExtractCallCount => Volatile.Read(ref _extractCallCount);
    public IReadOnlyCollection<string> EnrolledSpeakers => Array.Empty<string>();
    public event EventHandler<SpeakerEventArgs>? OnResult;

    public void SetCaptureEmbedding(float[] embedding) => Volatile.Write(ref _captureEmbedding, Normalize(embedding));

    public float[] ExtractEmbedding(ReadOnlySpan<float> samples)
    {
        Interlocked.Increment(ref _extractCallCount);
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

    public static float[] Normalize(float[] vector)
    {
        float[] copy = (float[])vector.Clone();
        if (!SpeakerEmbeddingMath.TryNormalizeInPlace(copy))
            throw new ArgumentException("Vector must be finite and non-zero.", nameof(vector));
        return copy;
    }

    private static float[] CreateUnitVector(int length, int axis)
    {
        var vector = new float[length];
        vector[axis] = 1f;
        return vector;
    }
}
