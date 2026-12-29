using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

/// <summary>Legacy non-streaming <see cref="ISpeakerService"/> stub used to verify fail-closed composition rejection.</summary>
internal sealed class FakeNonStreamingSpeakerService(int embeddingSize = 192) : ISpeakerService
{
    public int EmbeddingSize { get; } = embeddingSize;
    public int SampleRate => 16000;
    public float Threshold => 0.65f;
    public int StreamingWindowSamples => 8000;
    public int StreamingHopSamples => 3200;
    public string? ModelId => "legacy-non-streaming";
    public string? ModelDigest => "legacy-digest";
    public string? CohortPath => TestSpeakerCohort.GetOrCreatePath(EmbeddingSize, ModelDigest);
    public IReadOnlyCollection<string> EnrolledSpeakers => Array.Empty<string>();
    public event EventHandler<SpeakerEventArgs>? OnResult;

    public float[] ExtractEmbedding(ReadOnlySpan<float> samples)
    {
        var v = new float[EmbeddingSize];
        v[0] = 1f;
        return v;
    }

    public float CompareEmbeddings(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2)
        => SpeakerEmbeddingMath.CosineSimilarity(embedding1, embedding2);
    public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2) => 1f;
    public void Enroll(string speakerName, ReadOnlySpan<float> samples) { }
    public bool Unenroll(string speakerName) => false;
    public void FeedAudio(ReadOnlySpan<float> samples) => _ = OnResult;
    public void Reset() { }
    public void Dispose() { }
}
