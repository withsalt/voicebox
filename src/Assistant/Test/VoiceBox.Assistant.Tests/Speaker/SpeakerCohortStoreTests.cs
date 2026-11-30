using VoiceBox.Assistant.Modules.Speaker.Enrollment;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;
using Xunit;

#pragma warning disable CS0067

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerCohortStoreTests : IDisposable
{
    private readonly List<string> _tempFiles = [];

    [Fact]
    public async Task SaveAndLoad_RoundTripsNormalizedCohortAndValidatesMetadataFailClosed()
    {
        var service = new ScriptedSpeakerService();
        string path = TempFile();
        var embeddings = new List<float[]>(8);
        for (int i = 0; i < 8; i++)
        {
            var v = new float[8];
            v[i] = 1f;
            v[(i + 1) % 8] = 0.25f;
            Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(v));
            embeddings.Add(v);
        }

        await SpeakerCohortStore.SaveAsync(service, path, embeddings);
        SpeakerCohort loaded = SpeakerCohortStore.Load(service, path, topK: 5);

        Assert.True(loaded.IsUsable);
        Assert.Equal(8, loaded.Count);
        Assert.Equal(8, loaded.EmbeddingSize);
        Assert.Equal(5, loaded.TopK);
        Assert.True(loaded.ComputeTopKStats(embeddings[0], out float mean, out float std));
        Assert.True(float.IsFinite(mean) && std >= 0.05f);

        // Fail closed when service type / sample rate does not match.
        var mismatchedService = new MismatchedSpeakerService();
        Assert.Throws<InvalidDataException>(() => SpeakerCohortStore.Load(mismatchedService, path, topK: 5));

        // Fail closed when file is missing.
        Assert.Throws<InvalidOperationException>(() => SpeakerCohortStore.Load(service, TempFile(), topK: 5));

        // Fail closed when JSON schema is wrong.
        string badSchema = TempFile();
        await File.WriteAllTextAsync(badSchema, """{"formatVersion":99,"schema":"unknown"}""");
        Assert.Throws<InvalidDataException>(() => SpeakerCohortStore.Load(service, badSchema, topK: 5));
    }

    [Fact]
    public void CompetitorBank_DeduplicatesRollingPrototypesAndPublishesImmutableSnapshots()
    {
        var bank = new SpeakerCompetitorBank(maxPrototypes: 2);
        Assert.False(bank.Snapshot.IsUsable);

        float[] ttsA = [0f, 1f, 0f, 0f];
        float[] ttsANearDup = [0f, 0.995f, 0.0998f, 0f];
        float[] ttsB = [0f, 0f, 1f, 0f];
        float[] ttsC = [0f, 0f, 0f, 1f];

        Assert.True(bank.ObservePrototype(ttsA));
        SpeakerCompetitorSnapshot snap1 = bank.Snapshot;
        Assert.True(snap1.IsUsable);
        Assert.Equal(1, snap1.Generation);
        Assert.Single(snap1.Prototypes);

        // Near-duplicate refreshes existing prototype rather than consuming a new slot.
        Assert.True(bank.ObservePrototype(ttsANearDup));
        SpeakerCompetitorSnapshot snap2 = bank.Snapshot;
        Assert.Equal(2, snap2.Generation);
        Assert.Single(snap2.Prototypes);

        Assert.True(bank.ObservePrototype(ttsB));
        Assert.Equal(2, bank.Snapshot.Prototypes.Count);

        // Adding a third distinct TTS voice evicts the oldest prototype while keeping immutable snap2 intact.
        Assert.True(bank.ObservePrototype(ttsC));
        SpeakerCompetitorSnapshot snap4 = bank.Snapshot;
        Assert.Equal(4, snap4.Generation);
        Assert.Equal(2, snap4.Prototypes.Count);
        Assert.Single(snap2.Prototypes);

        bank.Reset();
        Assert.False(bank.Snapshot.IsUsable);
        Assert.True(bank.Snapshot.Generation > snap4.Generation);
    }

    private string TempFile()
    {
        string path = Path.Combine(Path.GetTempPath(), $"voicebox-cohort-test-{Guid.NewGuid():N}.json");
        _tempFiles.Add(path);
        return path;
    }

    public void Dispose()
    {
        foreach (string path in _tempFiles)
        {
            try { File.Delete(path); }
            catch { }
        }
    }

    private sealed class MismatchedSpeakerService : ISpeakerService
    {
        public int EmbeddingSize => 8;
        public int SampleRate => 8000;
        public float Threshold => 0.5f;
        public int StreamingWindowSamples => 8000;
        public int StreamingHopSamples => 1600;
        public IReadOnlyCollection<string> EnrolledSpeakers => [];
        public event EventHandler<SpeakerEventArgs>? OnResult;
        public float[] ExtractEmbedding(ReadOnlySpan<float> samples) => new float[8];
        public float CompareEmbeddings(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2) => 0f;
        public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2) => 0f;
        public void Enroll(string speakerName, ReadOnlySpan<float> samples) { }
        public bool Unenroll(string speakerName) => false;
        public void FeedAudio(ReadOnlySpan<float> samples) { }
        public void Reset() { }
        public void Dispose() { }
    }
}
