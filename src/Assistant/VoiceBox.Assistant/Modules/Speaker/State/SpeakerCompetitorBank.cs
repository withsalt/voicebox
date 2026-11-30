using VoiceBox.Assistant.Modules.Speaker.Enrollment;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.State;

/// <summary>
/// Thread-safe rolling store of active TTS competitor embeddings learned from pure playback render
/// reference audio. Publishes immutable snapshots for lock-free reads during online scoring.
/// </summary>
internal sealed class SpeakerCompetitorBank
{
    private const float DuplicateCosineThreshold = 0.985f;

    private readonly object _lock = new();
    private readonly int _maxPrototypes;
    private readonly List<float[]> _prototypes = [];
    private long _generation;
    private SpeakerCompetitorSnapshot _snapshot = SpeakerCompetitorSnapshot.Empty;

    public SpeakerCompetitorBank(int maxPrototypes)
    {
        if (maxPrototypes < 0)
            throw new ArgumentOutOfRangeException(nameof(maxPrototypes));
        _maxPrototypes = maxPrototypes;
    }

    public int MaxPrototypes => _maxPrototypes;

    public SpeakerCompetitorSnapshot Snapshot => Volatile.Read(ref _snapshot);

    public bool ObservePrototype(ReadOnlySpan<float> embedding)
    {
        if (_maxPrototypes <= 0 || embedding.IsEmpty || !SpeakerEmbeddingMath.IsFiniteNonZero(embedding))
            return false;

        var normalized = new float[embedding.Length];
        embedding.CopyTo(normalized);
        if (!SpeakerEmbeddingMath.TryNormalizeInPlace(normalized))
            return false;

        lock (_lock)
        {
            if (_prototypes.Count > 0 && _prototypes[0].Length != normalized.Length)
                _prototypes.Clear();

            int duplicateIndex = -1;
            for (int i = 0; i < _prototypes.Count; i++)
            {
                if (SpeakerEmbeddingMath.CosineSimilarity(_prototypes[i], normalized) >= DuplicateCosineThreshold)
                {
                    duplicateIndex = i;
                    break;
                }
            }

            if (duplicateIndex >= 0)
            {
                _prototypes[duplicateIndex] = normalized;
            }
            else
            {
                if (_prototypes.Count >= _maxPrototypes)
                    _prototypes.RemoveAt(0);
                _prototypes.Add(normalized);
            }

            float[] centroid = SpeakerEmbeddingMath.NormalizedMean(_prototypes);
            if (centroid.Length == 0)
                return false;

            long nextGeneration = checked(++_generation);
            var snapshot = new SpeakerCompetitorSnapshot(nextGeneration, centroid, _prototypes.ToArray());
            Volatile.Write(ref _snapshot, snapshot);
            return true;
        }
    }

    public void Reset()
    {
        lock (_lock)
        {
            _prototypes.Clear();
            _generation = checked(_generation + 1);
            Volatile.Write(ref _snapshot, new SpeakerCompetitorSnapshot(_generation, [], []));
        }
    }
}
