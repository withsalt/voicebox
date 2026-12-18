using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.State;

/// <summary>
/// Thread-safe rolling store of active TTS competitor embeddings learned from both pure playback
/// render reference audio and confirmed post-AEC acoustic residual-echo intervals. Partitions
/// capacity between dry-render and acoustic-echo prototypes so dry updates never evict real
/// echo-path prototypes. Publishes immutable snapshots for lock-free reads during online scoring.
/// </summary>
internal sealed class SpeakerCompetitorBank
{
    private const float DuplicateCosineThreshold = 0.985f;

    private readonly object _lock = new();
    private readonly int _maxPrototypes;
    private readonly int _maxRenderPrototypes;
    private readonly int _maxEchoPrototypes;
    private readonly List<float[]> _renderPrototypes = [];
    private readonly List<float[]> _echoPrototypes = [];
    private long _generation;
    private SpeakerCompetitorSnapshot _snapshot = SpeakerCompetitorSnapshot.Empty;

    public SpeakerCompetitorBank(int maxPrototypes)
    {
        if (maxPrototypes < 0)
            throw new ArgumentOutOfRangeException(nameof(maxPrototypes));
        _maxPrototypes = maxPrototypes;
        _maxEchoPrototypes = maxPrototypes >= 2 ? Math.Max(1, maxPrototypes / 2) : maxPrototypes;
        _maxRenderPrototypes = maxPrototypes >= 2 ? maxPrototypes - _maxEchoPrototypes : maxPrototypes;
    }

    public int MaxPrototypes => _maxPrototypes;

    public SpeakerCompetitorSnapshot Snapshot => Volatile.Read(ref _snapshot);

    public bool ObservePrototype(ReadOnlySpan<float> embedding, bool isAcousticEcho = false)
    {
        if (_maxPrototypes <= 0 || embedding.IsEmpty || !SpeakerEmbeddingMath.IsFiniteNonZero(embedding))
            return false;

        var normalized = new float[embedding.Length];
        embedding.CopyTo(normalized);
        if (!SpeakerEmbeddingMath.TryNormalizeInPlace(normalized))
            return false;

        lock (_lock)
        {
            if ((_renderPrototypes.Count > 0 && _renderPrototypes[0].Length != normalized.Length) ||
                (_echoPrototypes.Count > 0 && _echoPrototypes[0].Length != normalized.Length))
            {
                _renderPrototypes.Clear();
                _echoPrototypes.Clear();
            }

            List<float[]> targetList = isAcousticEcho ? _echoPrototypes : _renderPrototypes;
            int targetCap = isAcousticEcho ? _maxEchoPrototypes : _maxRenderPrototypes;
            if (targetCap <= 0)
                return false;

            int duplicateIndex = -1;
            for (int i = 0; i < targetList.Count; i++)
            {
                if (SpeakerEmbeddingMath.CosineSimilarity(targetList[i], normalized) >= DuplicateCosineThreshold)
                {
                    duplicateIndex = i;
                    break;
                }
            }

            if (duplicateIndex >= 0)
            {
                targetList[duplicateIndex] = normalized;
            }
            else
            {
                if (targetList.Count >= targetCap)
                    targetList.RemoveAt(0);
                targetList.Add(normalized);
            }

            var combined = new List<float[]>(_echoPrototypes.Count + _renderPrototypes.Count);
            combined.AddRange(_echoPrototypes);
            combined.AddRange(_renderPrototypes);
            if (combined.Count > _maxPrototypes)
                combined.RemoveRange(_maxPrototypes, combined.Count - _maxPrototypes);

            float[] centroid = SpeakerEmbeddingMath.NormalizedMean(combined);
            if (centroid.Length == 0)
                return false;

            long nextGeneration = checked(++_generation);
            var snapshot = new SpeakerCompetitorSnapshot(nextGeneration, centroid, combined.ToArray());
            Volatile.Write(ref _snapshot, snapshot);
            return true;
        }
    }

    public void Reset()
    {
        lock (_lock)
        {
            _renderPrototypes.Clear();
            _echoPrototypes.Clear();
            _generation = checked(_generation + 1);
            Volatile.Write(ref _snapshot, new SpeakerCompetitorSnapshot(_generation, [], []));
        }
    }
}
