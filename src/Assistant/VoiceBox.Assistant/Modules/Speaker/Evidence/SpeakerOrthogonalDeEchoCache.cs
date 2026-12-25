using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Small bounded cache for bank-independent orthogonal de-echo residuals and their AS-Norm cohort
/// statistics, keyed by window identity and competitor snapshot generation. Eliminates both cross-bank
/// 2x scans and repeated polling rescans on double-talk candidates.
/// </summary>
internal sealed class SpeakerOrthogonalDeEchoCache
{
    private const int Capacity = 8;

    private readonly object _lock = new();
    private readonly Entry[] _entries = new Entry[Capacity];
    private int _nextSlot;

    public bool TryGetOrCompute(
        long streamEpoch,
        long startSample,
        long endSample,
        int modeKey,
        long competitorGeneration,
        ReadOnlySpan<float> embedding,
        float[] closestCompetitor,
        float bestTtsCosine,
        SpeakerAsNormCohort cohort,
        int topKOverride,
        float minStd,
        out float[] orthoVector,
        out float residualNorm,
        out SpeakerAsNormStats orthoStats)
    {
        lock (_lock)
        {
            for (int i = 0; i < Capacity; i++)
            {
                ref readonly Entry e = ref _entries[i];
                if (e.Occupied
                    && e.StreamEpoch == streamEpoch
                    && e.StartSample == startSample
                    && e.EndSample == endSample
                    && e.ModeKey == modeKey
                    && e.CompetitorGeneration == competitorGeneration
                    && ReferenceEquals(e.ClosestCompetitor, closestCompetitor)
                    && e.EmbeddingCopy is not null
                    && e.EmbeddingCopy.AsSpan().SequenceEqual(embedding))
                {
                    if (!e.HasOrthogonal)
                    {
                        orthoVector = [];
                        residualNorm = 0f;
                        orthoStats = default;
                        return false;
                    }

                    orthoVector = e.OrthoVector!;
                    residualNorm = e.ResidualNorm;
                    orthoStats = e.OrthoStats;
                    return true;
                }
            }
        }

        var computedOrtho = new float[embedding.Length];
        SpeakerAsNormStats computedStats = default;
        bool ok = SpeakerEmbeddingMath.TryComputeOrthogonalResidual(embedding, closestCompetitor, bestTtsCosine, computedOrtho, out float computedNorm)
            && cohort.TryComputeStats(computedOrtho, topKOverride, minStd, out computedStats);

        var embCopy = new float[embedding.Length];
        embedding.CopyTo(embCopy);

        lock (_lock)
        {
            int slot = _nextSlot;
            _nextSlot = (slot + 1) % Capacity;
            _entries[slot] = new Entry(
                Occupied: true,
                streamEpoch,
                startSample,
                endSample,
                modeKey,
                competitorGeneration,
                closestCompetitor,
                embCopy,
                HasOrthogonal: ok,
                ok ? computedOrtho : null,
                ok ? computedNorm : 0f,
                computedStats);
        }

        if (!ok)
        {
            orthoVector = [];
            residualNorm = 0f;
            orthoStats = default;
            return false;
        }

        orthoVector = computedOrtho;
        residualNorm = computedNorm;
        orthoStats = computedStats;
        return true;
    }

    private readonly record struct Entry(
        bool Occupied,
        long StreamEpoch,
        long StartSample,
        long EndSample,
        int ModeKey,
        long CompetitorGeneration,
        float[] ClosestCompetitor,
        float[] EmbeddingCopy,
        bool HasOrthogonal,
        float[]? OrthoVector,
        float ResidualNorm,
        SpeakerAsNormStats OrthoStats);
}
