using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.State;

/// <summary>
/// Safe in-memory rolling owner prototype adapted strictly from high-confidence, non-echo-dominated
/// matches within the active stream. Never persisted to disk and always tethered to the enrolled
/// clean centroid so long-running sessions cannot drift toward non-owner voices. Computes and caches
/// AS-Norm cohort statistics alongside every updated centroid. Cleared on Start, Stop, stream reset,
/// or any explicit non-echo impostor mismatch.
/// </summary>
internal sealed class SessionOwnerPrototypeBank
{
    private const float EnrolledTetherWeight = 0.70f;
    private const float SessionAdaptationWeight = 0.30f;
    private const int MaxAdaptationObservations = 6;

    private readonly object _lock = new();
    private readonly bool _enabled;
    private readonly float[]? _enrolledCentroid;
    private readonly SpeakerAsNormCohort? _cohort;
    private readonly int _topKOverride;
    private readonly float _minStd;
    private double[]? _sessionMean;
    private int _observationCount;
    private long _streamEpoch;
    private Snapshot? _snapshot;

    public SessionOwnerPrototypeBank(bool enabled, float[]? enrolledCentroid, SpeakerAsNormCohort cohort, int topKOverride, float minStd)
    {
        ArgumentNullException.ThrowIfNull(cohort);
        _cohort = cohort;
        _topKOverride = topKOverride;
        _minStd = minStd;
        _enabled = enabled && enrolledCentroid is { Length: > 0 } && SpeakerEmbeddingMath.IsFiniteNonZero(enrolledCentroid);
        if (_enabled)
            _enrolledCentroid = (float[])enrolledCentroid!.Clone();
    }

    public float[]? TetheredCentroid => Volatile.Read(ref _snapshot)?.Centroid;

    public float[]? GetTetheredCentroid(long streamEpoch)
        => Volatile.Read(ref _snapshot) is { } snap && snap.StreamEpoch == streamEpoch ? snap.Centroid : null;

    public bool TryGetTetheredCentroid(long streamEpoch, out float[] centroid, out SpeakerAsNormStats cohortStats)
    {
        if (Volatile.Read(ref _snapshot) is { } snap && snap.StreamEpoch == streamEpoch && snap.CohortStats.IsValid)
        {
            centroid = snap.Centroid;
            cohortStats = snap.CohortStats;
            return true;
        }

        centroid = [];
        cohortStats = default;
        return false;
    }

    public void ObserveHighConfidenceOwner(long streamEpoch, ReadOnlySpan<float> embedding)
    {
        if (!_enabled
            || _enrolledCentroid is null
            || _cohort is null
            || embedding.Length != _enrolledCentroid.Length
            || !SpeakerEmbeddingMath.IsFiniteNonZero(embedding))
        {
            return;
        }

        lock (_lock)
        {
            if (_streamEpoch != streamEpoch)
            {
                _streamEpoch = streamEpoch;
                _observationCount = 0;
                _sessionMean = null;
                Volatile.Write(ref _snapshot, null);
            }

            _sessionMean ??= new double[_enrolledCentroid.Length];
            int nextCount = _observationCount < MaxAdaptationObservations ? _observationCount + 1 : MaxAdaptationObservations;
            double alpha = 1.0 / nextCount;
            for (int i = 0; i < _sessionMean.Length; i++)
                _sessionMean[i] += alpha * (embedding[i] - _sessionMean[i]);
            _observationCount = nextCount;

            var sessionUnit = new float[_sessionMean.Length];
            for (int i = 0; i < _sessionMean.Length; i++)
                sessionUnit[i] = (float)_sessionMean[i];
            if (!SpeakerEmbeddingMath.TryNormalizeInPlace(sessionUnit))
                return;

            var tethered = new float[_enrolledCentroid.Length];
            for (int i = 0; i < tethered.Length; i++)
                tethered[i] = EnrolledTetherWeight * _enrolledCentroid[i] + SessionAdaptationWeight * sessionUnit[i];
            if (SpeakerEmbeddingMath.TryNormalizeInPlace(tethered)
                && _cohort.TryComputeStats(tethered, _topKOverride, _minStd, out SpeakerAsNormStats tetheredStats))
            {
                Volatile.Write(ref _snapshot, new Snapshot(streamEpoch, tethered, tetheredStats));
            }
        }
    }

    public void ResetIfEpoch(long streamEpoch)
    {
        lock (_lock)
        {
            if (_streamEpoch != streamEpoch)
                return;
            _observationCount = 0;
            _sessionMean = null;
            Volatile.Write(ref _snapshot, null);
        }
    }

    public void Reset()
    {
        lock (_lock)
        {
            _streamEpoch = 0;
            _observationCount = 0;
            _sessionMean = null;
            Volatile.Write(ref _snapshot, null);
        }
    }

    private sealed record Snapshot(long StreamEpoch, float[] Centroid, SpeakerAsNormStats CohortStats);
}
