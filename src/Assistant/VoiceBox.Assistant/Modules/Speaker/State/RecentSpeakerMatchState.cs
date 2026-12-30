using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.State;

/// <summary>
/// Owns the multi-user recent-speaker match prior and its lifecycle/concurrency invariants.
/// Tracks <see cref="Snapshot.LastMatchedUserId"/> so short-utterance relaxation only benefits the
/// same speaker when they already lead in raw 1:N scoring, switches cleanly when another enrolled
/// user speaks, clears on explicit non-echo impostor/conflict rejections, invalidates on stream
/// epoch changes, and pauses sample decay during active TTS playback.
/// </summary>
internal sealed class RecentSpeakerMatchState
{
    private readonly object _lock = new();
    private long _runGeneration;
    private bool _active;
    private bool _hasObservedEpoch;
    private long _observedStreamEpoch;
    private int _hasMatchVolatile;
    private bool _hasMatch;
    private string? _lastMatchedUserId;
    private long _lastMatchEpoch;
    private long _lastMatchEvidenceEnd;
    private long _playbackSamplesSinceMatch;

    public void ResetForStart()
    {
        lock (_lock)
        {
            _runGeneration++;
            _active = true;
            _hasObservedEpoch = false;
            _observedStreamEpoch = 0;
            ClearMatchLocked();
        }
    }

    public void ResetForStop()
    {
        lock (_lock)
        {
            _runGeneration++;
            _active = false;
            _hasObservedEpoch = false;
            _observedStreamEpoch = 0;
            ClearMatchLocked();
        }
    }

    public void ObserveStreamEpoch(long streamEpoch)
    {
        lock (_lock)
        {
            if (!_active)
                return;
            AdvanceObservedEpochLocked(streamEpoch);
        }
    }

    public void ObservePlaybackSamples(long streamEpoch, long sampleCount)
    {
        if (sampleCount <= 0 || Volatile.Read(ref _hasMatchVolatile) == 0)
            return;

        lock (_lock)
        {
            if (!_active || !_hasMatch || _lastMatchEpoch != streamEpoch)
                return;
            _playbackSamplesSinceMatch = checked(_playbackSamplesSinceMatch + sampleCount);
        }
    }

    public void InvalidateCurrentStream()
    {
        lock (_lock)
        {
            if (!_active)
                return;
            _runGeneration++;
            ClearMatchLocked();
        }
    }

    public void ClearMatch(long expectedRunGeneration, long streamEpoch, long evidenceEndSampleExclusive)
    {
        if (Volatile.Read(ref _hasMatchVolatile) == 0)
            return;

        lock (_lock)
        {
            if (!_active
                || _runGeneration != expectedRunGeneration
                || !_hasMatch
                || _lastMatchEpoch != streamEpoch
                || evidenceEndSampleExclusive < _lastMatchEvidenceEnd)
            {
                return;
            }
            ClearMatchLocked();
        }
    }

    public Snapshot CaptureSnapshot(long currentTimelineEpoch)
    {
        lock (_lock)
        {
            if (!_active)
                return new Snapshot(_runGeneration, false, null, 0, 0, 0);

            AdvanceObservedEpochLocked(currentTimelineEpoch);
            return new Snapshot(_runGeneration, _hasMatch, _lastMatchedUserId, _lastMatchEpoch, _lastMatchEvidenceEnd, _playbackSamplesSinceMatch);
        }
    }

    public bool TryRecordMatch(long expectedRunGeneration, string userId, long streamEpoch, long evidenceEndSampleExclusive)
    {
        if (string.IsNullOrWhiteSpace(userId) || evidenceEndSampleExclusive <= 0)
            return false;

        lock (_lock)
        {
            if (!_active || _runGeneration != expectedRunGeneration)
                return false;
            if (_hasObservedEpoch && _observedStreamEpoch != streamEpoch)
                return false;

            if (!_hasMatch || _lastMatchEpoch != streamEpoch || !string.Equals(_lastMatchedUserId, userId, StringComparison.Ordinal))
            {
                if (_hasMatch && _lastMatchEpoch == streamEpoch && evidenceEndSampleExclusive <= _lastMatchEvidenceEnd)
                    return false;

                _hasObservedEpoch = true;
                _observedStreamEpoch = streamEpoch;
                _hasMatch = true;
                _lastMatchedUserId = userId;
                Volatile.Write(ref _hasMatchVolatile, 1);
                _lastMatchEpoch = streamEpoch;
                _lastMatchEvidenceEnd = evidenceEndSampleExclusive;
                _playbackSamplesSinceMatch = 0;
                return true;
            }

            if (evidenceEndSampleExclusive <= _lastMatchEvidenceEnd)
                return false;

            _lastMatchEvidenceEnd = evidenceEndSampleExclusive;
            _playbackSamplesSinceMatch = 0;
            return true;
        }
    }

    private void AdvanceObservedEpochLocked(long streamEpoch)
    {
        if (_hasObservedEpoch && _observedStreamEpoch == streamEpoch)
            return;

        _hasObservedEpoch = true;
        _observedStreamEpoch = streamEpoch;
        if (_hasMatch && _lastMatchEpoch != streamEpoch)
            ClearMatchLocked();
    }

    private void ClearMatchLocked()
    {
        _hasMatch = false;
        _lastMatchedUserId = null;
        Volatile.Write(ref _hasMatchVolatile, 0);
        _lastMatchEpoch = 0;
        _lastMatchEvidenceEnd = 0;
        _playbackSamplesSinceMatch = 0;
    }

    internal readonly record struct Snapshot(
        long RunGeneration,
        bool HasMatch,
        string? LastMatchedUserId,
        long LastMatchEpoch,
        long LastMatchEvidenceEnd,
        long PlaybackSamplesSinceMatch = 0)
    {
        public bool AppliesTo(string? candidateUserId, in SpeakerEvidenceQuery query, SpeakerDecisionPolicy.PurposePolicy policy)
        {
            if (!HasMatch
                || string.IsNullOrEmpty(LastMatchedUserId)
                || !string.Equals(LastMatchedUserId, candidateUserId, StringComparison.Ordinal)
                || policy.RecentSpeakerPriorSamples <= 0
                || query.StreamEpoch != LastMatchEpoch)
            {
                return false;
            }
            if (query.CandidateStartSample > LastMatchEvidenceEnd)
            {
                long elapsedSamples = query.CandidateStartSample - LastMatchEvidenceEnd;
                long activeGap = Math.Max(0, elapsedSamples - Math.Max(0, PlaybackSamplesSinceMatch));
                return activeGap <= policy.RecentSpeakerPriorSamples;
            }
            return query.CandidateEndSampleExclusive >= LastMatchEvidenceEnd;
        }
    }
}
