using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Modules.Speaker.State;

/// <summary>
/// Owns the recent owner-match prior and its lifecycle/concurrency invariants. Cleared on Start,
/// Stop, and explicit non-echo impostor mismatches; invalidated on stream epoch changes; pauses
/// sample decay while TTS playback is active so long assistant replies do not prematurely expire
/// session continuity; and guarded by run generation so late concurrent queries cannot restore stale state.
/// </summary>
internal sealed class RecentOwnerMatchState
{
    private readonly object _lock = new();
    private long _runGeneration;
    private bool _active;
    private bool _hasObservedEpoch;
    private long _observedStreamEpoch;
    private int _hasMatchVolatile;
    private bool _hasMatch;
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
                return new Snapshot(_runGeneration, false, 0, 0, 0);

            AdvanceObservedEpochLocked(currentTimelineEpoch);
            return new Snapshot(_runGeneration, _hasMatch, _lastMatchEpoch, _lastMatchEvidenceEnd, _playbackSamplesSinceMatch);
        }
    }

    public bool TryRecordMatch(long expectedRunGeneration, long streamEpoch, long evidenceEndSampleExclusive)
    {
        if (evidenceEndSampleExclusive <= 0)
            return false;

        lock (_lock)
        {
            if (!_active || _runGeneration != expectedRunGeneration)
                return false;
            if (_hasObservedEpoch && _observedStreamEpoch != streamEpoch)
                return false;

            if (!_hasMatch || _lastMatchEpoch != streamEpoch)
            {
                _hasObservedEpoch = true;
                _observedStreamEpoch = streamEpoch;
                _hasMatch = true;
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
        Volatile.Write(ref _hasMatchVolatile, 0);
        _lastMatchEpoch = 0;
        _lastMatchEvidenceEnd = 0;
        _playbackSamplesSinceMatch = 0;
    }

    internal readonly record struct Snapshot(
        long RunGeneration,
        bool HasMatch,
        long LastMatchEpoch,
        long LastMatchEvidenceEnd,
        long PlaybackSamplesSinceMatch = 0)
    {
        public bool AppliesTo(in SpeakerEvidenceQuery query, SpeakerDecisionPolicy.PurposePolicy policy)
        {
            if (!HasMatch || policy.RecentOwnerPriorSamples <= 0 || query.StreamEpoch != LastMatchEpoch)
                return false;
            if (query.CandidateStartSample > LastMatchEvidenceEnd)
            {
                long elapsedSamples = query.CandidateStartSample - LastMatchEvidenceEnd;
                long activeGap = Math.Max(0, elapsedSamples - Math.Max(0, PlaybackSamplesSinceMatch));
                return activeGap <= policy.RecentOwnerPriorSamples;
            }
            return query.CandidateEndSampleExclusive >= LastMatchEvidenceEnd;
        }
    }
}
