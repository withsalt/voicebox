using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.State;

/// <summary>
/// Owns the recent owner-match prior and its lifecycle/concurrency invariants. Cleared on Start
/// and Stop, invalidated on stream epoch changes, monotonically advanced within the same epoch,
/// and guarded by run generation so late concurrent queries cannot restore stale state.
/// </summary>
internal sealed class RecentOwnerMatchState
{
    private readonly object _lock = new();
    private long _runGeneration;
    private bool _active;
    private bool _hasObservedEpoch;
    private long _observedStreamEpoch;
    private bool _hasMatch;
    private long _lastMatchEpoch;
    private long _lastMatchEvidenceEnd;

    public void ResetForStart()
    {
        lock (_lock)
        {
            _runGeneration++;
            _active = true;
            _hasObservedEpoch = false;
            _observedStreamEpoch = 0;
            _hasMatch = false;
            _lastMatchEpoch = 0;
            _lastMatchEvidenceEnd = 0;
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
            _hasMatch = false;
            _lastMatchEpoch = 0;
            _lastMatchEvidenceEnd = 0;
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

    public void InvalidateCurrentStream()
    {
        lock (_lock)
        {
            if (!_active)
                return;

            _runGeneration++;
            _hasMatch = false;
            _lastMatchEpoch = 0;
            _lastMatchEvidenceEnd = 0;
        }
    }

    public RecentOwnerMatchSnapshot CaptureSnapshot(long currentTimelineEpoch)
    {
        lock (_lock)
        {
            if (!_active)
                return new RecentOwnerMatchSnapshot(_runGeneration, false, 0, 0);

            AdvanceObservedEpochLocked(currentTimelineEpoch);
            return new RecentOwnerMatchSnapshot(_runGeneration, _hasMatch, _lastMatchEpoch, _lastMatchEvidenceEnd);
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
                _lastMatchEpoch = streamEpoch;
                _lastMatchEvidenceEnd = evidenceEndSampleExclusive;
                return true;
            }

            if (evidenceEndSampleExclusive <= _lastMatchEvidenceEnd)
                return false;

            _lastMatchEvidenceEnd = evidenceEndSampleExclusive;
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
        {
            _hasMatch = false;
            _lastMatchEpoch = 0;
            _lastMatchEvidenceEnd = 0;
        }
    }
}
