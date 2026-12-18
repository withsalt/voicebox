using VoiceBox.Assistant.Modules.BargeIn.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Explicit confirmation transaction: pending, taken (leased) and terminal commit/abort. Only the
/// current lease can commit or abort; late or duplicate operations leave newer candidates alone.
/// Transaction-scoped metadata (<see cref="LocatedVadStart"/> and queued resumed-speech watermark)
/// is cleared across every transaction boundary to prevent ABA leakage between leases.
/// All mutation happens under the near-end state lock.
/// </summary>
internal sealed class NearEndConfirmationJournal
{
    private NearEndConfirmationLease? _pending;
    private NearEndConfirmationLease? _taken;
    private int _hasQueued;
    private long _resumedSpeechEpoch;
    private long _resumedSpeechEndSample;

    public string LastCandidateOutcome { get; set; } = "none";

    // Endpoint VAD can locate a queued plan's first chunk before its end event retires the VAD candidate.
    public (long Generation, long StartSample)? LocatedVadStart { get; private set; }

    public void RecordVadStart(long generation, long sample)
    {
        if (LocatedVadStart is not { } prior || prior.Generation != generation || sample < prior.StartSample)
            LocatedVadStart = (generation, sample);
    }

    public void RecordResumedSpeech(long streamEpoch, long endSampleExclusive)
    {
        if (streamEpoch <= 0 || endSampleExclusive <= 0)
            return;

        if (_resumedSpeechEpoch != streamEpoch)
        {
            _resumedSpeechEpoch = streamEpoch;
            _resumedSpeechEndSample = endSampleExclusive;
        }
        else
        {
            _resumedSpeechEndSample = Math.Max(_resumedSpeechEndSample, endSampleExclusive);
        }
    }

    public void ClearResumedSpeech()
    {
        _resumedSpeechEpoch = 0;
        _resumedSpeechEndSample = 0;
    }

    /// <summary>
    /// Invalidates endpoint-VAD state carried by any queued or leased confirmation after a capture
    /// discontinuity or VAD reset (which drops active VAD speech without firing <c>OnSpeechEnded</c>).
    /// </summary>
    public void InvalidateEndpointVad()
    {
        LocatedVadStart = null;
        if (_pending is { } pending)
            _pending = ClearEndpointVad(in pending);
        if (_taken is { } taken)
            _taken = ClearEndpointVad(in taken);
    }

    public bool HasPending => _pending.HasValue;

    public bool HasQueued => _pending.HasValue || _taken.HasValue;

    public bool HasQueuedVolatile => Volatile.Read(ref _hasQueued) != 0;

    /// <summary>Queues one confirmation. At most one may be pending or taken at a time.</summary>
    public bool TryQueue(in NearEndConfirmationLease lease)
    {
        if (_pending.HasValue || _taken.HasValue)
            return false;

        ClearTransactionMetadata();
        _pending = lease;
        Volatile.Write(ref _hasQueued, 1);
        return true;
    }

    /// <summary>Moves the matching pending confirmation into the caller's lease.</summary>
    public bool TryAcquire(long operationId, out NearEndConfirmationLease lease)
    {
        if (_pending is { } pending && pending.OperationId == operationId)
        {
            _pending = null;
            _taken = pending;
            lease = pending;
            return true;
        }

        lease = default;
        return false;
    }

    /// <summary>The queued or leased confirmation currently in flight.</summary>
    public bool TryPeekActive(out NearEndConfirmationLease lease)
    {
        if (_pending is { } pending)
        {
            lease = pending;
            return true;
        }

        if (_taken is { } taken)
        {
            lease = taken;
            return true;
        }

        lease = default;
        return false;
    }

    /// <summary>Discards a pending confirmation that could not be admitted to the control ingress.</summary>
    public bool TryDiscardPending(long operationId)
    {
        if (_pending is { } pending && pending.OperationId == operationId)
        {
            _pending = null;
            Volatile.Write(ref _hasQueued, _taken.HasValue ? 1 : 0);
            ClearTransactionMetadata();
            return true;
        }

        return false;
    }

    /// <summary>Commits exactly the current lease and returns the authoritative lease and transaction metadata before clearing it.</summary>
    public bool TryCommit(
        in NearEndConfirmationLease lease,
        out NearEndConfirmationLease committedLease,
        out (long Generation, long StartSample)? locatedVadStart,
        out long resumedSpeechEndSample)
    {
        if (_taken is not { } taken || taken.OperationId != lease.OperationId || taken.CandidateId != lease.CandidateId)
        {
            committedLease = default;
            locatedVadStart = null;
            resumedSpeechEndSample = 0;
            return false;
        }

        committedLease = taken;
        locatedVadStart = LocatedVadStart;
        resumedSpeechEndSample = _resumedSpeechEpoch == taken.Selection.StreamEpoch ? _resumedSpeechEndSample : 0;
        _taken = null;
        Volatile.Write(ref _hasQueued, _pending.HasValue ? 1 : 0);
        ClearTransactionMetadata();
        return true;
    }

    /// <summary>Aborts exactly the current lease. Stale or repeated aborts are ignored.</summary>
    public bool TryAbort(in NearEndConfirmationLease lease)
    {
        if (_taken is not { } taken || taken.OperationId != lease.OperationId || taken.CandidateId != lease.CandidateId)
        {
            return false;
        }

        _taken = null;
        Volatile.Write(ref _hasQueued, _pending.HasValue ? 1 : 0);
        ClearTransactionMetadata();
        return true;
    }

    public void Clear()
    {
        _pending = null;
        _taken = null;
        Volatile.Write(ref _hasQueued, 0);
        ClearTransactionMetadata();
    }

    private void ClearTransactionMetadata()
    {
        LocatedVadStart = null;
        ClearResumedSpeech();
    }

    private static NearEndConfirmationLease ClearEndpointVad(in NearEndConfirmationLease lease)
        => lease with
        {
            EndpointVadCandidate = false,
            CapturePlan = lease.CapturePlan with
            {
                EndpointVadCandidate = false,
                PreferEndpointVadStart = false,
            },
        };
}
