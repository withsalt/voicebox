using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Controllers;

/// <summary>
/// Unified versioned owner-speaker candidate gate shared by wakeup, playback barge-in, and VAD
/// (Thinking barge-in / SingleTalk) paths. Owns candidate ID lifecycle, monotonic interval growth,
/// irreversible <c>InputComplete</c> sealing, serialized evaluation with bounded inference deadline
/// tracking, and single-flight cancellable async waiting.
/// </summary>
internal sealed class SpeakerCandidateSession
{
    private readonly ISpeakerVerifier _verifier;
    private readonly TimeProvider _timeProvider;
    private readonly object _lock = new();
    private readonly object _evaluationGate = new();

    private long _generation;
    private int _activePurpose = -1;
    private CandidateState _state;
    private CancellationTokenSource? _waitCts;
    private long _waitGeneration;
    private bool _waitHasFiniteTimeout;

    public SpeakerCandidateSession(ISpeakerVerifier verifier, TimeProvider? timeProvider = null)
    {
        _verifier = verifier ?? throw new ArgumentNullException(nameof(verifier));
        _timeProvider = timeProvider ?? TimeProvider.System;
    }

    public ISpeakerVerifier Verifier => _verifier;
    public bool IsActive => Volatile.Read(ref _activePurpose) >= 0;

    public SpeakerVerificationPurpose? ActivePurpose
    {
        get
        {
            int purpose = Volatile.Read(ref _activePurpose);
            return purpose < 0 ? null : (SpeakerVerificationPurpose)purpose;
        }
    }

    public SpeakerCandidateId CandidateId { get { lock (_lock) return _state.CandidateId; } }
    public long OwnerTurnId { get { lock (_lock) return _state.OwnerTurnId; } }

    public long Begin(SpeakerVerificationPurpose purpose, long ownerTurnId = 0)
    {
        SpeakerCandidateId candidateId = _verifier.NewCandidateId();
        Retirement retirement;
        long generation;
        lock (_lock)
        {
            retirement = CaptureRetirementLocked(cancelCandidate: true);
            generation = _generation = checked(_generation + 1);
            _state = new CandidateState { Active = true, Purpose = purpose, CandidateId = candidateId, OwnerTurnId = ownerTurnId };
            Volatile.Write(ref _activePurpose, (int)purpose);
        }

        retirement.Execute(_verifier);
        return generation;
    }

    public long BeginDeferred(SpeakerCandidateId candidateId, in Anchor anchor, out Retirement retirement)
    {
        lock (_lock)
        {
            retirement = CaptureRetirementLocked(cancelCandidate: true);
            _generation = checked(_generation + 1);
            ActivateAnchoredLocked(candidateId, in anchor);
            return _generation;
        }
    }

    public long UpsertAnchored(in Anchor anchor)
    {
        lock (_lock)
        {
            if (TryUpdateMatchingAnchorLocked(in anchor))
                return _generation;
        }

        SpeakerCandidateId candidateId = _verifier.NewCandidateId();
        Retirement retirement;
        long generation;
        lock (_lock)
        {
            if (TryUpdateMatchingAnchorLocked(in anchor))
                return _generation;

            retirement = CaptureRetirementLocked(cancelCandidate: true);
            generation = _generation = checked(_generation + 1);
            ActivateAnchoredLocked(candidateId, in anchor);
        }

        retirement.Execute(_verifier);
        return generation;
    }

    public void Reset() => ResetDeferred(cancelCandidate: true).Execute(_verifier);

    public Retirement ResetDeferred(bool cancelCandidate = true)
    {
        lock (_lock)
            return ClearStateLocked(cancelCandidate);
    }

    public bool TryCloseIfCurrent(long generation)
    {
        Retirement retirement;
        lock (_lock)
        {
            if (!_state.Active || _generation != generation)
                return false;
            retirement = ClearStateLocked(cancelCandidate: true);
        }

        retirement.Execute(_verifier);
        return true;
    }

    public bool IsCurrent(long generation)
    {
        lock (_lock)
            return _state.Active && _generation == generation;
    }

    public bool TryGetCurrentGeneration(out long generation)
    {
        lock (_lock)
        {
            if (!_state.Active)
            {
                generation = 0;
                return false;
            }
            generation = _generation;
            return true;
        }
    }

    public bool TryGetSnapshot(long generation, out Snapshot snapshot)
    {
        lock (_lock)
        {
            if (!_state.Active || _generation != generation)
            {
                snapshot = default;
                return false;
            }

            snapshot = new Snapshot(
                generation,
                _state.CandidateId,
                _state.OwnerTurnId,
                _state.StreamEpoch,
                _state.HasRange ? _state.StartSample : -1,
                _state.EndSampleExclusive,
                _state.LastResult);
            return true;
        }
    }

    public bool TryExtendRange(long generation, long streamEpoch, long endSampleExclusive, bool hasDiscontinuity, out bool invalidFrame)
    {
        lock (_lock)
        {
            if (!_state.Active || !_state.HasRange || _generation != generation)
            {
                invalidFrame = false;
                return false;
            }

            invalidFrame = hasDiscontinuity || _state.StreamEpoch != streamEpoch;
            if (!invalidFrame && !_state.InputComplete && !_state.LastResult.IsFinal)
                _state.EndSampleExclusive = Math.Max(_state.EndSampleExclusive, endSampleExclusive);
            return true;
        }
    }

    public bool TryExtendContiguousRange(long generation, long streamEpoch, long startSample, long endSampleExclusive, out bool rangeInvalid)
    {
        lock (_lock)
        {
            rangeInvalid = false;
            if (!_state.Active || _generation != generation)
                return false;

            if (_state.HasRange)
            {
                if (_state.InputComplete)
                    return true;
                if (_state.StreamEpoch != streamEpoch || startSample > _state.EndSampleExclusive)
                {
                    rangeInvalid = true;
                    return true;
                }

                _state.EndSampleExclusive = Math.Max(endSampleExclusive, _state.EndSampleExclusive);
                return true;
            }

            if (endSampleExclusive <= startSample)
            {
                rangeInvalid = true;
                return true;
            }

            _state.HasRange = true;
            _state.StreamEpoch = streamEpoch;
            _state.StartSample = startSample;
            _state.EndSampleExclusive = endSampleExclusive;
            return true;
        }
    }

    public void MarkStrongUpstreamEvidence(long generation)
    {
        lock (_lock)
        {
            if (_state.Active && _generation == generation)
                _state.StrongUpstreamEvidence = true;
        }
    }

    public void TryMarkInputComplete(long streamEpoch, long endSampleExclusive)
    {
        lock (_lock)
        {
            if (!_state.Active || !_state.HasRange || _state.StreamEpoch != streamEpoch || endSampleExclusive <= _state.StartSample)
                return;

            _state.InputComplete = true;
            long extended = Math.Max(_state.EndSampleExclusive, endSampleExclusive);
            _state.EndSampleExclusive = _state.MaxEndSampleExclusive > 0 ? Math.Min(extended, _state.MaxEndSampleExclusive) : extended;
        }
    }

    public bool TryCompleteInput(out long generation, out SpeakerVerificationPurpose purpose, out bool hasRange, out SpeakerEvidenceQuery query)
    {
        lock (_lock)
        {
            if (!_state.Active)
            {
                generation = 0;
                purpose = default;
                hasRange = false;
                query = default;
                return false;
            }

            generation = _generation;
            purpose = _state.Purpose;
            _state.InputComplete = true;
            hasRange = TryBuildQueryLocked(out query);
            return true;
        }
    }

    public bool TryEvaluate(long generation, out Evaluation evaluation, bool enforceCompleteBudget = false)
    {
        evaluation = default;
        lock (_evaluationGate)
        {
            SpeakerEvidenceQuery query;
            long ownerTurnId;
            lock (_lock)
            {
                if (!_state.Active || _generation != generation || !TryBuildQueryLocked(out query))
                    return false;

                ownerTurnId = _state.OwnerTurnId;
                if (_state.LastResult.IsFinal)
                {
                    evaluation = new Evaluation(generation, ownerTurnId, query, _state.LastResult, Timeout.InfiniteTimeSpan);
                    return true;
                }
            }

            SpeakerVerificationResult result = _verifier.Evaluate(in query);
            TimeSpan budget = _verifier.GetInferenceTimeout(query.Purpose);
            long now = _timeProvider.GetTimestamp();

            lock (_lock)
            {
                if (!_state.Active || _generation != generation)
                    return false;

                if (_state.LastResult.IsFinal)
                {
                    evaluation = new Evaluation(generation, ownerTurnId, query, _state.LastResult, Timeout.InfiniteTimeSpan);
                    return true;
                }

                result = ApplyPendingPolicyLocked(in query, result, now, budget, enforceCompleteBudget, out TimeSpan remaining);
                _state.LastResult = result;
                evaluation = new Evaluation(generation, ownerTurnId, query, result, remaining);
                return true;
            }
        }
    }

    public bool TryStartStreamingWait(
        long generation,
        Task updateSignal,
        TimeSpan initialRemaining,
        CancellationToken linkedToken,
        out Task<Evaluation?> waitTask)
    {
        ArgumentNullException.ThrowIfNull(updateSignal);
        bool hasFiniteTimeout = initialRemaining != Timeout.InfiniteTimeSpan;
        CancellationTokenSource created;
        CancellationTokenSource? staleToCancel;
        lock (_lock)
        {
            if (!_state.Active || _generation != generation || _state.LastResult.IsFinal)
            {
                waitTask = null!;
                return false;
            }

            if (_waitCts is not null && _waitGeneration == generation && (_waitHasFiniteTimeout || !hasFiniteTimeout))
            {
                waitTask = null!;
                return false;
            }

            staleToCancel = TakeWaitForCancelLocked();
            created = linkedToken.CanBeCanceled ? CancellationTokenSource.CreateLinkedTokenSource(linkedToken) : new CancellationTokenSource();
            _waitCts = created;
            _waitGeneration = generation;
            _waitHasFiniteTimeout = hasFiniteTimeout;
        }

        Retirement.CancelWait(staleToCancel);
        // Dispatch off the caller thread so a synchronously completed updateSignal or zero remaining
        // timeout never executes ONNX pooling/verdict callbacks inline on the real-time duplex thread.
        waitTask = Task.Run(() => RunStreamingWaitAsync(generation, updateSignal, initialRemaining, created));
        return true;
    }

    public bool TryStartCompletionWait(long generation, CancellationToken linkedToken, out Task<Evaluation?> waitTask)
    {
        SpeakerEvidenceQuery query;
        long ownerTurnId;
        TimeSpan waitTimeout;
        CancellationTokenSource waitCts;
        lock (_lock)
        {
            if (!_state.Active || _generation != generation || _waitCts is not null || !TryBuildQueryLocked(out query))
            {
                waitTask = null!;
                return false;
            }

            ownerTurnId = _state.OwnerTurnId;
            TimeSpan budget = _verifier.GetInferenceTimeout(query.Purpose);
            waitTimeout = _state.Deadline.GetRemaining(_timeProvider, budget);
            waitCts = linkedToken.CanBeCanceled ? CancellationTokenSource.CreateLinkedTokenSource(linkedToken) : new CancellationTokenSource();
            _waitCts = waitCts;
            _waitGeneration = generation;
            _waitHasFiniteTimeout = true;
        }

        waitTask = Task.Run(() => RunCompletionWaitAsync(generation, ownerTurnId, query, waitTimeout, waitCts, linkedToken));
        return true;
    }

    private async Task<Evaluation?> RunStreamingWaitAsync(long generation, Task updateSignal, TimeSpan remaining, CancellationTokenSource waitCts)
    {
        try
        {
            Task update = updateSignal;
            while (!waitCts.IsCancellationRequested)
            {
                try { await update.WaitAsync(remaining, _timeProvider, waitCts.Token).ConfigureAwait(false); }
                catch (TimeoutException) { }

                Task? nextUpdate = _verifier.EvidenceChanged;
                if (!TryEvaluate(generation, out Evaluation evaluation))
                    return null;
                if (evaluation.Result.IsFinal)
                    return evaluation;
                if (nextUpdate is null)
                    return null;

                update = nextUpdate;
                remaining = evaluation.RemainingInferenceBudget;
                lock (_lock)
                {
                    if (ReferenceEquals(_waitCts, waitCts))
                        _waitHasFiniteTimeout = remaining != Timeout.InfiniteTimeSpan;
                }
            }

            return null;
        }
        catch (OperationCanceledException) when (waitCts.IsCancellationRequested)
        {
            return null;
        }
        finally
        {
            ReleaseWaitCts(waitCts);
        }
    }

    private async Task<Evaluation?> RunCompletionWaitAsync(
        long generation,
        long ownerTurnId,
        SpeakerEvidenceQuery query,
        TimeSpan waitTimeout,
        CancellationTokenSource waitCts,
        CancellationToken linkedToken)
    {
        try
        {
            if (linkedToken.IsCancellationRequested || waitCts.IsCancellationRequested)
                return null;

            SpeakerVerificationResult result = waitTimeout > TimeSpan.Zero
                ? await _verifier.WaitForDecisionAsync(query, waitTimeout, waitCts.Token).ConfigureAwait(false)
                : SpeakerVerificationResult.Unavailable(0, in query, SpeakerVerificationReason.InferenceTimeout);
            if (result.Status == SpeakerVerificationStatus.Pending)
                result = result.WithInferenceTimeout();

            lock (_lock)
            {
                if (!_state.Active || _generation != generation)
                    return null;
                if (_state.LastResult.IsFinal)
                    result = _state.LastResult;
                else
                    _state.LastResult = result;
            }

            return new Evaluation(generation, ownerTurnId, query, result, Timeout.InfiniteTimeSpan);
        }
        catch (OperationCanceledException) when (linkedToken.IsCancellationRequested || waitCts.IsCancellationRequested)
        {
            return null;
        }
        finally
        {
            ReleaseWaitCts(waitCts);
        }
    }

    private bool TryUpdateMatchingAnchorLocked(in Anchor anchor)
    {
        if (!_state.Active || !_state.HasRange || _state.Purpose != anchor.Purpose || _state.StreamEpoch != anchor.StreamEpoch || _state.LastResult.IsFinal)
            return false;

        _state.StartSample = anchor.StartSample;
        _state.EndSampleExclusive = anchor.EndSampleExclusive;
        _state.MaxEndSampleExclusive = anchor.MaxEndSampleExclusive;
        _state.FocusStartSample = anchor.FocusStartSample;
        _state.FocusEndSampleExclusive = anchor.FocusEndSampleExclusive;
        _state.StrongUpstreamEvidence = anchor.StrongUpstreamEvidence;
        _state.InputComplete |= anchor.InputComplete;
        _state.OwnerTurnId = anchor.OwnerTurnId;
        return true;
    }

    private void ActivateAnchoredLocked(SpeakerCandidateId candidateId, in Anchor anchor)
    {
        _state = new CandidateState
        {
            Active = true,
            Purpose = anchor.Purpose,
            CandidateId = candidateId,
            OwnerTurnId = anchor.OwnerTurnId,
            HasRange = true,
            StreamEpoch = anchor.StreamEpoch,
            StartSample = anchor.StartSample,
            EndSampleExclusive = anchor.EndSampleExclusive,
            MaxEndSampleExclusive = anchor.MaxEndSampleExclusive,
            FocusStartSample = anchor.FocusStartSample,
            FocusEndSampleExclusive = anchor.FocusEndSampleExclusive,
            StrongUpstreamEvidence = anchor.StrongUpstreamEvidence,
            InputComplete = anchor.InputComplete,
        };
        Volatile.Write(ref _activePurpose, (int)anchor.Purpose);
    }

    private Retirement ClearStateLocked(bool cancelCandidate)
    {
        Retirement retirement = CaptureRetirementLocked(cancelCandidate);
        _generation = checked(_generation + 1);
        _state = default;
        Volatile.Write(ref _activePurpose, -1);
        return retirement;
    }

    private Retirement CaptureRetirementLocked(bool cancelCandidate) => new(cancelCandidate ? _state.CandidateId : default, TakeWaitForCancelLocked());

    private CancellationTokenSource? TakeWaitForCancelLocked()
    {
        CancellationTokenSource? cts = _waitCts;
        _waitCts = null;
        _waitGeneration = 0;
        _waitHasFiniteTimeout = false;
        return cts;
    }

    private void ReleaseWaitCts(CancellationTokenSource waitCts)
    {
        lock (_lock)
        {
            if (ReferenceEquals(_waitCts, waitCts))
            {
                _waitCts = null;
                _waitGeneration = 0;
                _waitHasFiniteTimeout = false;
            }
        }
        waitCts.Dispose();
    }

    private bool TryBuildQueryLocked(out SpeakerEvidenceQuery query)
    {
        query = default;
        if (!_state.Active || !_state.HasRange || _state.StartSample < 0)
            return false;

        long candidateEnd = _state.MaxEndSampleExclusive > 0 ? Math.Min(_state.EndSampleExclusive, _state.MaxEndSampleExclusive) : _state.EndSampleExclusive;
        if (candidateEnd <= _state.StartSample)
            return false;

        bool inputComplete = _state.InputComplete || (_state.MaxEndSampleExclusive > 0 && _state.EndSampleExclusive >= _state.MaxEndSampleExclusive);
        bool hasFocus = _state.FocusEndSampleExclusive > _state.FocusStartSample;
        query = new SpeakerEvidenceQuery(
            _state.Purpose,
            _state.StreamEpoch,
            _state.StartSample,
            candidateEnd,
            InputComplete: inputComplete,
            FocusStartSample: hasFocus ? _state.FocusStartSample : 0,
            FocusEndSampleExclusive: hasFocus ? _state.FocusEndSampleExclusive : 0,
            StrongUpstreamEvidence: _state.StrongUpstreamEvidence,
            CandidateId: _state.CandidateId,
            OwnerTurnId: _state.OwnerTurnId);
        return true;
    }

    private SpeakerVerificationResult ApplyPendingPolicyLocked(
        in SpeakerEvidenceQuery query,
        SpeakerVerificationResult result,
        long nowTimestamp,
        TimeSpan budget,
        bool enforceCompleteBudget,
        out TimeSpan remaining)
    {
        remaining = Timeout.InfiniteTimeSpan;

        if (query.Purpose == SpeakerVerificationPurpose.SingleTalk && !query.InputComplete)
        {
            _state.Deadline.Reset();
            return result.Status == SpeakerVerificationStatus.Unavailable
                ? SpeakerVerificationResult.Pending(result.Threshold, in query, result.Reason)
                : result;
        }

        if (result.IsFinal)
        {
            _state.Deadline.Reset();
            return result;
        }

        if (result.Reason == SpeakerVerificationReason.WaitingForInference)
        {
            return _state.Deadline.ObservePendingWindow(in result, nowTimestamp, _timeProvider, budget, out remaining)
                ? result.WithInferenceTimeout()
                : result;
        }

        if (enforceCompleteBudget && query.InputComplete)
        {
            if (!_state.Deadline.IsWithinBudget(_timeProvider, budget))
                return result.WithInferenceTimeout();

            remaining = _state.Deadline.GetRemaining(_timeProvider, budget);
            return result;
        }

        _state.Deadline.Reset();
        return result;
    }

    internal readonly record struct Anchor(
        SpeakerVerificationPurpose Purpose,
        long StreamEpoch,
        long StartSample,
        long EndSampleExclusive,
        long MaxEndSampleExclusive = 0,
        long FocusStartSample = 0,
        long FocusEndSampleExclusive = 0,
        bool StrongUpstreamEvidence = false,
        bool InputComplete = false,
        long OwnerTurnId = 0);

    internal readonly record struct Snapshot(
        long Generation,
        SpeakerCandidateId CandidateId,
        long OwnerTurnId,
        long StreamEpoch,
        long StartSample,
        long EndSampleExclusive,
        SpeakerVerificationResult LastResult)
    {
        public bool HasRange => StreamEpoch > 0 && EndSampleExclusive > StartSample;
    }

    internal readonly record struct Evaluation(
        long Generation,
        long OwnerTurnId,
        SpeakerEvidenceQuery Query,
        SpeakerVerificationResult Result,
        TimeSpan RemainingInferenceBudget);

    internal readonly struct Retirement(SpeakerCandidateId candidateId, CancellationTokenSource? waitCts)
    {
        public static Retirement None => default;

        public SpeakerCandidateId CancelledCandidate => candidateId;

        public CancellationTokenSource? WaitToCancel => waitCts;

        public bool IsEmpty => candidateId.IsNone && waitCts is null;

        public void Execute(ISpeakerVerifier? verifier)
        {
            if (!candidateId.IsNone)
                verifier?.Cancel(candidateId);
            CancelWait(waitCts);
        }

        public static void CancelWait(CancellationTokenSource? cts)
        {
            if (cts is null)
                return;
            try { cts.Cancel(); }
            catch (ObjectDisposedException) { }
        }
    }

    private struct CandidateState
    {
        public bool Active;
        public SpeakerVerificationPurpose Purpose;
        public SpeakerCandidateId CandidateId;
        public long OwnerTurnId;
        public bool HasRange;
        public long StreamEpoch;
        public long StartSample;
        public long EndSampleExclusive;
        public long MaxEndSampleExclusive;
        public long FocusStartSample;
        public long FocusEndSampleExclusive;
        public bool StrongUpstreamEvidence;
        public bool InputComplete;
        public SpeakerVerificationResult LastResult;
        public InferenceDeadline Deadline;
    }

    private struct InferenceDeadline
    {
        private bool _armed;
        private long _startedAt;
        private long _windowStart;
        private long _windowEnd;

        public void Reset()
        {
            _armed = false;
            _startedAt = 0;
            _windowStart = -1;
            _windowEnd = -1;
        }

        public bool ObservePendingWindow(in SpeakerVerificationResult result, long now, TimeProvider clock, TimeSpan budget, out TimeSpan remaining)
        {
            bool hasWindow = result.PendingWindowStartSample >= 0 && result.PendingWindowEndSampleExclusive > result.PendingWindowStartSample;
            if (!_armed || (hasWindow && (_windowStart != result.PendingWindowStartSample || _windowEnd != result.PendingWindowEndSampleExclusive)))
            {
                _armed = true;
                _startedAt = now;
                _windowStart = hasWindow ? result.PendingWindowStartSample : -1;
                _windowEnd = hasWindow ? result.PendingWindowEndSampleExclusive : -1;
            }

            remaining = budget - clock.GetElapsedTime(_startedAt, now);
            if (remaining <= TimeSpan.Zero)
            {
                remaining = TimeSpan.Zero;
                return true;
            }
            return false;
        }

        public bool IsWithinBudget(TimeProvider clock, TimeSpan budget)
        {
            if (!_armed)
            {
                _armed = true;
                _startedAt = clock.GetTimestamp();
                _windowStart = -1;
                _windowEnd = -1;
                return budget > TimeSpan.Zero;
            }
            return clock.GetElapsedTime(_startedAt) < budget;
        }

        public TimeSpan GetRemaining(TimeProvider clock, TimeSpan budget)
        {
            if (!_armed)
                return budget;
            TimeSpan remaining = budget - clock.GetElapsedTime(_startedAt);
            return remaining > TimeSpan.Zero ? remaining : TimeSpan.Zero;
        }
    }
}
