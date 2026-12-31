using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.Speaker.Controllers;

/// <summary>
/// 统一版本化声纹候选门实现：管理候选 ID 生命周期、单调区间增长、不可逆 <c>InputComplete</c> 封口、
/// 串行化评估与有界推理预算追踪、单飞可取消异步等待。
/// 严守锁序：<c>_evaluationGate</c> -&gt; <c>_lock</c>。
/// </summary>
internal sealed class SpeakerCandidateSession : ISpeakerCandidateSession
{
    private readonly ISpeakerVerifier _verifier;
    private readonly TimeProvider _timeProvider;
    private readonly Lock _lock = new();
    private readonly Lock _evaluationGate = new();

    private long _generation;
    private int _activePurpose = -1;
    private CandidateState _state;
    private CancellationTokenSource? _waitCts;
    private long _waitGeneration;
    private bool _waitHasFiniteTimeout;

    public SpeakerCandidateSession(ISpeakerVerifier verifier, TimeProvider timeProvider)
    {
        _verifier = verifier ?? throw new ArgumentNullException(nameof(verifier));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
    }

    public bool IsActive => Volatile.Read(ref _activePurpose) >= 0;

    public SpeakerVerificationPurpose? ActivePurpose
    {
        get
        {
            int purpose = Volatile.Read(ref _activePurpose);
            return purpose < 0 ? null : (SpeakerVerificationPurpose)purpose;
        }
    }

    public SpeakerCandidateId CandidateId
    {
        get { lock (_lock) return _state.CandidateId; }
    }

    public long OwnerTurnId
    {
        get { lock (_lock) return _state.OwnerTurnId; }
    }

    public int EnrolledUserCount => _verifier.EnrolledUsers.Count;

    public string? SingleEnrolledUserId
    {
        get
        {
            IReadOnlyList<Api.Users.AssistantUserProfile> users = _verifier.EnrolledUsers;
            return users.Count == 1 ? users[0].UserId : null;
        }
    }

    public Task? EvidenceChanged => _verifier.EvidenceChanged;

    public bool IsEnrolledUser(string userId)
    {
        if (string.IsNullOrWhiteSpace(userId))
            return false;

        IReadOnlyList<Api.Users.AssistantUserProfile> users = _verifier.EnrolledUsers;
        for (int i = 0; i < users.Count; i++)
        {
            if (StringComparer.Ordinal.Equals(users[i].UserId, userId))
                return true;
        }

        return false;
    }

    public SpeakerCandidateId NewCandidateId() => _verifier.NewCandidateId();

    public long Begin(SpeakerVerificationPurpose purpose, long ownerTurnId = 0)
    {
        SpeakerCandidateId candidateId = _verifier.NewCandidateId();
        SpeakerCandidateRetirement retirement;
        long generation;
        lock (_lock)
        {
            retirement = CaptureRetirementLocked(cancelCandidate: true);
            generation = _generation = checked(_generation + 1);
            _state = new CandidateState { Active = true, Purpose = purpose, CandidateId = candidateId, OwnerTurnId = ownerTurnId };
            Volatile.Write(ref _activePurpose, (int)purpose);
        }

        ExecuteRetirement(in retirement);
        return generation;
    }

    public long BeginDeferred(SpeakerCandidateId candidateId, in SpeakerCandidateAnchor anchor, out SpeakerCandidateRetirement retirement)
    {
        lock (_lock)
        {
            retirement = CaptureRetirementLocked(cancelCandidate: true);
            _generation = checked(_generation + 1);
            ActivateAnchoredLocked(candidateId, in anchor);
            return _generation;
        }
    }

    public long UpsertAnchored(in SpeakerCandidateAnchor anchor)
    {
        lock (_lock)
        {
            if (TryUpdateMatchingAnchorLocked(in anchor))
                return _generation;
        }

        SpeakerCandidateId candidateId = _verifier.NewCandidateId();
        SpeakerCandidateRetirement retirement;
        long generation;
        lock (_lock)
        {
            if (TryUpdateMatchingAnchorLocked(in anchor))
                return _generation;

            retirement = CaptureRetirementLocked(cancelCandidate: true);
            generation = _generation = checked(_generation + 1);
            ActivateAnchoredLocked(candidateId, in anchor);
        }

        ExecuteRetirement(in retirement);
        return generation;
    }

    public void Reset()
    {
        SpeakerCandidateRetirement retirement = ResetDeferred(cancelCandidate: true);
        ExecuteRetirement(in retirement);
    }

    public SpeakerCandidateRetirement ResetDeferred(bool cancelCandidate = true)
    {
        lock (_lock)
            return ClearStateLocked(cancelCandidate);
    }

    public void ExecuteRetirement(in SpeakerCandidateRetirement retirement)
    {
        if (!retirement.CancelledCandidate.IsNone)
            _verifier.Cancel(retirement.CancelledCandidate);
        SpeakerCandidateRetirement.CancelWait(retirement.WaitToCancel);
    }

    public bool TryCloseIfCurrent(long generation)
    {
        SpeakerCandidateRetirement retirement;
        lock (_lock)
        {
            if (!_state.Active || _generation != generation)
                return false;
            retirement = ClearStateLocked(cancelCandidate: true);
        }

        ExecuteRetirement(in retirement);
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

    public bool TryGetSnapshot(long generation, out SpeakerCandidateSnapshot snapshot)
    {
        lock (_lock)
        {
            if (!_state.Active || _generation != generation)
            {
                snapshot = default;
                return false;
            }

            snapshot = new SpeakerCandidateSnapshot(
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

    public bool TryEvaluate(long generation, out SpeakerCandidateEvaluation evaluation, bool enforceCompleteBudget = false)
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
                    evaluation = new SpeakerCandidateEvaluation(generation, ownerTurnId, query, _state.LastResult, Timeout.InfiniteTimeSpan);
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
                    evaluation = new SpeakerCandidateEvaluation(generation, ownerTurnId, query, _state.LastResult, Timeout.InfiniteTimeSpan);
                    return true;
                }

                result = ApplyPendingPolicyLocked(in query, result, now, budget, enforceCompleteBudget, out TimeSpan remaining);
                _state.LastResult = result;
                evaluation = new SpeakerCandidateEvaluation(generation, ownerTurnId, query, result, remaining);
                return true;
            }
        }
    }

    public bool TryStartStreamingWait(
        long generation,
        Task updateSignal,
        TimeSpan initialRemaining,
        CancellationToken linkedToken,
        out Task<SpeakerCandidateEvaluation?> waitTask)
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

        SpeakerCandidateRetirement.CancelWait(staleToCancel);
        // 切至线程池执行，避免已完成的 updateSignal 或零剩余预算在实时双工线程上内联触发池化/裁决。
        waitTask = Task.Run(() => RunStreamingWaitAsync(generation, updateSignal, initialRemaining, created));
        return true;
    }

    public bool TryStartCompletionWait(long generation, CancellationToken linkedToken, out Task<SpeakerCandidateEvaluation?> waitTask)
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

    private async Task<SpeakerCandidateEvaluation?> RunStreamingWaitAsync(
        long generation,
        Task updateSignal,
        TimeSpan remaining,
        CancellationTokenSource waitCts)
    {
        try
        {
            Task update = updateSignal;
            while (!waitCts.IsCancellationRequested)
            {
                try { await update.WaitAsync(remaining, _timeProvider, waitCts.Token).ConfigureAwait(false); }
                catch (TimeoutException) { }

                Task? nextUpdate = _verifier.EvidenceChanged;
                if (!TryEvaluate(generation, out SpeakerCandidateEvaluation evaluation))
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

    private async Task<SpeakerCandidateEvaluation?> RunCompletionWaitAsync(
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

            return new SpeakerCandidateEvaluation(generation, ownerTurnId, query, result, Timeout.InfiniteTimeSpan);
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

    private bool TryUpdateMatchingAnchorLocked(in SpeakerCandidateAnchor anchor)
    {
        if (!_state.Active
            || !_state.HasRange
            || _state.Purpose != anchor.Purpose
            || _state.StreamEpoch != anchor.StreamEpoch
            || _state.LastResult.IsFinal)
        {
            return false;
        }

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

    private void ActivateAnchoredLocked(SpeakerCandidateId candidateId, in SpeakerCandidateAnchor anchor)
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

    private SpeakerCandidateRetirement ClearStateLocked(bool cancelCandidate)
    {
        SpeakerCandidateRetirement retirement = CaptureRetirementLocked(cancelCandidate);
        _generation = checked(_generation + 1);
        _state = default;
        Volatile.Write(ref _activePurpose, -1);
        return retirement;
    }

    private SpeakerCandidateRetirement CaptureRetirementLocked(bool cancelCandidate)
        => new(cancelCandidate ? _state.CandidateId : default, TakeWaitForCancelLocked());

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