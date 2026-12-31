using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.State;

/// <summary>
/// 显式两阶段确认事务日志（Pending -> Taken -> Commit / Abort），由近端状态锁保护。
/// 支持 <see cref="TryPeekLeased"/> + <see cref="CompleteCommit"/> 两步事务提交（BUG-15），
/// 确保状态提交失败或中断前绝不破坏 <c>_taken</c> 槽位，调用方总能安全回滚或重试。
/// </summary>
internal sealed class NearEndConfirmationJournal
{
    private NearEndConfirmationLease? _pending;
    private NearEndConfirmationLease? _taken;
    private int _hasQueued;
    private long _resumedSpeechEpoch;
    private long _resumedSpeechEndSample;

    public string LastCandidateOutcome { get; set; } = "none";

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

    public bool TryQueue(in NearEndConfirmationLease lease)
    {
        if (_pending.HasValue || _taken.HasValue)
            return false;

        ClearTransactionMetadata();
        _pending = lease;
        Volatile.Write(ref _hasQueued, 1);
        return true;
    }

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

    /// <summary>只读校验并读取当前持有的租约及事务元数据，不清空 <c>_taken</c>（供原子提交先完成状态迁移后调用 <see cref="CompleteCommit"/>）。</summary>
    public bool TryPeekLeased(
        in NearEndConfirmationLease lease,
        out NearEndConfirmationLease authoritativeLease,
        out (long Generation, long StartSample)? locatedVadStart,
        out long resumedSpeechEndSample)
    {
        if (_taken is not { } taken || taken.OperationId != lease.OperationId || taken.CandidateId != lease.CandidateId)
        {
            authoritativeLease = default;
            locatedVadStart = null;
            resumedSpeechEndSample = 0;
            return false;
        }

        authoritativeLease = taken;
        locatedVadStart = LocatedVadStart;
        resumedSpeechEndSample = _resumedSpeechEpoch == taken.Selection.StreamEpoch ? _resumedSpeechEndSample : 0;
        return true;
    }

    /// <summary>在捕获状态成功切换后完成当前租约的终态提交并清空事务元数据。</summary>
    public void CompleteCommit(in NearEndConfirmationLease lease)
    {
        if (_taken is not { } taken || taken.OperationId != lease.OperationId || taken.CandidateId != lease.CandidateId)
            return;

        _taken = null;
        Volatile.Write(ref _hasQueued, _pending.HasValue ? 1 : 0);
        ClearTransactionMetadata();
    }

    public bool TryAbort(in NearEndConfirmationLease lease)
    {
        if (_taken is not { } taken || taken.OperationId != lease.OperationId || taken.CandidateId != lease.CandidateId)
            return false;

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