using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;

/// <summary>
/// 唤醒重放静音令牌、单次线程级重放授权与连说随访窗状态机。
/// 所有可变方法由调用方在同一边界锁下访问（<see cref="IsMuted"/> 支持无锁快检）。
/// </summary>
internal sealed class WakeupReplayGate
{
    private long _nextReplayToken;
    private long _mutedUntilReplayToken;
    private long _authorizedReplayEpoch = -1;
    private int _authorizedReplayThreadId;
    private string? _authorizedReplayUserId;
    private long _pendingFollowUpEpoch = -1;
    private WakeupFollowUp _pendingFollowUp;

    public bool IsMuted => Volatile.Read(ref _mutedUntilReplayToken) != 0;

    public bool IsTokenCurrent(long replayToken) => replayToken <= 0 || Volatile.Read(ref _mutedUntilReplayToken) == replayToken;

    public bool TryBeginReplay(
        long expectedReplayToken,
        long currentAdmissionEpoch,
        bool authorizeReplay,
        string? replayUserId,
        in WakeupFollowUp followUp,
        out WakeupFollowUp boundFollowUp)
    {
        if (expectedReplayToken != 0 && Volatile.Read(ref _mutedUntilReplayToken) != expectedReplayToken)
        {
            boundFollowUp = default;
            return false;
        }

        Volatile.Write(ref _mutedUntilReplayToken, 0);
        if (authorizeReplay)
        {
            _authorizedReplayEpoch = currentAdmissionEpoch;
            _authorizedReplayThreadId = Environment.CurrentManagedThreadId;
            _authorizedReplayUserId = replayUserId;
        }

        if (followUp.IsValid)
        {
            boundFollowUp = followUp with { AdmissionEpoch = currentAdmissionEpoch };
            _pendingFollowUpEpoch = currentAdmissionEpoch;
            _pendingFollowUp = boundFollowUp;
        }
        else
        {
            boundFollowUp = default;
            _pendingFollowUpEpoch = -1;
            _pendingFollowUp = default;
        }

        return true;
    }

    public void EndReplay()
    {
        _authorizedReplayEpoch = -1;
        _authorizedReplayThreadId = 0;
        _authorizedReplayUserId = null;
    }

    public void ReleaseMute(long expectedReplayToken = 0)
    {
        if (expectedReplayToken == 0 || Volatile.Read(ref _mutedUntilReplayToken) == expectedReplayToken)
            Volatile.Write(ref _mutedUntilReplayToken, 0);
    }

    public void ClearFollowUp(long followUpId = 0)
    {
        if (followUpId == 0 || _pendingFollowUp.Id == followUpId)
        {
            _pendingFollowUpEpoch = -1;
            _pendingFollowUp = default;
        }
    }

    /// <summary>在唤醒抢占时重置授权与随访状态并生成新的单调重放令牌（可选进入静音等待重放）。</summary>
    public long ResetForWakeupInterrupt(bool muteUntilReplay)
    {
        EndReplay();
        ClearFollowUp();
        long token = ++_nextReplayToken;
        Volatile.Write(ref _mutedUntilReplayToken, muteUntilReplay ? token : 0);
        return token;
    }

    /// <summary>采集不连续或通用复位时清除授权与随访（若正在等待新唤醒重放静音，则保留静音令牌）。</summary>
    public bool TryResetForDiscontinuity()
    {
        if (Volatile.Read(ref _mutedUntilReplayToken) != 0)
            return false;

        EndReplay();
        ClearFollowUp();
        return true;
    }

    public WakeupReplayAuthorization EvaluateOnSpeechStarted(long currentAdmissionEpoch, in AudioSegment speechSegment)
    {
        bool onReplayThread = _authorizedReplayEpoch == currentAdmissionEpoch && _authorizedReplayThreadId == Environment.CurrentManagedThreadId;
        bool wakeupReplayAuthorized = onReplayThread;
        string? authorizedUserId = null;
        if (onReplayThread)
        {
            authorizedUserId = _authorizedReplayUserId;
            EndReplay();
        }

        WakeupFollowUp? matchedFollowUp = null;
        bool seamlessAuthMatched = false;
        if (_pendingFollowUpEpoch == currentAdmissionEpoch && _pendingFollowUp.IsValid)
        {
            WakeupFollowUp pending = _pendingFollowUp;
            bool sameEpoch = speechSegment.StreamEpoch == pending.StreamEpoch;
            long detectionSample = speechSegment.EndSampleExclusive;
            bool withinFollowUpWindow = onReplayThread || (sameEpoch && detectionSample <= pending.DeadlineSample);
            if (withinFollowUpWindow)
            {
                // 保持 _pendingFollowUp 挂起直至控制面真正消费或过期，防止短暂气息被候选门槛丢弃后抹掉后续真正指令的随访授权。
                matchedFollowUp = pending;
                if (!wakeupReplayAuthorized && sameEpoch && detectionSample <= pending.SeamlessAuthEndSample)
                {
                    wakeupReplayAuthorized = true;
                    authorizedUserId = pending.UserId;
                    seamlessAuthMatched = true;
                }
            }
            else
            {
                ClearFollowUp();
            }
        }

        return new WakeupReplayAuthorization(onReplayThread, wakeupReplayAuthorized, authorizedUserId, matchedFollowUp, seamlessAuthMatched);
    }
}
