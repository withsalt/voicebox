using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 监听回合流集中式可变状态容器：聚合全部 14 项会话/候选/随访/暂存识别字段，提供单一权威
/// <see cref="ResetSessionTracking"/> 与 <see cref="ClearCandidateAuthorization"/>，杜绝漏清残留。
/// </summary>
internal sealed class ListeningTurnState
{
    public bool SkipSingleTalkForWakeupReplay { get; set; }

    public string? WakeupReplayUserId { get; set; }

    public WakeupFollowUp CandidateWakeupFollowUp { get; set; }

    public long ActiveTurnWakeupTurnId { get; set; }

    public WakeupFollowUp ActiveTurnWakeupFollowUp { get; set; }

    public long LastHandledWakeupFollowUpId { get; private set; }

    public long LatestWakeupGeneration { get; private set; }

    public TurnAuthorizationStatus? CandidateSingleTalkAuthorization { get; set; }

    public string? CandidateSingleTalkUserId { get; set; }

    public SpeakerVerificationStatus CandidateDeniedStatus { get; set; } = SpeakerVerificationStatus.Unavailable;

    public SpeakerVerificationReason CandidateDeniedReason { get; set; } = SpeakerVerificationReason.None;

    public ParkedRecognition? ParkedSingleTalk { get; set; }

    public long CurrentAdmissionEpoch { get; set; }

    public long CurrentUtteranceId { get; set; }

    public void ResetSessionTracking()
    {
        ParkedSingleTalk = null;
        ActiveTurnWakeupTurnId = 0;
        ActiveTurnWakeupFollowUp = default;
        LastHandledWakeupFollowUpId = 0;
        LatestWakeupGeneration = 0;
        CurrentAdmissionEpoch = 0;
        CurrentUtteranceId = 0;
        ClearCandidateAuthorization();
    }

    public void ClearTurnState(long turnId)
    {
        ClearActiveTurnWakeup(turnId);
        ClearParkedForTurn(turnId);
        ClearCandidateAuthorization();
    }

    public void ClearCandidateAuthorization()
    {
        CandidateSingleTalkAuthorization = null;
        CandidateSingleTalkUserId = null;
        CandidateDeniedStatus = SpeakerVerificationStatus.Unavailable;
        CandidateDeniedReason = SpeakerVerificationReason.None;
        SkipSingleTalkForWakeupReplay = false;
        WakeupReplayUserId = null;
        CandidateWakeupFollowUp = default;
    }

    public void ObserveWakeupGeneration(long wakeupGeneration)
    {
        if (wakeupGeneration > LatestWakeupGeneration)
            LatestWakeupGeneration = wakeupGeneration;
    }

    public void MarkWakeupFollowUpHandled(long followUpId)
    {
        if (followUpId > LastHandledWakeupFollowUpId)
            LastHandledWakeupFollowUpId = followUpId;
    }

    public void SetActiveTurnWakeup(long turnId, in WakeupFollowUp followUp)
    {
        if (followUp.IsValid)
        {
            ActiveTurnWakeupTurnId = turnId;
            ActiveTurnWakeupFollowUp = followUp;
        }
        else
        {
            ActiveTurnWakeupTurnId = 0;
            ActiveTurnWakeupFollowUp = default;
        }
    }

    public WakeupFollowUp TakeActiveTurnWakeup(long turnId)
    {
        WakeupFollowUp active = ActiveTurnWakeupTurnId == turnId ? ActiveTurnWakeupFollowUp : default;
        ClearActiveTurnWakeup(turnId);
        return active;
    }

    public void ClearActiveTurnWakeup(long turnId)
    {
        if (turnId == 0 || ActiveTurnWakeupTurnId == turnId)
        {
            ActiveTurnWakeupTurnId = 0;
            ActiveTurnWakeupFollowUp = default;
        }
    }

    public void ClearParkedForTurn(long turnId)
    {
        if (ParkedSingleTalk is { } parked && parked.TurnId == turnId)
            ParkedSingleTalk = null;
    }

    internal readonly record struct ParkedRecognition(long TurnId, string Text, TimeSpan SpeechDuration);
}
