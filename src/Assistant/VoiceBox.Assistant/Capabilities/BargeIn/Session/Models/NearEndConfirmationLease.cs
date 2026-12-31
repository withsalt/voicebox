using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;

/// <summary>单次近端打断确认事务租约，携带操作号、候选身份、采集计划、预卷快照与声纹裁决结果。</summary>
internal readonly record struct NearEndConfirmationLease(
    long OperationId,
    SpeakerCandidateId CandidateId,
    long OwnerTurnId,
    NearEndCapturePlan CapturePlan,
    ActiveNearEndPreRollSelection Selection,
    AudioSegment InitialSegment,
    long InitialTrackGeneration,
    BargeInDecision Decision,
    bool EndpointVadCandidate,
    bool IdentityRequired,
    bool IdentityAuthorized,
    SpeakerVerificationResult SpeakerResult)
{
    public bool IsReady => CapturePlan.Ready;
}