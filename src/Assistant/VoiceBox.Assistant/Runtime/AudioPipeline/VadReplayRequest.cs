using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>唤醒后重放请求描述符，定义严格重放区间与关联的随访上下文。</summary>
internal readonly record struct VadReplayRequest(
    AudioSegment ReplaySegment,
    AudioSegment WakeAnchor,
    long ReplayToken = 0,
    string? WakeupUserId = null,
    WakeupFollowUp FollowUp = default,
    long PostWakeGuardEndSample = 0);
