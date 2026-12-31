using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Models;

/// <summary>在 VAD 起音瞬间解析出的唤醒重放授权与连说随访判定结果。</summary>
internal readonly record struct WakeupReplayAuthorization(
    bool StartedOnReplay,
    bool WakeupReplayAuthorized,
    string? AuthorizedUserId,
    WakeupFollowUp? MatchedFollowUp,
    bool SeamlessAuthMatched);
