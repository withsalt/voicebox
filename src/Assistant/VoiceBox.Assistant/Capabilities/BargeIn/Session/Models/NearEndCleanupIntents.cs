using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;

/// <summary>在近端状态锁内原子收集、严格在锁外执行的栈分配外部清理意图集合。</summary>
internal readonly record struct NearEndCleanupIntents(
    SpeakerCandidateRetirement SpeakerRetirement,
    ITimer? PendingTimerToDispose,
    PlaybackDuckingPolicy.Command PlaybackRestore)
{
    public static NearEndCleanupIntents None => default;

    public bool IsEmpty => SpeakerRetirement.IsEmpty && PendingTimerToDispose is null && PlaybackRestore.Kind == PlaybackDuckingPolicy.Kind.None;
}