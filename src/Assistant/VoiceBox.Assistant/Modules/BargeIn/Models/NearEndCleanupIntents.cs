using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// Stack-allocated external cleanup intents collected atomically under the near-end state lock and
/// executed strictly after releasing it. Handle cancellations and timer disposals always run
/// lock-free so continuations or timer callbacks can never inline onto a lock-holding thread.
/// </summary>
internal readonly record struct NearEndCleanupIntents(
    SpeakerCandidateId CancelledCandidate,
    CancellationTokenSource? SpeakerWaitToCancel,
    ITimer? PendingTimerToDispose,
    PlaybackDuckingPolicy.Command PlaybackRestore)
{
    public static NearEndCleanupIntents None => default;

    public bool IsEmpty
        => CancelledCandidate.IsNone && SpeakerWaitToCancel is null && PendingTimerToDispose is null && PlaybackRestore.Kind == PlaybackDuckingPolicy.Kind.None;
}
