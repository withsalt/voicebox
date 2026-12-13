using VoiceBox.Assistant.Modules.Speaker.Contracts;

namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Lock-free cleanup intent captured when a speaker candidate is reset, replaced, or closed.
/// Must be executed outside caller state locks so CTS cancellation and verifier cancellation
/// never inline onto a lock-holding thread.
/// </summary>
internal readonly record struct SpeakerCandidateRetirement(SpeakerCandidateId CancelledCandidate, CancellationTokenSource? WaitToCancel)
{
    public static SpeakerCandidateRetirement None => default;

    public bool IsEmpty => CancelledCandidate.IsNone && WaitToCancel is null;

    public void Execute(ISpeakerVerifier? verifier)
    {
        CancelWait(WaitToCancel);
        if (!CancelledCandidate.IsNone)
            verifier?.Cancel(CancelledCandidate);
    }

    public static void CancelWait(CancellationTokenSource? waitToCancel)
    {
        if (waitToCancel is null)
            return;

        try { waitToCancel.Cancel(); }
        catch (ObjectDisposedException) { }
    }
}
