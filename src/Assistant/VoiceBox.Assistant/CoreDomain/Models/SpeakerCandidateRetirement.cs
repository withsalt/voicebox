namespace VoiceBox.Assistant.CoreDomain.Models;

/// <summary>待在锁外执行的声纹候选退役令牌（取消旧候选推理与旧等待 CTS）。</summary>
internal readonly struct SpeakerCandidateRetirement(SpeakerCandidateId candidateId, CancellationTokenSource? waitCts)
{
    public static SpeakerCandidateRetirement None => default;

    public SpeakerCandidateId CancelledCandidate => candidateId;

    public CancellationTokenSource? WaitToCancel => waitCts;

    public bool IsEmpty => candidateId.IsNone && waitCts is null;

    public static void CancelWait(CancellationTokenSource? cts)
    {
        if (cts is null)
            return;
        try { cts.Cancel(); }
        catch (ObjectDisposedException) { }
    }
}
