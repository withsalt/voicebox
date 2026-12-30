using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Lock-free BargeIn-specific candidate metadata guarded by <c>NearEndCoordinator._stateLock</c>.
/// Pairs with <see cref="Speaker.Controllers.SpeakerCandidateSession"/> (which owns candidate ID,
/// interval bounds, inference deadline, and async wait cancellation) to track DTD decision state,
/// authorization handoff, and denied-anchor floor progression.
/// </summary>
internal sealed class NearEndSpeakerCandidate
{
    private long _boundGeneration;

    public long BoundGeneration => _boundGeneration;
    public long CandidateId { get; private set; }
    public long OwnerTurnId { get; private set; }
    public long StreamEpoch { get; private set; }
    public bool Active => _boundGeneration != 0;
    public bool IsActiveVolatile => Volatile.Read(ref _boundGeneration) != 0;
    public bool Authorized { get; private set; }
    public BargeInDecision Decision { get; private set; }
    public BargeInDecision AuthorizedDecision { get; private set; }
    public SpeakerVerificationResult? AuthorizedResult { get; private set; }
    public bool DtdInterruptObserved { get; private set; }
    public long DeniedAnchorEpoch { get; private set; }
    public long DeniedAnchorFloor { get; private set; }

    public void Begin(long generation, long candidateId, long ownerTurnId, long streamEpoch, in BargeInDecision decision)
    {
        Volatile.Write(ref _boundGeneration, generation);
        CandidateId = candidateId;
        OwnerTurnId = ownerTurnId;
        StreamEpoch = streamEpoch;
        Authorized = false;
        Decision = decision;
        AuthorizedDecision = default;
        AuthorizedResult = null;
        DtdInterruptObserved = decision.Action == BargeInAction.Interrupt;
    }

    public void Clear()
    {
        Volatile.Write(ref _boundGeneration, 0);
        CandidateId = 0;
        OwnerTurnId = 0;
        StreamEpoch = 0;
        Authorized = false;
        Decision = default;
        AuthorizedDecision = default;
        AuthorizedResult = null;
        DtdInterruptObserved = false;
    }

    public void Authorize()
    {
        if (!Active || Authorized)
            return;

        Authorized = true;
        AuthorizedDecision = Decision;
        AuthorizedResult = null;
    }

    public void Authorize(in BargeInDecision decision, in SpeakerVerificationResult result)
    {
        if (!Active || Authorized)
            return;

        Decision = decision;
        Authorized = true;
        AuthorizedDecision = decision;
        AuthorizedResult = result;
    }

    public bool ObserveDecision(in BargeInDecision decision, long sessionStreamEpoch, bool strongNearEnd)
    {
        if (!Active || decision.StreamEpoch != sessionStreamEpoch)
            return false;

        Decision = decision;
        if (decision.Action == BargeInAction.Interrupt)
        {
            DtdInterruptObserved = true;
            return strongNearEnd;
        }

        return false;
    }

    public bool IsCurrent(long generation) => Active && BoundGeneration == generation;

    public bool TryGetDeniedAnchorFloor(long streamEpoch, out long floor)
    {
        if (DeniedAnchorEpoch == streamEpoch && DeniedAnchorFloor > 0)
        {
            floor = DeniedAnchorFloor;
            return true;
        }

        floor = 0;
        return false;
    }

    public void RecordDeniedAnchor(long streamEpoch, long mainStartSample, long endSample, in BargeInDecision decision, in SpeakerVerificationResult verdict)
    {
        long deniedFloor = ComputeDeniedAnchorFloor(in decision, in verdict, mainStartSample, endSample);
        if (streamEpoch <= 0 || deniedFloor <= 0)
            return;

        if (DeniedAnchorEpoch != streamEpoch)
        {
            DeniedAnchorEpoch = streamEpoch;
            DeniedAnchorFloor = deniedFloor;
        }
        else
        {
            DeniedAnchorFloor = Math.Max(DeniedAnchorFloor, deniedFloor);
        }
    }

    public void ClearDeniedAnchor()
    {
        DeniedAnchorEpoch = 0;
        DeniedAnchorFloor = 0;
    }

    private static long ComputeDeniedAnchorFloor(in BargeInDecision decision, in SpeakerVerificationResult verdict, long deniedAnchor, long deniedEnd)
    {
        long floor = deniedAnchor >= 0 ? checked(deniedAnchor + 1) : 0;
        if (verdict.ObservedWindows > 0 && verdict.EvidenceStartSample >= 0)
            floor = Math.Max(floor, checked(verdict.EvidenceStartSample + 1));
        else if (decision.StartSample > 0)
            floor = Math.Max(floor, decision.StartSample);

        if (deniedEnd > 0 && floor > deniedEnd)
            floor = deniedEnd;
        return floor;
    }
}
