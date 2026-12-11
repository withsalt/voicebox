using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Lock-free internal collaborator (guarded by <c>NearEndCoordinator._stateLock</c>) owning the
/// active playback-interruption speaker candidate lifecycle, inference deadline window, denied-anchor
/// floor, and background wait cancellation slot.
/// </summary>
internal sealed class NearEndSpeakerCandidate
{
    public enum Status
    {
        None,
        AwaitingSpeaker,
        Authorized,
    }

    private BoundedInferenceDeadline _inferenceDeadline;
    private CancellationTokenSource? _waitCancellation;
    private long _waitGeneration;
    private bool _waitHasFiniteTimeout;

    public Status State { get; private set; }
    public bool Active => State != Status.None;
    public bool Authorized => State == Status.Authorized;
    public SpeakerCandidateId CandidateId { get; private set; }
    public long OwnerTurnId { get; private set; }
    public BargeInDecision Decision { get; private set; }
    public BargeInDecision AuthorizedDecision { get; private set; }
    public long StreamEpoch { get; private set; }
    public long MainStartSample { get; private set; } = -1;
    public long EndSample { get; private set; }
    public long DeadlineSample { get; private set; }
    public bool StrongUpstreamEvidence { get; private set; }
    public bool DtdInterruptObserved { get; private set; }
    public bool EndpointObserved { get; private set; }
    public SpeakerVerificationResult SpeakerResult { get; private set; }
    public long Generation { get; private set; }
    public long DeniedAnchorEpoch { get; private set; }
    public long DeniedAnchorFloor { get; private set; }

    public void BeginSpeaker(
        in BargeInDecision decision,
        SpeakerCandidateId candidateId,
        long ownerTurnId,
        long anchorSample,
        long endSampleExclusive,
        long deadlineSample,
        bool strongUpstreamEvidence)
    {
        State = Status.AwaitingSpeaker;
        CandidateId = candidateId;
        OwnerTurnId = ownerTurnId;
        Decision = decision;
        AuthorizedDecision = default;
        StreamEpoch = decision.StreamEpoch;
        MainStartSample = anchorSample;
        EndSample = endSampleExclusive;
        DeadlineSample = deadlineSample;
        _inferenceDeadline.Reset();
        StrongUpstreamEvidence = strongUpstreamEvidence;
        DtdInterruptObserved = decision.Action == BargeInAction.Interrupt;
        EndpointObserved = false;
        SpeakerResult = default;
        Generation = checked(Generation + 1);
    }

    public void Clear()
    {
        State = Status.None;
        CandidateId = default;
        OwnerTurnId = 0;
        Decision = default;
        AuthorizedDecision = default;
        StreamEpoch = 0;
        MainStartSample = -1;
        EndSample = 0;
        DeadlineSample = 0;
        _inferenceDeadline.Reset();
        StrongUpstreamEvidence = false;
        DtdInterruptObserved = false;
        EndpointObserved = false;
        SpeakerResult = default;
    }

    public void Authorize()
    {
        if (State != Status.AwaitingSpeaker)
            return;

        State = Status.Authorized;
        AuthorizedDecision = Decision;
    }

    public void ObserveDecision(in BargeInDecision decision, bool strongNearEnd)
    {
        if (!Active || decision.StreamEpoch != StreamEpoch)
            return;

        Decision = decision;
        if (decision.Action == BargeInAction.Interrupt)
        {
            DtdInterruptObserved = true;
            StrongUpstreamEvidence |= strongNearEnd;
        }
    }

    public void ExtendEndSample(long endSampleExclusive) => EndSample = Math.Max(EndSample, endSampleExclusive);

    public void TryMarkEndpointObserved(long streamEpoch, long endSampleExclusive)
    {
        if (Active && !Authorized && StreamEpoch == streamEpoch && endSampleExclusive > MainStartSample)
        {
            EndpointObserved = true;
            EndSample = Math.Min(Math.Max(EndSample, endSampleExclusive), DeadlineSample);
        }
    }

    public bool ObserveInferenceDeadline(in SpeakerVerificationResult result, long nowTimestamp, TimeProvider clock, TimeSpan budget, out TimeSpan remaining)
        => _inferenceDeadline.ObservePendingWindow(in result, nowTimestamp, clock, budget, out remaining);

    public void SetSpeakerResult(in SpeakerVerificationResult result)
    {
        if (Active)
            SpeakerResult = result;
    }

    public bool IsCurrent(long generation) => Active && Generation == generation;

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

    public void RecordDeniedAnchor(in BargeInDecision decision, in SpeakerVerificationResult verdict)
    {
        long deniedEpoch = StreamEpoch;
        long deniedFloor = ComputeDeniedAnchorFloor(in decision, in verdict, MainStartSample, EndSample);
        if (deniedEpoch <= 0 || deniedFloor <= 0)
            return;

        if (DeniedAnchorEpoch != deniedEpoch)
        {
            DeniedAnchorEpoch = deniedEpoch;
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

    public bool TryBuildSpeakerQuery(long generation, out SpeakerEvidenceQuery query)
    {
        query = default;
        if (!Active || Authorized || !IsCurrent(generation) || MainStartSample < 0)
            return false;

        long candidateEnd = Math.Min(EndSample, DeadlineSample);
        if (candidateEnd <= MainStartSample)
            return false;

        bool inputComplete = EndSample >= DeadlineSample || EndpointObserved;
        query = new SpeakerEvidenceQuery(
            SpeakerVerificationPurpose.BargeInCommand,
            StreamEpoch,
            MainStartSample,
            candidateEnd,
            InputComplete: inputComplete,
            StrongUpstreamEvidence: StrongUpstreamEvidence,
            CandidateId: CandidateId,
            OwnerTurnId: OwnerTurnId);
        return true;
    }

    public bool TryArmWait(long generation, bool hasFiniteTimeout, out CancellationTokenSource created, out CancellationTokenSource? staleToCancel)
    {
        if (_waitCancellation is not null && _waitGeneration == generation && (_waitHasFiniteTimeout || !hasFiniteTimeout))
        {
            created = null!;
            staleToCancel = null;
            return false;
        }

        staleToCancel = TakeWaitForCancel();
        created = new CancellationTokenSource();
        _waitCancellation = created;
        _waitGeneration = generation;
        _waitHasFiniteTimeout = hasFiniteTimeout;
        return true;
    }

    public CancellationTokenSource? TakeWaitForCancel()
    {
        CancellationTokenSource? cancellation = _waitCancellation;
        _waitCancellation = null;
        _waitGeneration = 0;
        _waitHasFiniteTimeout = false;
        return cancellation;
    }

    public void ReleaseWait(CancellationTokenSource cancellation)
    {
        if (ReferenceEquals(_waitCancellation, cancellation))
        {
            _waitCancellation = null;
            _waitGeneration = 0;
            _waitHasFiniteTimeout = false;
        }
    }

    private static long ComputeDeniedAnchorFloor(in BargeInDecision decision, in SpeakerVerificationResult verdict, long deniedAnchor, long deniedEnd)
    {
        long floor = deniedAnchor >= 0 ? checked(deniedAnchor + 1) : 0;
        if (verdict.LatestEvaluatedWindowStartSample >= 0)
            floor = Math.Max(floor, checked(verdict.LatestEvaluatedWindowStartSample + 1));
        else if (decision.StartSample > 0)
            floor = Math.Max(floor, decision.StartSample);

        if (deniedEnd > 0 && floor > deniedEnd)
            floor = deniedEnd;
        return floor;
    }
}
