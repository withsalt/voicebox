using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ScriptedSpeakerCandidateSession(
    Func<SpeakerEvidenceQuery, SpeakerVerificationResult> evaluator,
    HashSet<string>? enrolledUsers = null) : ISpeakerCandidateSession
{
    private static readonly HashSet<string> DefaultEnrolledUsers = new(StringComparer.Ordinal) { "owner", "alice", "bob" };
    private readonly HashSet<string> _enrolledUsers = enrolledUsers ?? DefaultEnrolledUsers;
    private readonly Lock _sync = new();
    private long _nextCandidateId;
    private long _generation;
    private SpeakerCandidateAnchor _anchor;
    private bool _active;

    public int ResetCount { get; private set; }

    public bool IsActive { get { lock (_sync) return _active; } }

    public SpeakerVerificationPurpose? ActivePurpose { get { lock (_sync) return _active ? _anchor.Purpose : null; } }

    public SpeakerCandidateId CandidateId { get { lock (_sync) return new SpeakerCandidateId(_nextCandidateId); } }

    public long OwnerTurnId { get { lock (_sync) return _anchor.OwnerTurnId; } }

    public int EnrolledUserCount => _enrolledUsers.Count;

    public string? SingleEnrolledUserId => _enrolledUsers.Count == 1 ? _enrolledUsers.First() : "owner";

    public Task? EvidenceChanged => null;

    public bool IsEnrolledUser(string userId) => !string.IsNullOrWhiteSpace(userId) && _enrolledUsers.Contains(userId);

    public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextCandidateId));

    public long Begin(SpeakerVerificationPurpose purpose, long ownerTurnId = 0)
    {
        lock (_sync)
        {
            _active = true;
            _anchor = new SpeakerCandidateAnchor(purpose, 0, 0, 0, OwnerTurnId: ownerTurnId);
            return ++_generation;
        }
    }

    public long BeginDeferred(SpeakerCandidateId candidateId, in SpeakerCandidateAnchor anchor, out SpeakerCandidateRetirement retirement)
    {
        retirement = SpeakerCandidateRetirement.None;
        lock (_sync)
        {
            _active = true;
            _anchor = anchor;
            return ++_generation;
        }
    }

    public long UpsertAnchored(in SpeakerCandidateAnchor anchor)
    {
        lock (_sync)
        {
            _active = true;
            _anchor = anchor;
            return ++_generation;
        }
    }

    public void Reset()
    {
        lock (_sync)
        {
            _active = false;
            _anchor = default;
            ResetCount++;
        }
    }

    public SpeakerCandidateRetirement ResetDeferred(bool cancelCandidate = true)
    {
        Reset();
        return SpeakerCandidateRetirement.None;
    }

    public void ExecuteRetirement(in SpeakerCandidateRetirement retirement) => SpeakerCandidateRetirement.CancelWait(retirement.WaitToCancel);

    public bool TryCloseIfCurrent(long generation)
    {
        lock (_sync)
        {
            if (!_active || _generation != generation)
                return false;
            _active = false;
            return true;
        }
    }

    public bool IsCurrent(long generation) { lock (_sync) return _active && _generation == generation; }

    public bool TryGetCurrentGeneration(out long generation)
    {
        lock (_sync)
        {
            generation = _active ? _generation : 0;
            return _active;
        }
    }

    public bool TryGetSnapshot(long generation, out SpeakerCandidateSnapshot snapshot)
    {
        lock (_sync)
        {
            if (!_active || _generation != generation)
            {
                snapshot = default;
                return false;
            }

            snapshot = new SpeakerCandidateSnapshot(
                generation,
                new SpeakerCandidateId(_nextCandidateId),
                _anchor.OwnerTurnId,
                _anchor.StreamEpoch,
                _anchor.StartSample,
                _anchor.EndSampleExclusive,
                default);
            return true;
        }
    }

    public bool TryExtendRange(long generation, long streamEpoch, long endSampleExclusive, bool hasDiscontinuity, out bool invalidFrame)
    {
        invalidFrame = hasDiscontinuity;
        return IsCurrent(generation);
    }

    public bool TryExtendContiguousRange(long generation, long streamEpoch, long startSample, long endSampleExclusive, out bool rangeInvalid)
    {
        rangeInvalid = false;
        return IsCurrent(generation);
    }

    public void MarkStrongUpstreamEvidence(long generation) { }

    public void TryMarkInputComplete(long streamEpoch, long endSampleExclusive) { }

    public bool TryCompleteInput(out long generation, out SpeakerVerificationPurpose purpose, out bool hasRange, out SpeakerEvidenceQuery query)
    {
        generation = 0;
        purpose = default;
        hasRange = false;
        query = default;
        return false;
    }

    public bool TryEvaluate(long generation, out SpeakerCandidateEvaluation evaluation, bool enforceCompleteBudget = false)
    {
        SpeakerCandidateAnchor anchor;
        lock (_sync)
        {
            if (!_active || _generation != generation)
            {
                evaluation = default;
                return false;
            }

            anchor = _anchor;
        }

        var query = new SpeakerEvidenceQuery(
            anchor.Purpose,
            anchor.StreamEpoch,
            anchor.StartSample,
            anchor.EndSampleExclusive,
            InputComplete: anchor.InputComplete,
            FocusStartSample: anchor.FocusStartSample,
            FocusEndSampleExclusive: anchor.FocusEndSampleExclusive,
            StrongUpstreamEvidence: anchor.StrongUpstreamEvidence,
            CandidateId: NewCandidateId(),
            OwnerTurnId: anchor.OwnerTurnId);
        SpeakerVerificationResult result = evaluator(query);
        evaluation = new SpeakerCandidateEvaluation(generation, anchor.OwnerTurnId, query, result, Timeout.InfiniteTimeSpan);
        return true;
    }

    public bool TryStartStreamingWait(
        long generation,
        Task updateSignal,
        TimeSpan initialRemaining,
        CancellationToken linkedToken,
        out Task<SpeakerCandidateEvaluation?> waitTask)
    {
        waitTask = null!;
        return false;
    }

    public bool TryStartCompletionWait(long generation, CancellationToken linkedToken, out Task<SpeakerCandidateEvaluation?> waitTask)
    {
        waitTask = null!;
        return false;
    }
}
