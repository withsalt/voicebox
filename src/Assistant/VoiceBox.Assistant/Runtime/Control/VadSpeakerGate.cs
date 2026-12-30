using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// Runtime-layer speaker identity gate for VAD Thinking barge-in and idle SingleTalk candidates.
/// Consumes exact <see cref="AudioSegment"/> coordinates emitted by VAD and queries
/// <see cref="SpeakerCandidateSession"/> directly without any PCM reservoir or byte-sequence lookup.
/// </summary>
internal sealed class VadSpeakerGate
{
    private readonly SpeakerCandidateSession? _session;
    private readonly ControlMailbox _mailbox;
    private readonly AssistantTaskSupervisor _tasks;
    private readonly AssistantLifecycle _lifecycle;
    private readonly ILogger _logger;
    private readonly bool _singleTalkEffective;
    private readonly object _verdictLock = new();
    private long _activeGeneration;
    private long _highestSeenGeneration;
    private int _lastDeniedStatus = (int)SpeakerVerificationStatus.Unavailable;
    private int _lastDeniedReason = (int)SpeakerVerificationReason.None;
    private string? _lastMatchedUserId;

    public VadSpeakerGate(
        ISpeakerVerifier? speaker,
        ControlMailbox mailbox,
        AssistantTaskSupervisor tasks,
        AssistantLifecycle lifecycle,
        ILogger logger,
        TimeProvider? timeProvider = null)
    {
        _session = speaker is null ? null : new SpeakerCandidateSession(speaker, timeProvider);
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _tasks = tasks ?? throw new ArgumentNullException(nameof(tasks));
        _lifecycle = lifecycle ?? throw new ArgumentNullException(nameof(lifecycle));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _singleTalkEffective = speaker is not null && speaker.Policy.IsEnabled(SpeakerVerificationPurpose.SingleTalk);
    }

    public bool IsIdentityRequired => _session is not null;

    public bool IsSingleTalkEffective => _singleTalkEffective;

    public bool HasActiveCandidate => _session?.IsActive == true;

    public SpeakerVerificationPurpose? ActivePurpose => _session?.ActivePurpose;

    public SpeakerVerificationStatus LastDeniedStatus => (SpeakerVerificationStatus)Volatile.Read(ref _lastDeniedStatus);

    public SpeakerVerificationReason LastDeniedReason => (SpeakerVerificationReason)Volatile.Read(ref _lastDeniedReason);

    public string? LastMatchedUserId => Volatile.Read(ref _lastMatchedUserId);

    public long BeginCandidate(SpeakerVerificationPurpose purpose)
    {
        if (_session is null)
            return 0;

        if (purpose == SpeakerVerificationPurpose.SingleTalk && !_singleTalkEffective)
        {
            Reset();
            throw new InvalidOperationException("A single-talk speaker candidate was requested although the SingleTalk purpose is not effective.");
        }

        long generation = _session.Begin(purpose);
        Volatile.Write(ref _lastMatchedUserId, null);
        lock (_verdictLock)
        {
            if (generation > _highestSeenGeneration)
            {
                _highestSeenGeneration = generation;
                _activeGeneration = _session.IsCurrent(generation) ? generation : 0;
            }
        }

        return generation;
    }

    public void Reset()
    {
        if (_session is null)
            return;

        SpeakerCandidateSession.Retirement retirement;
        lock (_verdictLock)
        {
            _activeGeneration = 0;
            retirement = _session.ResetDeferred(cancelCandidate: true);
        }

        retirement.Execute(_session.Verifier);
    }

    public bool TryConsumeVerdict(long generation)
    {
        lock (_verdictLock)
        {
            if (generation <= 0 || _activeGeneration != generation)
                return false;
            _activeGeneration = 0;
            return true;
        }
    }

    public BargeInSpeakerGateStatus Evaluate(in AudioSegment segment)
    {
        if (_session is null || !_session.TryGetCurrentGeneration(out long generation))
            return BargeInSpeakerGateStatus.Match;

        if (!segment.IsNonEmpty)
            return DenyUnavailable(generation, SpeakerVerificationReason.NotReady);

        if (!_session.TryExtendContiguousRange(generation, segment.StreamEpoch, segment.StartSample, segment.EndSampleExclusive, out bool rangeInvalid))
            return BargeInSpeakerGateStatus.Rejected;
        if (rangeInvalid)
            return DenyUnavailable(generation, SpeakerVerificationReason.CandidateRangeInvalid, segment.StartSample, segment.EndSampleExclusive);

        if (!_session.TryEvaluate(generation, out SpeakerCandidateSession.Evaluation evaluation))
            return BargeInSpeakerGateStatus.Rejected;

        SpeakerVerificationResult result = evaluation.Result;
        SpeakerEvidenceQuery query = evaluation.Query;
        return MapEvaluateResult(generation, in result, in query);
    }

    public void CompleteInput(TimeSpan duration)
    {
        if (_session is null || !_session.TryCompleteInput(out long generation, out SpeakerVerificationPurpose purpose, out bool hasRange, out SpeakerEvidenceQuery query))
            return;

        if (!hasRange)
        {
            Resolve(
                generation,
                purpose,
                SpeakerVerificationResult.Unavailable(0, in query, SpeakerVerificationReason.CandidateRangeInvalid),
                in query,
                hasQuery: false,
                duration);
            return;
        }

        if (!_session.TryEvaluate(generation, out SpeakerCandidateSession.Evaluation evaluation))
            return;

        if (evaluation.Result.IsFinal)
        {
            SpeakerEvidenceQuery evaluatedQuery = evaluation.Query;
            Resolve(generation, purpose, evaluation.Result, in evaluatedQuery, hasQuery: true, duration);
            return;
        }

        if (_session.TryStartCompletionWait(generation, _lifecycle.Token, out Task<SpeakerCandidateSession.Evaluation?> waitTask))
            _tasks.Track(ObserveCompletionWaitAsync(generation, purpose, evaluation.Query, duration, waitTask), "speaker.vad-verification", ownerTurnId: null);
    }

    private async Task ObserveCompletionWaitAsync(
        long generation,
        SpeakerVerificationPurpose purpose,
        SpeakerEvidenceQuery query,
        TimeSpan duration,
        Task<SpeakerCandidateSession.Evaluation?> waitTask)
    {
        try
        {
            SpeakerCandidateSession.Evaluation? outcome = await waitTask.ConfigureAwait(false);
            if (outcome is { } final)
            {
                SpeakerEvidenceQuery finalQuery = final.Query;
                Resolve(final.Generation, purpose, final.Result, in finalQuery, hasQuery: true, duration);
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "VAD 说话人异步等待异常，按不可用收敛: purpose={Purpose}, candidate={CandidateId}.", purpose, query.CandidateId);
            SpeakerVerificationResult unavailable = SpeakerVerificationResult.Unavailable(0, in query, SpeakerVerificationReason.ProviderError);
            Resolve(generation, purpose, unavailable, in query, hasQuery: true, duration);
        }
    }

    private void Resolve(
        long generation,
        SpeakerVerificationPurpose purpose,
        SpeakerVerificationResult result,
        in SpeakerEvidenceQuery query,
        bool hasQuery,
        TimeSpan? pendingSpeechEnd)
    {
        if (result.Status == SpeakerVerificationStatus.Pending || !_session!.TryCloseIfCurrent(generation))
            return;

        BargeInSpeakerGateStatus status = result.Status == SpeakerVerificationStatus.Match ? BargeInSpeakerGateStatus.Match : BargeInSpeakerGateStatus.Rejected;
        if (status == BargeInSpeakerGateStatus.Match)
        {
            Volatile.Write(ref _lastMatchedUserId, result.MatchedUserId);
        }
        else
        {
            Volatile.Write(ref _lastMatchedUserId, null);
            Volatile.Write(ref _lastDeniedStatus, (int)result.Status);
            Volatile.Write(ref _lastDeniedReason, (int)result.Reason);
            LogCandidateDenied(in result, in query, hasQuery);
        }

        var verdict = new VadSpeakerGateVerdict(purpose, status, result.Status, pendingSpeechEnd, generation, result.MatchedUserId, result.Reason);
        _ = _mailbox.TryEnqueueCritical(ControlMessage.SpeakerGateResolved(verdict));
    }

    private BargeInSpeakerGateStatus DenyUnavailable(long generation, SpeakerVerificationReason reason, long startSample = 0, long endSample = 0)
    {
        if (_session!.IsCurrent(generation))
        {
            Volatile.Write(ref _lastMatchedUserId, null);
            Volatile.Write(ref _lastDeniedStatus, (int)SpeakerVerificationStatus.Unavailable);
            Volatile.Write(ref _lastDeniedReason, (int)reason);
        }

        if (_logger.IsEnabled(LogLevel.Debug))
        {
            _logger.LogDebug(
                "VAD 说话人验证不可用: status={Status}, reason={Reason}, range=[{Start},{End}).",
                SpeakerVerificationStatus.Unavailable,
                reason,
                startSample,
                endSample);
        }

        return BargeInSpeakerGateStatus.Rejected;
    }

    private BargeInSpeakerGateStatus MapEvaluateResult(long generation, in SpeakerVerificationResult result, in SpeakerEvidenceQuery query)
    {
        switch (result.Status)
        {
            case SpeakerVerificationStatus.Match:
                if (_session!.IsCurrent(generation))
                    Volatile.Write(ref _lastMatchedUserId, result.MatchedUserId);
                return BargeInSpeakerGateStatus.Match;
            case SpeakerVerificationStatus.Pending:
                return BargeInSpeakerGateStatus.Pending;
            default:
                if (_session!.IsCurrent(generation))
                {
                    Volatile.Write(ref _lastMatchedUserId, null);
                    Volatile.Write(ref _lastDeniedStatus, (int)result.Status);
                    Volatile.Write(ref _lastDeniedReason, (int)result.Reason);
                }
                LogCandidateDenied(in result, in query, hasQuery: true);
                return BargeInSpeakerGateStatus.Rejected;
        }
    }

    private void LogCandidateDenied(in SpeakerVerificationResult result, in SpeakerEvidenceQuery query, bool hasQuery)
    {
        if (!_logger.IsEnabled(LogLevel.Debug))
            return;

        _logger.LogDebug(
            "VAD 候选说话人验证拒绝: candidate={CandidateId}, status={Status}, reason={Reason}, score={Score:F4}, threshold={Threshold:F4}, "
            + "observed={Observed}, matched={Matched}/{Required}, range=[{Start},{End}), inputComplete={InputComplete}.",
            result.CandidateId,
            result.Status,
            result.Reason,
            result.Score,
            result.Threshold,
            result.ObservedWindows,
            result.MatchedWindows,
            result.RequiredMatches,
            hasQuery ? query.CandidateStartSample : 0,
            hasQuery ? query.CandidateEndSampleExclusive : 0,
            hasQuery && query.InputComplete);
    }
}
