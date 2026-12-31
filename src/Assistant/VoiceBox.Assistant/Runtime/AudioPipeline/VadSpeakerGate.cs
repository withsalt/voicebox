using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>
/// 运行时 VAD 声纹门控（用于 Thinking 打断与 Idle SingleTalk 候选）。
/// 仅依赖中性 <see cref="ISpeakerCandidateSession"/> 与只读 <see cref="RuntimeContext"/>，零 PCM 拷贝、零跨能力强耦合、零停机写句柄泄露。
/// </summary>
internal sealed class VadSpeakerGate
{
    private readonly ISpeakerCandidateSession? _session;
    private readonly RuntimeContext _runtime;
    private readonly ControlChannel _control;
    private readonly IRuntimeTaskTracker _tasks;
    private readonly ILogger _logger;
    private readonly bool _singleTalkEffective;
    private readonly Lock _verdictLock = new();
    private long _activeGeneration;
    private long _highestSeenGeneration;
    private int _lastDeniedStatus = (int)SpeakerVerificationStatus.Unavailable;
    private int _lastDeniedReason = (int)SpeakerVerificationReason.None;
    private string? _lastMatchedUserId;

    public VadSpeakerGate(
        RuntimeContext runtime,
        ISpeakerCandidateSession? session,
        bool singleTalkEffective,
        ILogger? logger = null)
    {
        _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        _session = session;
        _singleTalkEffective = session is not null && singleTalkEffective;
        _control = runtime.Control;
        _tasks = runtime.Tasks;
        _logger = logger ?? runtime.Loggers.CreateLogger<VadSpeakerGate>();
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

        SpeakerCandidateRetirement retirement;
        lock (_verdictLock)
        {
            _activeGeneration = 0;
            retirement = _session.ResetDeferred(cancelCandidate: true);
        }

        _session.ExecuteRetirement(in retirement);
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

        if (!_session.TryEvaluate(generation, out SpeakerCandidateEvaluation evaluation))
            return BargeInSpeakerGateStatus.Rejected;

        SpeakerVerificationResult result = evaluation.Result;
        SpeakerEvidenceQuery query = evaluation.Query;
        return MapEvaluateResult(generation, in result, in query);
    }

    public void CompleteInput(TimeSpan duration)
    {
        if (_session is null
            || !_session.TryCompleteInput(
                out long generation,
                out SpeakerVerificationPurpose purpose,
                out bool hasRange,
                out SpeakerEvidenceQuery query))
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

        if (!_session.TryEvaluate(generation, out SpeakerCandidateEvaluation evaluation))
            return;

        if (evaluation.Result.IsFinal)
        {
            SpeakerEvidenceQuery evaluatedQuery = evaluation.Query;
            Resolve(generation, purpose, evaluation.Result, in evaluatedQuery, hasQuery: true, duration);
            return;
        }

        if (_session.TryStartCompletionWait(generation, _runtime.StoppingToken, out Task<SpeakerCandidateEvaluation?> waitTask))
            _tasks.Track(ObserveCompletionWaitAsync(generation, purpose, evaluation.Query, duration, waitTask), "speaker.vad-verification", ownerTurnId: null);
    }

    private async Task ObserveCompletionWaitAsync(
        long generation,
        SpeakerVerificationPurpose purpose,
        SpeakerEvidenceQuery query,
        TimeSpan duration,
        Task<SpeakerCandidateEvaluation?> waitTask)
    {
        try
        {
            SpeakerCandidateEvaluation? outcome = await waitTask.ConfigureAwait(false);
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

        bool authorizedMatch = result.Status == SpeakerVerificationStatus.Match
            && !string.IsNullOrWhiteSpace(result.MatchedUserId)
            && _session!.IsEnrolledUser(result.MatchedUserId);
        BargeInSpeakerGateStatus status = authorizedMatch ? BargeInSpeakerGateStatus.Match : BargeInSpeakerGateStatus.Rejected;
        SpeakerVerificationStatus effectiveVerificationStatus = authorizedMatch
            ? SpeakerVerificationStatus.Match
            : result.Status == SpeakerVerificationStatus.Match ? SpeakerVerificationStatus.Mismatch : result.Status;
        SpeakerVerificationReason effectiveReason = authorizedMatch
            ? result.Reason
            : result.Status == SpeakerVerificationStatus.Match ? SpeakerVerificationReason.MajorityMismatch : result.Reason;
        if (status == BargeInSpeakerGateStatus.Match)
        {
            Volatile.Write(ref _lastMatchedUserId, result.MatchedUserId);
        }
        else
        {
            Volatile.Write(ref _lastMatchedUserId, null);
            Volatile.Write(ref _lastDeniedStatus, (int)effectiveVerificationStatus);
            Volatile.Write(ref _lastDeniedReason, (int)effectiveReason);
            LogCandidateDenied(in result, in query, hasQuery);
        }

        var verdict = new VadSpeakerGateVerdict(
            purpose,
            status,
            effectiveVerificationStatus,
            pendingSpeechEnd,
            generation,
            authorizedMatch ? result.MatchedUserId : null,
            effectiveReason);
        _ = _control.TryEnqueueCritical(ControlMessage.SpeakerGateResolved(verdict));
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
                if (!string.IsNullOrWhiteSpace(result.MatchedUserId) && _session!.IsEnrolledUser(result.MatchedUserId))
                {
                    if (_session.IsCurrent(generation))
                        Volatile.Write(ref _lastMatchedUserId, result.MatchedUserId);
                    return BargeInSpeakerGateStatus.Match;
                }

                if (_session!.IsCurrent(generation))
                {
                    Volatile.Write(ref _lastMatchedUserId, null);
                    Volatile.Write(ref _lastDeniedStatus, (int)SpeakerVerificationStatus.Mismatch);
                    Volatile.Write(ref _lastDeniedReason, (int)SpeakerVerificationReason.MajorityMismatch);
                }
                LogCandidateDenied(in result, in query, hasQuery: true);
                return BargeInSpeakerGateStatus.Rejected;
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
