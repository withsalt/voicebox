using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Contracts;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Controllers;

/// <summary>
/// Verifies speaker identity for VAD barge-in and optional idle single-talk candidates. Owns the
/// versioned candidate session, per-candidate async wait cancellation, and bounded inference
/// deadline under a single leaf lock, and reports asynchronous endpoint verdicts through
/// <see cref="VadSpeakerGateHost"/>.
/// </summary>
internal sealed class VadSpeakerGate
{
    private readonly ISpeakerVerifier? _speaker;
    private readonly ISpeechTimelineLocator? _timeline;
    private readonly VadSpeakerGateHost _host;
    private readonly ILogger _logger;
    private readonly bool _singleTalkEffective;
    private readonly TimeProvider _timeProvider;
    private readonly object _stateLock = new();
    private SpeakerEvidenceQuery? _query;
    private SpeakerVerificationPurpose _purpose;
    private SpeakerCandidateId _candidateId;
    private CancellationTokenSource? _candidateWaitCts;
    private long _version;
    private bool _candidateActive;
    private long _inferenceReadyTimestamp = -1;
    private long _deadlineVersion = -1;
    private long _pendingWindowStart = -1;
    private long _pendingWindowEnd = -1;
    private int _lastDeniedStatus = (int)SpeakerVerificationStatus.Unavailable;
    // -1 when no candidate is active; otherwise the active SpeakerVerificationPurpose.
    private int _activePurpose = -1;

    public VadSpeakerGate(
        ISpeakerVerifier? speaker,
        VadSpeakerGateHost host,
        ISpeechTimelineLocator? timeline,
        ILogger logger,
        TimeProvider? timeProvider = null)
    {
        _speaker = speaker;
        _host = host ?? throw new ArgumentNullException(nameof(host));
        _timeline = timeline;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _timeProvider = timeProvider ?? TimeProvider.System;
        _singleTalkEffective = speaker is not null && speaker.Policy.IsEnabled(SpeakerVerificationPurpose.SingleTalk);
    }

    public bool IsIdentityRequired => _speaker is not null;

    public bool IsSingleTalkEffective => _singleTalkEffective;

    public bool HasActiveCandidate => Volatile.Read(ref _activePurpose) >= 0;

    public SpeakerVerificationPurpose? ActivePurpose
    {
        get
        {
            int purpose = Volatile.Read(ref _activePurpose);
            return purpose < 0 ? null : (SpeakerVerificationPurpose)purpose;
        }
    }

    public SpeakerVerificationStatus LastDeniedStatus => (SpeakerVerificationStatus)Volatile.Read(ref _lastDeniedStatus);

    public void BeginCandidate(SpeakerVerificationPurpose purpose)
    {
        if (_speaker is null)
        {
            Reset();
            return;
        }

        if (purpose == SpeakerVerificationPurpose.SingleTalk && !_singleTalkEffective)
        {
            Reset();
            throw new InvalidOperationException("A single-talk speaker candidate was requested although the SingleTalk purpose is not effective.");
        }

        SpeakerCandidateId candidateId = _speaker.NewCandidateId();
        SpeakerCandidateId previous;
        CancellationTokenSource? previousWaitCts;
        lock (_stateLock)
        {
            previous = _candidateId;
            previousWaitCts = _candidateWaitCts;
            _candidateWaitCts = null;
            _version = checked(_version + 1);
            _candidateActive = true;
            _purpose = purpose;
            _candidateId = candidateId;
            _query = null;
            ResetDeadlineLocked();
            Volatile.Write(ref _activePurpose, (int)purpose);
        }

        CancelRetiredCandidate(previous, previousWaitCts);
    }

    public void Reset()
    {
        SpeakerCandidateId previous;
        CancellationTokenSource? previousWaitCts;
        lock (_stateLock)
        {
            previous = _candidateId;
            previousWaitCts = _candidateWaitCts;
            _candidateWaitCts = null;
            _version = checked(_version + 1);
            _candidateActive = false;
            _candidateId = default;
            _query = null;
            ResetDeadlineLocked();
            Volatile.Write(ref _activePurpose, -1);
        }

        CancelRetiredCandidate(previous, previousWaitCts);
    }

    public BargeInSpeakerGateStatus Evaluate(ReadOnlySpan<float> latestAudio)
    {
        if (_speaker is null)
            return BargeInSpeakerGateStatus.Match;

        long version;
        lock (_stateLock)
        {
            if (!_candidateActive)
                return BargeInSpeakerGateStatus.Match;
            version = _version;
        }

        if (_timeline is null || !_timeline.TryLocate(latestAudio, out long streamEpoch, out long startSample, out long endSample))
        {
            // The identity ring and the processed reservoir share the source timeline; without a
            // locate there is no interval to verify, which is an availability problem, not a mismatch.
            return DenyUnavailable(version, SpeakerVerificationReason.NotReady, latestAudioSamples: latestAudio.Length);
        }

        QueryBuildStatus buildStatus = TryBuildQuery(version, streamEpoch, startSample, endSample, out SpeakerEvidenceQuery query);
        if (buildStatus == QueryBuildStatus.StaleVersion)
            return BargeInSpeakerGateStatus.Rejected;
        if (buildStatus == QueryBuildStatus.RangeInvalid)
            return DenyUnavailable(version, SpeakerVerificationReason.CandidateRangeInvalid, startSample, endSample);

        SpeakerVerificationResult result = _speaker.Evaluate(in query);
        if (!IsCurrent(version))
            return BargeInSpeakerGateStatus.Rejected;

        // Single-talk runs in parallel with ASR while the user is still speaking. Any unavailable
        // result before the endpoint is provisional; resolving it here would deny the utterance
        // mid-sentence.
        if (query.Purpose == SpeakerVerificationPurpose.SingleTalk && !query.InputComplete && result.Status == SpeakerVerificationStatus.Unavailable)
            return BargeInSpeakerGateStatus.Pending;

        if (query.Purpose == SpeakerVerificationPurpose.SingleTalk && !query.InputComplete)
            return MapEvaluateResult(version, in result, in query);

        result = ApplyBoundedDeadline(version, in query, result, out bool stillCurrent);
        return stillCurrent ? MapEvaluateResult(version, in result, in query) : BargeInSpeakerGateStatus.Rejected;
    }

    public void CompleteInput(TimeSpan duration)
    {
        if (_speaker is null)
            return;

        long version;
        SpeakerVerificationPurpose purpose;
        bool hasAlignedQuery;
        SpeakerEvidenceQuery query;
        lock (_stateLock)
        {
            if (!_candidateActive)
                return;
            version = _version;
            purpose = _purpose;
            if (_query is { } current)
            {
                query = current.InputComplete
                    ? current
                    : current with
                    {
                        InputComplete = true,
                    };
                _query = query;
                hasAlignedQuery = true;
            }
            else
            {
                query = default;
                hasAlignedQuery = false;
            }
        }

        if (!hasAlignedQuery)
        {
            Resolve(version, purpose, SpeakerVerificationResult.Unavailable(0, in query, SpeakerVerificationReason.CandidateRangeInvalid), in query, false, duration);
            return;
        }

        SpeakerVerificationResult result = _speaker.Evaluate(in query);
        if (result.IsFinal)
        {
            Resolve(version, purpose, result, in query, hasQuery: true, duration);
            return;
        }

        CancellationTokenSource waitCts = CancellationTokenSource.CreateLinkedTokenSource(_host.RunToken);
        lock (_stateLock)
        {
            if (!_candidateActive || version != _version || _candidateWaitCts is not null)
            {
                waitCts.Dispose();
                return;
            }
            _candidateWaitCts = waitCts;
        }

        _host.Track("speaker.vad-verification", WaitForDecisionAsync(version, purpose, query, duration, waitCts));
    }

    private async Task WaitForDecisionAsync(
        long version,
        SpeakerVerificationPurpose purpose,
        SpeakerEvidenceQuery query,
        TimeSpan duration,
        CancellationTokenSource waitCts)
    {
        if (_speaker is null)
        {
            ReleaseWaitCts(waitCts);
            return;
        }

        try
        {
            SpeakerVerificationResult result = await _speaker.WaitForDecisionAsync(query, _speaker.GetInferenceTimeout(query.Purpose), waitCts.Token)
                .ConfigureAwait(false);
            Resolve(version, purpose, result, in query, hasQuery: true, duration);
        }
        catch (OperationCanceledException) when (_host.IsRunCancelled || waitCts.IsCancellationRequested)
        {
        }
        finally
        {
            ReleaseWaitCts(waitCts);
        }
    }

    private void Resolve(
        long version,
        SpeakerVerificationPurpose purpose,
        SpeakerVerificationResult result,
        in SpeakerEvidenceQuery query,
        bool hasQuery,
        TimeSpan? pendingSpeechEnd)
    {
        if (result.Status == SpeakerVerificationStatus.Pending)
            return;

        BargeInSpeakerGateStatus status = result.Status == SpeakerVerificationStatus.Match
            ? BargeInSpeakerGateStatus.Match
            : BargeInSpeakerGateStatus.Rejected;
        SpeakerCandidateId previous;
        CancellationTokenSource? previousWaitCts;
        lock (_stateLock)
        {
            if (!_candidateActive || version != _version)
                return;

            if (status == BargeInSpeakerGateStatus.Rejected)
                Volatile.Write(ref _lastDeniedStatus, (int)result.Status);
            previous = _candidateId;
            previousWaitCts = _candidateWaitCts;
            _candidateWaitCts = null;
            _version = checked(_version + 1);
            _candidateActive = false;
            _candidateId = default;
            _query = null;
            ResetDeadlineLocked();
            Volatile.Write(ref _activePurpose, -1);
        }

        CancelRetiredCandidate(previous, previousWaitCts);
        if (status == BargeInSpeakerGateStatus.Rejected)
            LogCandidateDenied(in result, in query, hasQuery);

        _host.SubmitGateResolved(_host.NextOperationId(), purpose, status, pendingSpeechEnd);
    }

    private QueryBuildStatus TryBuildQuery(long version, long streamEpoch, long startSample, long endSample, out SpeakerEvidenceQuery query)
    {
        lock (_stateLock)
        {
            query = default;
            if (!_candidateActive || version != _version)
                return QueryBuildStatus.StaleVersion;

            if (_query is { } existing)
            {
                if (existing.InputComplete)
                {
                    query = existing;
                    return QueryBuildStatus.Built;
                }
                if (existing.StreamEpoch != streamEpoch || startSample > existing.CandidateEndSampleExclusive)
                    return QueryBuildStatus.RangeInvalid;
                startSample = existing.CandidateStartSample;
                endSample = Math.Max(endSample, existing.CandidateEndSampleExclusive);
            }

            query = new SpeakerEvidenceQuery(_purpose, streamEpoch, startSample, endSample, CandidateId: _candidateId);
            _query = query;
            return QueryBuildStatus.Built;
        }
    }

    private bool IsCurrent(long version)
    {
        lock (_stateLock)
            return _candidateActive && version == _version;
    }

    /// <summary>
    /// Each outstanding worker window gets the purpose's bounded inference timeout. SingleTalk is
    /// deliberately excluded while its input is open because it verifies in parallel with ASR.
    /// </summary>
    private SpeakerVerificationResult ApplyBoundedDeadline(long version, in SpeakerEvidenceQuery query, SpeakerVerificationResult result, out bool stillCurrent)
    {
        TimeSpan timeout = _speaker!.GetInferenceTimeout(query.Purpose);
        long now = _timeProvider.GetTimestamp();
        lock (_stateLock)
        {
            if (!_candidateActive || version != _version)
            {
                stillCurrent = false;
                return result;
            }

            stillCurrent = true;
            if (result.IsFinal || result.Reason != SpeakerVerificationReason.WaitingForInference)
            {
                _inferenceReadyTimestamp = -1;
                _pendingWindowStart = _pendingWindowEnd = -1;
                return result;
            }

            bool hasWindow = result.PendingWindowStartSample >= 0 && result.PendingWindowEndSampleExclusive > result.PendingWindowStartSample;
            if (_deadlineVersion != version
                || _inferenceReadyTimestamp < 0
                || (hasWindow && (_pendingWindowStart != result.PendingWindowStartSample || _pendingWindowEnd != result.PendingWindowEndSampleExclusive)))
            {
                _deadlineVersion = version;
                _inferenceReadyTimestamp = now;
            }
            if (hasWindow)
            {
                _pendingWindowStart = result.PendingWindowStartSample;
                _pendingWindowEnd = result.PendingWindowEndSampleExclusive;
            }
            if (_timeProvider.GetElapsedTime(_inferenceReadyTimestamp, now) < timeout)
                return result;
        }

        return result.WithInferenceTimeout();
    }

    private void ResetDeadlineLocked()
    {
        _inferenceReadyTimestamp = -1;
        _deadlineVersion = -1;
        _pendingWindowStart = _pendingWindowEnd = -1;
    }

    private void CancelRetiredCandidate(SpeakerCandidateId previous, CancellationTokenSource? previousWaitCts)
    {
        if (previousWaitCts is not null)
        {
            try { previousWaitCts.Cancel(); }
            catch (ObjectDisposedException) { }
        }
        if (!previous.IsNone)
            _speaker?.Cancel(previous);
    }

    private void ReleaseWaitCts(CancellationTokenSource waitCts)
    {
        lock (_stateLock)
        {
            if (ReferenceEquals(_candidateWaitCts, waitCts))
                _candidateWaitCts = null;
        }
        waitCts.Dispose();
    }

    private BargeInSpeakerGateStatus DenyUnavailable(
        long version,
        SpeakerVerificationReason reason,
        long startSample = 0,
        long endSample = 0,
        int latestAudioSamples = 0)
    {
        lock (_stateLock)
        {
            if (_candidateActive && version == _version)
                Volatile.Write(ref _lastDeniedStatus, (int)SpeakerVerificationStatus.Unavailable);
        }
        if (_logger.IsEnabled(LogLevel.Debug))
        {
            _logger.LogDebug(
                "VAD 说话人验证不可用: status={Status}, reason={Reason}, range=[{Start},{End}), latestAudioSamples={LatestAudioSamples}.",
                SpeakerVerificationStatus.Unavailable,
                reason,
                startSample,
                endSample,
                latestAudioSamples);
        }
        return BargeInSpeakerGateStatus.Rejected;
    }

    private BargeInSpeakerGateStatus MapEvaluateResult(long version, in SpeakerVerificationResult result, in SpeakerEvidenceQuery query)
    {
        switch (result.Status)
        {
            case SpeakerVerificationStatus.Match:
                return BargeInSpeakerGateStatus.Match;

            case SpeakerVerificationStatus.Pending:
                return BargeInSpeakerGateStatus.Pending;

            default:
                lock (_stateLock)
                {
                    if (_candidateActive && version == _version)
                        Volatile.Write(ref _lastDeniedStatus, (int)result.Status);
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
            "VAD 候选说话人验证拒绝: candidate={CandidateId}, status={Status}, reason={Reason}, score={Score:F4}, threshold={Threshold:F4}, " +
            "observed={Observed}, matched={Matched}/{Required}, range=[{Start},{End}), inputComplete={InputComplete}.",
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

    private enum QueryBuildStatus
    {
        Built,
        StaleVersion,
        RangeInvalid,
    }
}
