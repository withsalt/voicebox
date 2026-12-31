using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.Speaker.Diagnostics;

/// <summary>流式身份识别数据面的无锁计数与候选状态迁移日志（全量基于注入 <see cref="TimeProvider"/>）。</summary>
internal sealed class SpeakerVerificationDiagnostics
{
    private const int MaxTrackedCandidates = 256;

    private readonly record struct FinalCandidateKey(long StreamEpoch, SpeakerCandidateId CandidateId, SpeakerVerificationPurpose Purpose);

    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly Lock _candidateLock = new();
    private readonly Dictionary<SpeakerCandidateId, CandidateObservation> _candidates = [];
    private readonly HashSet<FinalCandidateKey> _finalizedKeys = [];
    private readonly Queue<FinalCandidateKey> _finalizedOrder = [];
    private long _lastSummary;
    private long _missingSamples;
    private long _finalCandidates;
    private long _queries;
    private long _matches;
    private long _pending;
    private long _mismatches;
    private long _insufficientEvidence;
    private long _unavailable;
    private long _inferenceCompleted;
    private long _inferenceLatencyTicks;
    private long _inferenceLatencyMaxTicks;
    private long _timelineGaps;
    private long _audioExpired;
    private long _invalidFrames;
    private long _appendedFrames;

    public SpeakerVerificationDiagnostics(ILogger logger, TimeProvider timeProvider)
    {
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
    }

    public void ObserveDecision(in SpeakerEvidenceQuery query, in SpeakerVerificationResult result)
    {
        if (!_logger.IsEnabled(LogLevel.Debug))
        {
            if (result.IsFinal)
            {
                lock (_candidateLock)
                    RecordFinalCandidateOnceLocked(in query);
            }

            return;
        }

        long now;
        CandidateObservation observation;
        bool changed;
        lock (_candidateLock)
        {
            now = _timeProvider.GetTimestamp();
            bool exists = _candidates.TryGetValue(query.CandidateId, out CandidateObservation previous);
            if (exists && previous.Final)
                return;
            if (!exists && _candidates.Count >= MaxTrackedCandidates)
                _candidates.Remove(_candidates.MinBy(pair => pair.Value.Started).Key);
            changed = !exists
                || previous.Status != result.Status
                || previous.Reason != result.Reason
                || previous.PendingWindowStart != result.PendingWindowStartSample
                || previous.PendingWindowEnd != result.PendingWindowEndSampleExclusive;
            observation = (exists ? previous : new CandidateObservation(now)).Observe(in result, now);
            _candidates[query.CandidateId] = observation;
            if (result.IsFinal)
                RecordFinalCandidateOnceLocked(in query);
        }

        if (changed)
        {
            _logger.LogDebug(
                "Speaker candidate: purpose={Purpose}, candidate={CandidateId}, owner={OwnerTurnId}, epoch={Epoch}, "
                + "range=[{Start},{End}), status={Status}, reason={Reason}, scoreZ={Score:F3}, thresholdZ={Threshold:F3}, "
                + "rawCos={RawCos:F4}, elapsedMs={ElapsedMs:F1}, collectingMs={CollectingMs:F1}, evidenceWaitMs={EvidenceWaitMs:F1}, "
                + "inferenceWaitMs={InferenceWaitMs:F1}, requiredEnd={RequiredEnd}, pendingWindow=[{PendingStart},{PendingEnd}).",
                query.Purpose,
                query.CandidateId.Value,
                query.OwnerTurnId,
                query.StreamEpoch,
                query.CandidateStartSample,
                query.CandidateEndSampleExclusive,
                result.Status,
                result.Reason,
                result.Score,
                result.Threshold,
                result.RawCosineScore,
                Milliseconds(now - observation.Started),
                Milliseconds(observation.CollectingTicks),
                Milliseconds(observation.EvidenceWaitTicks),
                Milliseconds(observation.InferenceWaitTicks),
                result.RequiredEvidenceEndSampleExclusive,
                result.PendingWindowStartSample,
                result.PendingWindowEndSampleExclusive);
        }

        long previousSummary = Volatile.Read(ref _lastSummary);
        if (_timeProvider.GetElapsedTime(previousSummary, now) >= TimeSpan.FromSeconds(1)
            && Interlocked.CompareExchange(ref _lastSummary, now, previousSummary) == previousSummary)
        {
            LogSummary();
        }
    }

    public void Forget(SpeakerCandidateId id)
    {
        lock (_candidateLock)
            _candidates.Remove(id);
    }

    public void LogSummary()
    {
        if (_logger.IsEnabled(LogLevel.Trace))
            _logger.LogTrace("Speaker diagnostics: {Snapshot}", Snapshot());
    }

    public void RecordQuery() => Interlocked.Increment(ref _queries);

    public void RecordResult(SpeakerVerificationStatus status, SpeakerVerificationReason reason)
    {
        switch (status)
        {
            case SpeakerVerificationStatus.Match: Interlocked.Increment(ref _matches); break;
            case SpeakerVerificationStatus.Pending: Interlocked.Increment(ref _pending); break;
            case SpeakerVerificationStatus.Mismatch: Interlocked.Increment(ref _mismatches); break;
            case SpeakerVerificationStatus.InsufficientEvidence: Interlocked.Increment(ref _insufficientEvidence); break;
            case SpeakerVerificationStatus.Unavailable: Interlocked.Increment(ref _unavailable); break;
        }

        if (reason == SpeakerVerificationReason.AudioExpired)
            Interlocked.Increment(ref _audioExpired);
    }

    public void RecordInferenceCompleted(long elapsedTicks)
    {
        Interlocked.Increment(ref _inferenceCompleted);
        Interlocked.Add(ref _inferenceLatencyTicks, elapsedTicks);
        long observed;
        do
        {
            observed = Volatile.Read(ref _inferenceLatencyMaxTicks);
            if (elapsedTicks <= observed)
                break;
        }
        while (Interlocked.CompareExchange(ref _inferenceLatencyMaxTicks, elapsedTicks, observed) != observed);
    }

    public void RecordTimelineGap(long missingSamples = 0)
    {
        Interlocked.Increment(ref _timelineGaps);
        Interlocked.Add(ref _missingSamples, missingSamples);
    }

    public void RecordInvalidFrame() => Interlocked.Increment(ref _invalidFrames);

    public void RecordAppendedFrame() => Interlocked.Increment(ref _appendedFrames);

    public SpeakerVerificationDiagnosticsSnapshot Snapshot()
        => new(
            Queries: Volatile.Read(ref _queries),
            Matches: Volatile.Read(ref _matches),
            Pending: Volatile.Read(ref _pending),
            Mismatches: Volatile.Read(ref _mismatches),
            InsufficientEvidence: Volatile.Read(ref _insufficientEvidence),
            Unavailable: Volatile.Read(ref _unavailable),
            InferenceCompleted: Volatile.Read(ref _inferenceCompleted),
            InferenceLatencyTicks: Volatile.Read(ref _inferenceLatencyTicks),
            InferenceLatencyMaxTicks: Volatile.Read(ref _inferenceLatencyMaxTicks),
            TimelineGaps: Volatile.Read(ref _timelineGaps),
            AudioExpired: Volatile.Read(ref _audioExpired),
            InvalidFrames: Volatile.Read(ref _invalidFrames),
            AppendedFrames: Volatile.Read(ref _appendedFrames),
            MissingSamples: Volatile.Read(ref _missingSamples),
            FinalCandidates: Volatile.Read(ref _finalCandidates),
            TimestampFrequency: _timeProvider.TimestampFrequency);

    private void RecordFinalCandidateOnceLocked(in SpeakerEvidenceQuery query)
    {
        var key = new FinalCandidateKey(query.StreamEpoch, query.CandidateId, query.Purpose);
        if (!_finalizedKeys.Add(key))
            return;

        _finalizedOrder.Enqueue(key);
        if (_finalizedOrder.Count > MaxTrackedCandidates)
            _finalizedKeys.Remove(_finalizedOrder.Dequeue());
        Interlocked.Increment(ref _finalCandidates);
    }

    private double Milliseconds(long ticks) => _timeProvider.TimestampFrequency > 0 ? ticks * 1000d / _timeProvider.TimestampFrequency : 0d;

    private readonly record struct CandidateObservation(long Started)
    {
        public long UpdatedAt { get; init; } = Started;
        public SpeakerVerificationStatus Status { get; init; }
        public SpeakerVerificationReason Reason { get; init; }
        public bool Final { get; init; }
        public long CollectingTicks { get; init; }
        public long EvidenceWaitTicks { get; init; }
        public long InferenceWaitTicks { get; init; }
        public long PendingWindowStart { get; init; } = -1;
        public long PendingWindowEnd { get; init; } = -1;

        public CandidateObservation Observe(in SpeakerVerificationResult result, long now)
        {
            long elapsed = now - UpdatedAt;
            return this with
            {
                UpdatedAt = now,
                Status = result.Status,
                Reason = result.Reason,
                Final = result.IsFinal,
                CollectingTicks = CollectingTicks + (Reason == SpeakerVerificationReason.CollectingCandidate ? elapsed : 0),
                EvidenceWaitTicks = EvidenceWaitTicks + (Reason == SpeakerVerificationReason.WaitingForEvidence ? elapsed : 0),
                InferenceWaitTicks = InferenceWaitTicks + (Reason == SpeakerVerificationReason.WaitingForInference ? elapsed : 0),
                PendingWindowStart = result.PendingWindowStartSample,
                PendingWindowEnd = result.PendingWindowEndSampleExclusive,
            };
        }
    }
}