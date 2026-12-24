using VoiceBox.Assistant.Modules.Speaker.Models;
using Microsoft.Extensions.Logging;
using System.Diagnostics;

namespace VoiceBox.Assistant.Modules.Speaker.Diagnostics;

/// <summary>
/// Lock-free counters for the identity data plane. The snapshot is intentionally owned by the
/// Assistant and contains no provider objects or audio buffers. It is used by diagnostics and
/// tests to distinguish acoustic rejection from timeline, capacity, and scheduling failures.
/// </summary>
internal sealed class SpeakerVerificationDiagnostics
{
    private const int MaxTrackedCandidates = 256;

    private readonly record struct FinalCandidateKey(long StreamEpoch, SpeakerCandidateId CandidateId, SpeakerVerificationPurpose Purpose);

    private readonly ILogger _logger;
    private readonly object _candidateLock = new();
    private readonly Dictionary<SpeakerCandidateId, CandidateObservation> _candidates = [];
    private readonly HashSet<FinalCandidateKey> _finalizedKeys = [];
    private readonly Queue<FinalCandidateKey> _finalizedOrder = [];
    private long _asNormShadowCandidates;
    private long _asNormShadowWouldMatch;
    private long _asNormShadowAgreeWithCosine;
    private long _asNormShadowMatchCosineReject;
    private long _asNormShadowRejectCosineMatch;
    private SpeakerAsNormShadowSummary _lastShadowSummary;
    private long _lastSummary;
    private long _queueWaitTicks;
    private long _queueWaitCount;
    private long _missingSamples;
    private long _qualityRejected;
    private long _finalCandidates;
    private long _queries;
    private long _matches;
    private long _pending;
    private long _mismatches;
    private long _insufficientEvidence;
    private long _unavailable;
    private long _cacheHits;
    private long _cacheMisses;
    private long _inferenceScheduled;
    private long _prefetchScheduled;
    private long _prefetchRejected;
    private long _inferenceOverload;
    private long _inferenceCompleted;
    private long _inferenceLatencyTicks;
    private long _inferenceLatencyMaxTicks;
    private long _timelineGaps;
    private long _audioExpired;
    private long _invalidFrames;
    private long _appendedFrames;
    private long _maxQueueDepth;

    public SpeakerVerificationDiagnostics(ILogger logger) => _logger = logger;

    public SpeakerAsNormShadowSummary LastShadowSummary
    {
        get { lock (_candidateLock) return _lastShadowSummary; }
    }

    public void ObserveDecision(in SpeakerEvidenceQuery query, in SpeakerVerificationResult result, in SpeakerAsNormShadowSummary shadowAsNorm = default)
    {
        if (!_logger.IsEnabled(LogLevel.Debug))
        {
            if (result.IsFinal)
            {
                lock (_candidateLock)
                    RecordFinalCandidateOnceLocked(in query, in result, in shadowAsNorm);
            }
            return;
        }

        long now;
        CandidateObservation observation;
        bool changed;
        bool finalizedNow = false;
        lock (_candidateLock)
        {
            now = Stopwatch.GetTimestamp();
            bool exists = _candidates.TryGetValue(query.CandidateId, out CandidateObservation previous);
            if (exists && previous.Final)
                return;
            if (!exists && _candidates.Count >= MaxTrackedCandidates)
                _candidates.Remove(_candidates.MinBy(pair => pair.Value.Started).Key);
            changed = !exists || previous.Status != result.Status || previous.Reason != result.Reason ||
                previous.PendingWindowStart != result.PendingWindowStartSample ||
                previous.PendingWindowEnd != result.PendingWindowEndSampleExclusive;
            observation = (exists ? previous : new CandidateObservation(now)).Observe(in result, now);
            _candidates[query.CandidateId] = observation;
            if (result.IsFinal)
                finalizedNow = RecordFinalCandidateOnceLocked(in query, in result, in shadowAsNorm);
        }

        if (changed)
        {
            _logger.LogDebug(
                "Speaker candidate: purpose={Purpose}, candidate={CandidateId}, owner={OwnerTurnId}, epoch={Epoch}, " +
                "range=[{Start},{End}), status={Status}, reason={Reason}, observed={Observed}, matched={Matched}/{Required}, " +
                "invalid={Invalid}, missing={Missing}, score={Score:F4}, elapsedMs={ElapsedMs:F1}, collectingMs={CollectingMs:F1}, " +
                "evidenceWaitMs={EvidenceWaitMs:F1}, inferenceWaitMs={InferenceWaitMs:F1}, " +
                "firstInferenceReadyMs={FirstInferenceReadyMs:F1}, inferenceElapsedMs={InferenceElapsedMs:F1}, " +
                "requiredEnd={RequiredEnd}, pendingWindow=[{PendingStart},{PendingEnd}).",
                query.Purpose, query.CandidateId.Value, query.OwnerTurnId, query.StreamEpoch,
                query.CandidateStartSample, query.CandidateEndSampleExclusive, result.Status, result.Reason,
                result.ObservedWindows, result.MatchedWindows, result.RequiredMatches, result.InvalidWindows, result.MissingWindows,
                result.Score, Milliseconds(now - observation.Started), Milliseconds(observation.CollectingTicks),
                Milliseconds(observation.EvidenceWaitTicks), Milliseconds(observation.InferenceWaitTicks),
                observation.FirstInferenceReadyAt < 0 ? -1 : Milliseconds(observation.FirstInferenceReadyAt - observation.Started),
                observation.FirstInferenceReadyAt < 0 ? -1 : Milliseconds(now - observation.FirstInferenceReadyAt),
                result.RequiredEvidenceEndSampleExclusive, result.PendingWindowStartSample, result.PendingWindowEndSampleExclusive);
        }

        if (finalizedNow && shadowAsNorm.HasScore)
        {
            _logger.LogDebug(
                "Speaker AS-Norm shadow: purpose={Purpose}, candidate={CandidateId}, epoch={Epoch}, cohort={Cohort}, " +
                "cosineStatus={CosineStatus}, cosineScore={CosineScore:F4}, consensusZ={ConsensusZ:F3}, centroidZ={CentroidZ:F3}, " +
                "bestProtoZ={BestZ:F3}, top2Z={Top2Z:F3}, earlyCleared={EarlyCleared}, finalCleared={FinalCleared}, " +
                "echoBlocked={EchoBlocked}, shadowWouldMatch={ShadowWouldMatch}.",
                query.Purpose,
                query.CandidateId.Value,
                query.StreamEpoch,
                shadowAsNorm.CohortVersion,
                result.Status,
                result.Score,
                shadowAsNorm.BestConsensusZ,
                shadowAsNorm.BestCentroidZ,
                shadowAsNorm.BestPrototypeZ,
                shadowAsNorm.BestTop2Z,
                shadowAsNorm.EarlyWindowCleared,
                shadowAsNorm.FinalWindowCleared,
                shadowAsNorm.BlockedByEchoDominance,
                shadowAsNorm.WouldMatch);
        }

        long previousSummary = Volatile.Read(ref _lastSummary);
        if (Stopwatch.GetElapsedTime(previousSummary, now) >= TimeSpan.FromSeconds(1) &&
            Interlocked.CompareExchange(ref _lastSummary, now, previousSummary) == previousSummary)
        {
            LogSummary();
        }
    }

    public void Forget(SpeakerCandidateId id)
    {
        lock (_candidateLock)
            _candidates.Remove(id);
    }

    private bool RecordFinalCandidateOnceLocked(in SpeakerEvidenceQuery query, in SpeakerVerificationResult result, in SpeakerAsNormShadowSummary shadowAsNorm)
    {
        var key = new FinalCandidateKey(query.StreamEpoch, query.CandidateId, query.Purpose);
        if (!_finalizedKeys.Add(key))
            return false;

        _finalizedOrder.Enqueue(key);
        if (_finalizedOrder.Count > MaxTrackedCandidates)
            _finalizedKeys.Remove(_finalizedOrder.Dequeue());
        Interlocked.Increment(ref _finalCandidates);

        if (shadowAsNorm.HasScore)
        {
            _lastShadowSummary = shadowAsNorm;
            Interlocked.Increment(ref _asNormShadowCandidates);
            if (shadowAsNorm.WouldMatch)
                Interlocked.Increment(ref _asNormShadowWouldMatch);
            bool cosineMatched = result.Status == SpeakerVerificationStatus.Match;
            if (cosineMatched == shadowAsNorm.WouldMatch)
                Interlocked.Increment(ref _asNormShadowAgreeWithCosine);
            else if (shadowAsNorm.WouldMatch)
                Interlocked.Increment(ref _asNormShadowMatchCosineReject);
            else
                Interlocked.Increment(ref _asNormShadowRejectCosineMatch);
        }

        return true;
    }

    public void LogSummary()
    {
        if (_logger.IsEnabled(LogLevel.Trace))
            _logger.LogTrace("Speaker diagnostics: {Snapshot}", Snapshot());
    }

    public void RecordQueueWait(long ticks)
    {
        Interlocked.Add(ref _queueWaitTicks, ticks);
        Interlocked.Increment(ref _queueWaitCount);
    }

    public void RecordQualityRejected() => Interlocked.Increment(ref _qualityRejected);

    public void RecordQuery() => Interlocked.Increment(ref _queries);

    public void RecordResult(SpeakerVerificationStatus status, SpeakerVerificationReason reason)
    {
        switch (status)
        {
            case SpeakerVerificationStatus.Match:
                Interlocked.Increment(ref _matches);
                break;
            case SpeakerVerificationStatus.Pending:
                Interlocked.Increment(ref _pending);
                break;
            case SpeakerVerificationStatus.Mismatch:
                Interlocked.Increment(ref _mismatches);
                break;
            case SpeakerVerificationStatus.InsufficientEvidence:
                Interlocked.Increment(ref _insufficientEvidence);
                break;
            case SpeakerVerificationStatus.Unavailable:
                Interlocked.Increment(ref _unavailable);
                break;
        }

        switch (reason)
        {
            case SpeakerVerificationReason.AudioExpired:
                RecordAudioExpired();
                break;
        }
    }

    public void RecordCacheHit() => Interlocked.Increment(ref _cacheHits);

    public void RecordCacheMiss() => Interlocked.Increment(ref _cacheMisses);

    public void RecordInferenceScheduled(bool prefetch)
    {
        Interlocked.Increment(ref _inferenceScheduled);
        if (prefetch)
            Interlocked.Increment(ref _prefetchScheduled);
    }

    public void RecordPrefetchRejected() => Interlocked.Increment(ref _prefetchRejected);

    public void RecordInferenceOverload() => Interlocked.Increment(ref _inferenceOverload);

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

    public void RecordAudioExpired() => Interlocked.Increment(ref _audioExpired);

    public void RecordTimelineFailure(SpeakerTimelineFailure failure)
    {
        switch (failure)
        {
            case SpeakerTimelineFailure.AudioExpired:
                RecordAudioExpired();
                break;
        }
    }

    public void RecordInvalidFrame() => Interlocked.Increment(ref _invalidFrames);

    public void RecordAppendedFrame() => Interlocked.Increment(ref _appendedFrames);

    public void ObserveQueueDepth(int depth)
    {
        long value = Math.Max(0, depth);
        long observed;
        do
        {
            observed = Volatile.Read(ref _maxQueueDepth);
            if (value <= observed)
                return;
        }
        while (Interlocked.CompareExchange(ref _maxQueueDepth, value, observed) != observed);
    }

    public SpeakerVerificationDiagnosticsSnapshot Snapshot()
        => new(
            Queries: Volatile.Read(ref _queries),
            Matches: Volatile.Read(ref _matches),
            Pending: Volatile.Read(ref _pending),
            Mismatches: Volatile.Read(ref _mismatches),
            InsufficientEvidence: Volatile.Read(ref _insufficientEvidence),
            Unavailable: Volatile.Read(ref _unavailable),
            CacheHits: Volatile.Read(ref _cacheHits),
            CacheMisses: Volatile.Read(ref _cacheMisses),
            InferenceScheduled: Volatile.Read(ref _inferenceScheduled),
            PrefetchScheduled: Volatile.Read(ref _prefetchScheduled),
            PrefetchRejected: Volatile.Read(ref _prefetchRejected),
            InferenceOverload: Volatile.Read(ref _inferenceOverload),
            InferenceCompleted: Volatile.Read(ref _inferenceCompleted),
            InferenceLatencyTicks: Volatile.Read(ref _inferenceLatencyTicks),
            InferenceLatencyMaxTicks: Volatile.Read(ref _inferenceLatencyMaxTicks),
            TimelineGaps: Volatile.Read(ref _timelineGaps),
            AudioExpired: Volatile.Read(ref _audioExpired),
            InvalidFrames: Volatile.Read(ref _invalidFrames),
            AppendedFrames: Volatile.Read(ref _appendedFrames),
            MaxQueueDepth: Volatile.Read(ref _maxQueueDepth),
            QueueWaitMilliseconds: Volatile.Read(ref _queueWaitTicks) * 1000d / Stopwatch.Frequency / Math.Max(1, Volatile.Read(ref _queueWaitCount)),
            MissingSamples: Volatile.Read(ref _missingSamples),
            QualityRejected: Volatile.Read(ref _qualityRejected),
            FinalCandidates: Volatile.Read(ref _finalCandidates),
            AsNormShadowCandidates: Volatile.Read(ref _asNormShadowCandidates),
            AsNormShadowWouldMatch: Volatile.Read(ref _asNormShadowWouldMatch),
            AsNormShadowAgreeWithCosine: Volatile.Read(ref _asNormShadowAgreeWithCosine),
            AsNormShadowMatchCosineReject: Volatile.Read(ref _asNormShadowMatchCosineReject),
            AsNormShadowRejectCosineMatch: Volatile.Read(ref _asNormShadowRejectCosineMatch));

    private static double Milliseconds(long ticks) => ticks * 1000d / Stopwatch.Frequency;

    private readonly record struct CandidateObservation(long Started)
    {
        public long UpdatedAt { get; init; } = Started;
        public SpeakerVerificationStatus Status { get; init; }
        public SpeakerVerificationReason Reason { get; init; }
        public bool Final { get; init; }
        public long FirstInferenceReadyAt { get; init; } = -1;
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
                FirstInferenceReadyAt = FirstInferenceReadyAt < 0 && result.Reason == SpeakerVerificationReason.WaitingForInference
                    ? now : FirstInferenceReadyAt,
                CollectingTicks = CollectingTicks + (Reason == SpeakerVerificationReason.CollectingCandidate ? elapsed : 0),
                EvidenceWaitTicks = EvidenceWaitTicks + (Reason == SpeakerVerificationReason.WaitingForEvidence ? elapsed : 0),
                InferenceWaitTicks = InferenceWaitTicks + (Reason == SpeakerVerificationReason.WaitingForInference ? elapsed : 0),
                PendingWindowStart = result.PendingWindowStartSample,
                PendingWindowEnd = result.PendingWindowEndSampleExclusive,
            };
        }
    }
}
