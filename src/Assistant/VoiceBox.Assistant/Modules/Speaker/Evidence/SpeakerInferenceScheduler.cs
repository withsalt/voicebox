using Microsoft.Extensions.Logging;
using System.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Enrollment;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Single provider worker fed by a bounded priority queue. Supports raw hop windows, speech/near-end
/// compacted growing segments, and lowest-priority background TTS competitor learning from pure
/// render audio. Formal candidates always preempt prefetch and competitor jobs.
/// </summary>
internal sealed class SpeakerInferenceScheduler : IDisposable
{
    private readonly ISpeakerService _speaker;
    private readonly SpeakerAudioTimelineBuffer _timeline;
    private readonly SpeakerEvidenceCache _cache;
    private readonly SpeakerWindowQualityEvaluator _quality;
    private readonly SpeakerVerificationPolicy _policy;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SpeakerCohort? _cohort;
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerBankCohortStats> _bankCohortStats;
    private readonly ILogger _logger;
    private readonly int _capacity;
    private readonly object _lock = new();
    private readonly SortedSet<QueuedJob> _queue = new(QueuedJobComparer.Instance);
    private readonly SemaphoreSlim _available = new(0, 1);
    private readonly IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> _banks;
    private readonly SpeakerVerificationDiagnostics? _diagnostics;
    private CancellationTokenSource? _stopSource;
    private Task? _worker;
    private long _sequence;
    private bool _started;
    private bool _stopping;
    private long _overloadCount;
    private readonly Dictionary<SpeakerCandidateId, (long Epoch, long Start, long End, SpeakerInferenceMode Mode)> _candidateWindows = [];
    private readonly int _prefetchCapacity;
    private int _queuedPrefetchCount;
    private bool _competitorQueued;

    public SpeakerInferenceScheduler(
        ISpeakerService speaker,
        SpeakerAudioTimelineBuffer timeline,
        SpeakerEvidenceCache cache,
        SpeakerWindowQualityEvaluator quality,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> banks,
        SpeakerVerificationPolicy policy,
        SpeakerCompetitorBank competitors,
        SpeakerCohort? cohort,
        IReadOnlyDictionary<SpeakerPurposeBank, SpeakerBankCohortStats> bankCohortStats,
        int capacity,
        ILogger logger,
        SpeakerVerificationDiagnostics? diagnostics = null)
    {
        _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
        _timeline = timeline ?? throw new ArgumentNullException(nameof(timeline));
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        _quality = quality ?? throw new ArgumentNullException(nameof(quality));
        _banks = banks ?? throw new ArgumentNullException(nameof(banks));
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        _competitors = competitors ?? throw new ArgumentNullException(nameof(competitors));
        _cohort = cohort;
        _bankCohortStats = bankCohortStats ?? throw new ArgumentNullException(nameof(bankCohortStats));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _diagnostics = diagnostics;
        if (capacity <= 0)
            throw new ArgumentOutOfRangeException(nameof(capacity));
        _capacity = capacity;
        _prefetchCapacity = capacity == 1 ? 1 : Math.Min(capacity - Math.Min(2, capacity - 1), Math.Max(1, capacity * 3 / 5));
    }

    public long OverloadCount => Volatile.Read(ref _overloadCount);

    public int QueueDepth
    {
        get { lock (_lock) return _queue.Count; }
    }

    public bool IsStarted
    {
        get { lock (_lock) return _started && !_stopping; }
    }

    public void Start()
    {
        lock (_lock)
        {
            if (_started)
                throw new InvalidOperationException("Speaker inference scheduler has already started.");
            _started = true;
            _stopping = false;
            _candidateWindows.Clear();
            _queuedPrefetchCount = 0;
            _competitorQueued = false;
            _stopSource = new CancellationTokenSource();
            CancellationToken token = _stopSource.Token;
            _worker = Task.Factory.StartNew(
                () => WorkerLoop(token),
                CancellationToken.None,
                TaskCreationOptions.LongRunning,
                TaskScheduler.Default);
        }
    }

    /// <summary>Schedules a lowest-priority background job to extract a pure TTS competitor prototype.</summary>
    public bool TryScheduleCompetitor(long streamEpoch, float[] renderAudio)
    {
        if (renderAudio is null || renderAudio.Length == 0)
            return false;

        lock (_lock)
        {
            if (!_started || _stopping || _competitorQueued)
                return false;
            if (_queuedPrefetchCount >= _prefetchCapacity || _queue.Count >= _prefetchCapacity)
                return false;

            var job = new SpeakerInferenceJob(
                streamEpoch,
                StartSample: 0,
                EndSampleExclusive: renderAudio.Length,
                SpeakerInferencePriority.CompetitorLearning,
                default,
                IsPrefetch: true,
                Mode: SpeakerInferenceMode.CompetitorRender,
                ExternalAudio: renderAudio);
            _queue.Add(new QueuedJob(job, ++_sequence, Stopwatch.GetTimestamp()));
            _queuedPrefetchCount++;
            _competitorQueued = true;
            _diagnostics?.ObserveQueueDepth(_queue.Count);
        }

        try { _available.Release(); } catch (SemaphoreFullException) { }
        return true;
    }

    public SpeakerScheduleReceipt TrySchedule(in SpeakerInferenceJob job)
    {
        var requestedRange = new SpeakerSampleRange(job.StartSample, job.EndSampleExclusive);
        lock (_lock)
        {
            if (!_started || _stopping)
                return SpeakerScheduleReceipt.Stopped;

            var key = (job.StreamEpoch, job.StartSample, job.EndSampleExclusive, job.Mode);
            if (!job.IsPrefetch && !job.CandidateId.IsNone && _candidateWindows.TryGetValue(job.CandidateId, out var current) && current != key)
            {
                if (_cache.IsInFlight(current.Epoch, current.Start, current.End, current.Mode))
                    return SpeakerScheduleReceipt.CandidateBusy(new SpeakerSampleRange(current.Start, current.End));
                _candidateWindows.Remove(job.CandidateId);
            }

            if (!_cache.TryReserve(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, job.Mode))
            {
                if (!job.IsPrefetch)
                {
                    QueuedJob? found = null;
                    foreach (QueuedJob queued in _queue)
                    {
                        if ((queued.Job.StreamEpoch, queued.Job.StartSample, queued.Job.EndSampleExclusive, queued.Job.Mode) == key)
                        {
                            found = queued;
                            break;
                        }
                    }
                    if (found is { } existing && existing.Job.Priority < job.Priority)
                    {
                        _queue.Remove(existing);
                        if (existing.Job.IsPrefetch)
                            _queuedPrefetchCount--;
                        _queue.Add(existing with { Job = job });
                    }
                }

                bool inFlight = _cache.IsInFlight(key.StreamEpoch, key.StartSample, key.EndSampleExclusive, key.Mode);
                if (!job.IsPrefetch && !job.CandidateId.IsNone && inFlight)
                    TrackCandidateWindow(job.CandidateId, key);

                return inFlight ? SpeakerScheduleReceipt.AlreadyInFlight(requestedRange) : SpeakerScheduleReceipt.AlreadyPublished;
            }

            if (job.IsPrefetch && (_queuedPrefetchCount >= _prefetchCapacity || _queue.Count >= _prefetchCapacity))
            {
                _cache.Release(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, notify: false, mode: job.Mode);
                _diagnostics?.RecordPrefetchRejected();
                return SpeakerScheduleReceipt.PrefetchRejected;
            }
            if (_queue.Count >= _capacity && !TryEvictQueuedPrefetch(in job))
            {
                _cache.Release(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, notify: false, mode: job.Mode);
                Interlocked.Increment(ref _overloadCount);
                _diagnostics?.RecordInferenceOverload();
                return SpeakerScheduleReceipt.Overloaded;
            }

            _queue.Add(new QueuedJob(job, ++_sequence, Stopwatch.GetTimestamp()));
            if (job.IsPrefetch)
                _queuedPrefetchCount++;
            else if (!job.CandidateId.IsNone)
                TrackCandidateWindow(job.CandidateId, key);
            _diagnostics?.ObserveQueueDepth(_queue.Count);
            _diagnostics?.RecordInferenceScheduled(job.IsPrefetch);
        }

        try { _available.Release(); } catch (SemaphoreFullException) { }
        return SpeakerScheduleReceipt.Queued(requestedRange);
    }

    private void TrackCandidateWindow(SpeakerCandidateId candidateId, (long Epoch, long Start, long End, SpeakerInferenceMode Mode) window)
    {
        if (_candidateWindows.TryGetValue(candidateId, out var previous) && previous == window)
            return;

        _candidateWindows[candidateId] = window;
        _cache.Pulse();
    }

    public bool TryGetPendingWindow(SpeakerCandidateId candidateId, out SpeakerSampleRange window)
    {
        lock (_lock)
        {
            if (_candidateWindows.TryGetValue(candidateId, out var current) && _cache.IsInFlight(current.Epoch, current.Start, current.End, current.Mode))
            {
                window = new SpeakerSampleRange(current.Start, current.End);
                return true;
            }
        }

        window = SpeakerSampleRange.Empty;
        return false;
    }

    private bool TryEvictQueuedPrefetch(in SpeakerInferenceJob incoming)
    {
        QueuedJob? evicted = null;
        foreach (QueuedJob queued in _queue)
        {
            if (queued.Job.IsPrefetch && queued.Job.Priority < incoming.Priority)
            {
                evicted = queued;
                break;
            }
        }

        if (evicted is not { } prefetch)
            return false;

        _queue.Remove(prefetch);
        _queuedPrefetchCount--;
        if (prefetch.Job.Mode == SpeakerInferenceMode.CompetitorRender)
            _competitorQueued = false;
        else
            _cache.Release(prefetch.Job.StreamEpoch, prefetch.Job.StartSample, prefetch.Job.EndSampleExclusive, mode: prefetch.Job.Mode);
        return true;
    }

    public int Cancel(SpeakerCandidateId candidateId)
    {
        if (candidateId.IsNone)
            return 0;

        List<QueuedJob>? removed = null;
        lock (_lock)
        {
            _candidateWindows.Remove(candidateId);
            foreach (QueuedJob queued in _queue)
            {
                if (queued.Job.CandidateId == candidateId && !queued.Job.IsPrefetch &&
                    !_candidateWindows.Values.Contains((queued.Job.StreamEpoch, queued.Job.StartSample, queued.Job.EndSampleExclusive, queued.Job.Mode)))
                {
                    (removed ??= []).Add(queued);
                }
            }
            if (removed is null)
                return 0;
            foreach (QueuedJob queued in removed)
                _queue.Remove(queued);
            _queuedPrefetchCount -= removed.Count(static value => value.Job.IsPrefetch);
        }

        foreach (QueuedJob queued in removed)
            _cache.Release(queued.Job.StreamEpoch, queued.Job.StartSample, queued.Job.EndSampleExclusive, mode: queued.Job.Mode);
        return removed.Count;
    }

    public async Task StopAsync()
    {
        Task? worker;
        CancellationTokenSource? stop;
        QueuedJob[] pending;
        lock (_lock)
        {
            if (!_started)
                return;
            _stopping = true;
            worker = _worker;
            stop = _stopSource;
            pending = _queue.ToArray();
            _queue.Clear();
            _queuedPrefetchCount = 0;
            _competitorQueued = false;
        }

        foreach (QueuedJob queued in pending)
        {
            if (queued.Job.Mode != SpeakerInferenceMode.CompetitorRender)
                _cache.Release(queued.Job.StreamEpoch, queued.Job.StartSample, queued.Job.EndSampleExclusive, mode: queued.Job.Mode);
        }

        try { stop?.Cancel(); }
        catch (ObjectDisposedException) { }
        if (worker is not null)
        {
            try { await worker.ConfigureAwait(false); }
            catch (OperationCanceledException) { }
        }

        lock (_lock)
        {
            _worker = null;
            _stopSource?.Dispose();
            _stopSource = null;
            _started = false;
            _stopping = false;
            _candidateWindows.Clear();
            _queuedPrefetchCount = 0;
            _competitorQueued = false;
        }
    }

    public void Dispose()
    {
        try { StopAsync().GetAwaiter().GetResult(); }
        catch { }
        _available.Dispose();
    }

    private void WorkerLoop(CancellationToken cancellationToken)
    {
        float[] window = new float[Math.Max(_timeline.Capacity, _policy.Scoring.MaxEvaluationWindowSamples)];
        while (!cancellationToken.IsCancellationRequested)
        {
            QueuedJob? next = null;
            int queueDepth = 0;
            lock (_lock)
            {
                if (_stopping)
                    return;
                if (_queue.Count > 0)
                {
                    next = _queue.Max;
                    _queue.Remove(next.Value);
                    if (next.Value.Job.IsPrefetch)
                        _queuedPrefetchCount--;
                    if (next.Value.Job.Mode == SpeakerInferenceMode.CompetitorRender)
                        _competitorQueued = false;
                    queueDepth = _queue.Count;
                }
            }
            if (next is not { } queued)
            {
                try { _available.Wait(cancellationToken); }
                catch (OperationCanceledException) { return; }
                continue;
            }

            if (queued.Job.Mode == SpeakerInferenceMode.CompetitorRender)
            {
                RunCompetitorJob(queued.Job);
                continue;
            }

            long dequeuedAt = Stopwatch.GetTimestamp();
            double queueWaitMs = Stopwatch.GetElapsedTime(queued.EnqueuedAt, dequeuedAt).TotalMilliseconds;
            _diagnostics?.RecordQueueWait(dequeuedAt - queued.EnqueuedAt);
            long started = Stopwatch.GetTimestamp();
            long completedAt;
            long embeddingTicks;
            SpeakerWindowEvidence evidence;
            try
            {
                evidence = RunJobCore(queued.Job, window, out embeddingTicks);
                _cache.Store(evidence);
            }
            finally
            {
                completedAt = Stopwatch.GetTimestamp();
                _diagnostics?.RecordInferenceCompleted(completedAt - started);
                lock (_lock)
                {
                    var key = (queued.Job.StreamEpoch, queued.Job.StartSample, queued.Job.EndSampleExclusive, queued.Job.Mode);
                    foreach (SpeakerCandidateId candidate in _candidateWindows.Where(pair => pair.Value == key).Select(pair => pair.Key).ToArray())
                        _candidateWindows.Remove(candidate);
                }
                _cache.Pulse();
            }

            LogCompletedJob(queued, evidence, queueDepth, queueWaitMs, embeddingTicks, started, completedAt);
        }
    }

    private void RunCompetitorJob(in SpeakerInferenceJob job)
    {
        if (job.ExternalAudio is not { Length: > 0 } audio)
            return;

        try
        {
            SpeakerWindowQuality quality = _quality.Evaluate(audio);
            if (!quality.AllFinite || quality.Rms < _policy.Scoring.RenderActiveRms)
                return;

            float[] embedding = _speaker.ExtractEmbedding(audio);
            if (embedding is null || embedding.Length != _speaker.EmbeddingSize || !SpeakerEmbeddingMath.IsFiniteNonZero(embedding))
                return;
            if (_competitors.ObservePrototype(embedding))
                _cache.Pulse();
        }
        catch (Exception ex)
        {
            _logger.LogDebug(ex, "TTS competitor embedding extraction failed on epoch={Epoch}.", job.StreamEpoch);
        }
    }

    private SpeakerWindowEvidence RunJobCore(in SpeakerInferenceJob job, float[] scratch, out long embeddingTicks)
    {
        embeddingTicks = 0;
        if (job.Mode is SpeakerInferenceMode.CompactedClean or SpeakerInferenceMode.CompactedNearEnd)
            return RunCompactedJob(in job, scratch, out embeddingTicks);

        int length = checked((int)(job.EndSampleExclusive - job.StartSample));
        if (length <= 0 || length > scratch.Length)
            return Failed(job, SpeakerVerificationReason.CandidateRangeInvalid);

        Span<float> audio = scratch.AsSpan(0, length);
        if (!_timeline.TrySnapshot(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, audio, out SpeakerTimelineFailure failure))
        {
            _diagnostics?.RecordTimelineFailure(failure);
            return Failed(job, MapTimelineFailure(failure));
        }

        SpeakerWindowQuality quality = _quality.Evaluate(audio);
        SpeakerVerificationReason ineligibilityReason = _quality.ClassifyIneligibility(in quality);
        if (ineligibilityReason != SpeakerVerificationReason.None)
        {
            _diagnostics?.RecordQualityRejected();
            return new SpeakerWindowEvidence(
                job.StreamEpoch,
                job.StartSample,
                job.EndSampleExclusive,
                SpeakerWindowEvidenceKind.Ineligible,
                ineligibilityReason,
                quality,
                job.Mode);
        }

        SpeakerCompactedAudioStats stats = _timeline.MeasureWindowStats(
            job.StreamEpoch,
            job.StartSample,
            job.EndSampleExclusive,
            _policy.Scoring.RenderActiveRms,
            in quality);
        return ExtractAndScore(in job, audio, in quality, in stats, out embeddingTicks);
    }

    private SpeakerWindowEvidence RunCompactedJob(in SpeakerInferenceJob job, float[] scratch, out long embeddingTicks)
    {
        embeddingTicks = 0;
        int maxSamples = Math.Min(_policy.Scoring.MaxEvaluationWindowSamples, scratch.Length);
        bool useNearEndMask = job.Mode == SpeakerInferenceMode.CompactedNearEnd;
        if (!_timeline.TryCompactSpeech(
            job.StreamEpoch,
            job.StartSample,
            job.EndSampleExclusive,
            _policy.MinFrameRms,
            useNearEndMask,
            _policy.Scoring.NearEndMaskMinProbability,
            _policy.Scoring.RenderActiveRms,
            maxSamples,
            scratch,
            out SpeakerCompactedAudioStats stats,
            out SpeakerTimelineFailure failure))
        {
            _diagnostics?.RecordTimelineFailure(failure);
            return Failed(job, MapTimelineFailure(failure));
        }

        int minSamples = Math.Max(400, Math.Min(_policy.Scoring.MinCompactedSpeechSamples, _policy.WindowSamples));
        if (stats.CompactedSamples < minSamples)
        {
            _diagnostics?.RecordQualityRejected();
            return new SpeakerWindowEvidence(
                job.StreamEpoch,
                job.StartSample,
                job.EndSampleExclusive,
                SpeakerWindowEvidenceKind.Ineligible,
                SpeakerVerificationReason.InsufficientSpeech,
                stats.Quality,
                job.Mode,
                compactedStats: stats);
        }

        SpeakerWindowQuality quality = stats.Quality;
        SpeakerVerificationReason ineligibilityReason = _quality.ClassifyIneligibility(in quality);
        if (ineligibilityReason != SpeakerVerificationReason.None)
        {
            _diagnostics?.RecordQualityRejected();
            return new SpeakerWindowEvidence(
                job.StreamEpoch,
                job.StartSample,
                job.EndSampleExclusive,
                SpeakerWindowEvidenceKind.Ineligible,
                ineligibilityReason,
                quality,
                job.Mode,
                compactedStats: stats);
        }

        return ExtractAndScore(in job, scratch.AsSpan(0, stats.CompactedSamples), in quality, in stats, out embeddingTicks);
    }

    private SpeakerWindowEvidence ExtractAndScore(
        in SpeakerInferenceJob job,
        ReadOnlySpan<float> audio,
        in SpeakerWindowQuality quality,
        in SpeakerCompactedAudioStats stats,
        out long embeddingTicks)
    {
        embeddingTicks = 0;
        float[] embedding;
        long embeddingStarted = Stopwatch.GetTimestamp();
        try
        {
            embedding = _speaker.ExtractEmbedding(audio);
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Speaker embedding extraction failed for window [{Start},{End}) mode={Mode}.", job.StartSample, job.EndSampleExclusive, job.Mode);
            return Failed(job, SpeakerVerificationReason.ProviderError, quality, stats);
        }
        finally
        {
            embeddingTicks = Stopwatch.GetTimestamp() - embeddingStarted;
        }

        if (embedding is null || embedding.Length != _speaker.EmbeddingSize || !SpeakerEmbeddingMath.TryNormalizeInPlace(embedding))
            return Failed(job, SpeakerVerificationReason.InvalidEmbedding, quality, stats);

        SpeakerCompetitorSnapshot competitors = _competitors.Snapshot;
        var evidence = new SpeakerWindowEvidence(
            job.StreamEpoch,
            job.StartSample,
            job.EndSampleExclusive,
            SpeakerWindowEvidenceKind.Scored,
            SpeakerVerificationReason.None,
            quality,
            job.Mode,
            embedding,
            stats,
            competitors.Generation);
        try
        {
            float speechSeconds = stats.CompactedSamples > 0 ? stats.CompactedSamples / (float)_policy.SampleRate : audio.Length / (float)_policy.SampleRate;
            foreach ((SpeakerPurposeBank kind, SpeakerPrototypeBank bank) in _banks)
            {
                if (!bank.IsUsable)
                    continue;
                SpeakerPurposePolicy purposePolicy = ResolvePolicyForBank(kind);
                _bankCohortStats.TryGetValue(kind, out SpeakerBankCohortStats cohortStats);
                bool doubleTalkContext = kind == SpeakerPurposeBank.DoubleTalkNearEnd || stats.RenderActiveRatio > 0.1f;
                SpeakerWindowScore score = SpeakerScoringBackend.Score(
                    embedding,
                    bank,
                    purposePolicy.Threshold,
                    purposePolicy.IndeterminateScoreMargin,
                    _policy.Scoring,
                    competitors,
                    _cohort,
                    in cohortStats,
                    speechSeconds,
                    stats.MeanNearEndProbability,
                    doubleTalkContext);
                evidence.SetScore(kind, score);
            }
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "Speaker bank comparison failed for window [{Start},{End}) mode={Mode}.", job.StartSample, job.EndSampleExclusive, job.Mode);
            return Failed(job, SpeakerVerificationReason.ProviderError, quality, stats);
        }

        return evidence;
    }

    private SpeakerPurposePolicy ResolvePolicyForBank(SpeakerPurposeBank bank)
        => bank == SpeakerPurposeBank.DoubleTalkNearEnd
            ? _policy.Get(SpeakerVerificationPurpose.BargeInCommand)
            : _policy.Get(SpeakerVerificationPurpose.Wakeup).Enabled
                ? _policy.Get(SpeakerVerificationPurpose.Wakeup)
                : _policy.Get(SpeakerVerificationPurpose.SingleTalk);

    private void LogCompletedJob(
        in QueuedJob queued,
        SpeakerWindowEvidence evidence,
        int queueDepth,
        double queueWaitMs,
        long embeddingTicks,
        long started,
        long completedAt)
    {
        if (!_logger.IsEnabled(LogLevel.Debug))
            return;

        if (!queued.Job.IsPrefetch)
        {
            if (evidence.Kind == SpeakerWindowEvidenceKind.Ineligible)
            {
                _logger.LogDebug(
                    "Speaker inference completed: candidate={CandidateId}, epoch={Epoch}, range=[{Start},{End}), mode={Mode}, kind={Kind}, " +
                    "reason={Reason}, rms={Rms:F4}, speechRatio={SpeechRatio:F2}, clip={ClippingRatio:F4}, dc={DcOffset:F4}, " +
                    "queueDepth={QueueDepth}, queueWaitMs={QueueWaitMs:F1}, embeddingMs={EmbeddingMs:F1}, jobMs={JobMs:F1}, totalMs={TotalMs:F1}.",
                    queued.Job.CandidateId.Value,
                    queued.Job.StreamEpoch,
                    queued.Job.StartSample,
                    queued.Job.EndSampleExclusive,
                    queued.Job.Mode,
                    evidence.Kind,
                    evidence.Reason,
                    evidence.Quality.Rms,
                    evidence.Quality.SpeechRatio,
                    evidence.Quality.ClippingRatio,
                    evidence.Quality.DcOffset,
                    queueDepth,
                    queueWaitMs,
                    embeddingTicks * 1000d / Stopwatch.Frequency,
                    Stopwatch.GetElapsedTime(started, completedAt).TotalMilliseconds,
                    Stopwatch.GetElapsedTime(queued.EnqueuedAt, completedAt).TotalMilliseconds);
            }
            else
            {
                _logger.LogDebug(
                    "Speaker inference completed: candidate={CandidateId}, epoch={Epoch}, range=[{Start},{End}), mode={Mode}, kind={Kind}, " +
                    "compactedSamples={CompactedSamples}, echoMasked={EchoMasked}, queueDepth={QueueDepth}, queueWaitMs={QueueWaitMs:F1}, " +
                    "embeddingMs={EmbeddingMs:F1}, jobMs={JobMs:F1}, totalMs={TotalMs:F1}.",
                    queued.Job.CandidateId.Value,
                    queued.Job.StreamEpoch,
                    queued.Job.StartSample,
                    queued.Job.EndSampleExclusive,
                    queued.Job.Mode,
                    evidence.Kind,
                    evidence.CompactedStats.CompactedSamples,
                    evidence.CompactedStats.EchoMaskedSamples,
                    queueDepth,
                    queueWaitMs,
                    embeddingTicks * 1000d / Stopwatch.Frequency,
                    Stopwatch.GetElapsedTime(started, completedAt).TotalMilliseconds,
                    Stopwatch.GetElapsedTime(queued.EnqueuedAt, completedAt).TotalMilliseconds);
            }
        }
        else if (evidence.Kind == SpeakerWindowEvidenceKind.Ineligible &&
            evidence.Reason is SpeakerVerificationReason.Clipping or SpeakerVerificationReason.DcOffset or SpeakerVerificationReason.InvalidEmbedding)
        {
            _logger.LogDebug(
                "Speaker prefetch window rejected: epoch={Epoch}, range=[{Start},{End}), reason={Reason}, " +
                "rms={Rms:F4}, speechRatio={SpeechRatio:F2}, clip={ClippingRatio:F4}, dc={DcOffset:F4}.",
                queued.Job.StreamEpoch,
                queued.Job.StartSample,
                queued.Job.EndSampleExclusive,
                evidence.Reason,
                evidence.Quality.Rms,
                evidence.Quality.SpeechRatio,
                evidence.Quality.ClippingRatio,
                evidence.Quality.DcOffset);
        }
    }

    private static SpeakerWindowEvidence Failed(
        in SpeakerInferenceJob job,
        SpeakerVerificationReason reason,
        SpeakerWindowQuality quality = default,
        SpeakerCompactedAudioStats stats = default)
        => new(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, SpeakerWindowEvidenceKind.Failed, reason, quality, job.Mode, compactedStats: stats);

    internal static SpeakerVerificationReason MapTimelineFailure(SpeakerTimelineFailure failure)
        => failure switch
        {
            SpeakerTimelineFailure.StreamEpochMismatch => SpeakerVerificationReason.StreamEpochMismatch,
            SpeakerTimelineFailure.TimelineGap => SpeakerVerificationReason.TimelineGap,
            SpeakerTimelineFailure.AudioExpired => SpeakerVerificationReason.AudioExpired,
            SpeakerTimelineFailure.NotYetAvailable => SpeakerVerificationReason.WaitingForEvidence,
            SpeakerTimelineFailure.NoStream => SpeakerVerificationReason.NotReady,
            _ => SpeakerVerificationReason.CandidateRangeInvalid,
        };

    private readonly record struct QueuedJob(SpeakerInferenceJob Job, long Sequence, long EnqueuedAt);

    private sealed class QueuedJobComparer : IComparer<QueuedJob>
    {
        public static QueuedJobComparer Instance { get; } = new();

        public int Compare(QueuedJob x, QueuedJob y)
        {
            int priority = ((int)x.Job.Priority).CompareTo((int)y.Job.Priority);
            if (priority != 0)
                return priority;
            return y.Sequence.CompareTo(x.Sequence);
        }
    }
}
