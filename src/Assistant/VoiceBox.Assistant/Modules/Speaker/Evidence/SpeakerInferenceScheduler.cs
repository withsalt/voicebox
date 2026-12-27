using System.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Bounded priority queue and single long-running worker coordinator for speaker inference jobs.
/// Owns dedup/priority upgrade, prefetch eviction, per-candidate active window tracking, and
/// lifecycle; delegates job execution to <see cref="SpeakerInferenceExecutor"/>.
/// </summary>
internal sealed class SpeakerInferenceScheduler : IDisposable
{
    private readonly SpeakerInferenceExecutor _executor;
    private readonly SpeakerEvidenceCache _cache;
    private readonly int _scratchLength;
    private readonly int _capacity;
    private readonly int _prefetchCapacity;
    private readonly SpeakerVerificationDiagnostics? _diagnostics;
    private readonly object _lock = new();
    private readonly SortedSet<QueuedJob> _queue = new(QueuedJobComparer.Instance);
    private readonly SemaphoreSlim _available = new(0, 1);
    private readonly Dictionary<SpeakerCandidateId, (long Epoch, long Start, long End, SpeakerInferenceMode Mode)> _candidateWindows = [];
    private readonly List<SpeakerCandidateId> _candidateRemovalScratch = [];
    private CancellationTokenSource? _stopSource;
    private Task? _worker;
    private long _sequence;
    private bool _started;
    private bool _stopping;
    private int _isRunning;
    private int _signalPending;
    private bool _disposed;
    private long _overloadCount;
    private int _queuedPrefetchCount;
    private bool _competitorQueued;
    private bool _echoCompetitorQueued;
    private int _executingJob;

    public SpeakerInferenceScheduler(
        SpeakerInferenceExecutor executor,
        SpeakerEvidenceCache cache,
        int scratchLength,
        int capacity,
        SpeakerVerificationDiagnostics? diagnostics = null)
    {
        _executor = executor ?? throw new ArgumentNullException(nameof(executor));
        _cache = cache ?? throw new ArgumentNullException(nameof(cache));
        if (scratchLength <= 0)
            throw new ArgumentOutOfRangeException(nameof(scratchLength));
        if (capacity <= 0)
            throw new ArgumentOutOfRangeException(nameof(capacity));

        _scratchLength = scratchLength;
        _capacity = capacity;
        _prefetchCapacity = capacity == 1 ? 1 : Math.Min(capacity - Math.Min(2, capacity - 1), Math.Max(1, capacity * 3 / 5));
        _diagnostics = diagnostics;
    }

    public long OverloadCount => Volatile.Read(ref _overloadCount);

    public int QueueDepth
    {
        get { lock (_lock) return _queue.Count; }
    }

    public bool IsStarted => Volatile.Read(ref _isRunning) != 0;

    internal bool IsIdle
    {
        get
        {
            lock (_lock)
                return _queue.Count == 0 && Volatile.Read(ref _executingJob) == 0;
        }
    }

    public void Start()
    {
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_started)
                throw new InvalidOperationException("Speaker inference scheduler has already started.");

            _started = true;
            _stopping = false;
            Volatile.Write(ref _isRunning, 1);
            Volatile.Write(ref _signalPending, _available.CurrentCount > 0 ? 1 : 0);
            _candidateWindows.Clear();
            _queuedPrefetchCount = 0;
            _competitorQueued = false;
            _echoCompetitorQueued = false;
            _executor.ResetFeatureState();
            _stopSource = new CancellationTokenSource();
            CancellationToken token = _stopSource.Token;
            _worker = Task.Factory.StartNew(() => WorkerLoop(token), CancellationToken.None, TaskCreationOptions.LongRunning, TaskScheduler.Default);
        }
    }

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

        SignalWorker();
        return true;
    }

    public bool TryScheduleEchoCompetitor(long streamEpoch, long startSample, long endSampleExclusive)
    {
        if (streamEpoch <= 0 || endSampleExclusive <= startSample)
            return false;

        lock (_lock)
        {
            if (!_started || _stopping || _echoCompetitorQueued)
                return false;
            if (_queuedPrefetchCount >= _prefetchCapacity || _queue.Count >= _prefetchCapacity)
                return false;

            var job = new SpeakerInferenceJob(
                streamEpoch,
                startSample,
                endSampleExclusive,
                SpeakerInferencePriority.CompetitorLearning,
                default,
                IsPrefetch: true,
                Mode: SpeakerInferenceMode.CompetitorEcho);
            _queue.Add(new QueuedJob(job, ++_sequence, Stopwatch.GetTimestamp()));
            _queuedPrefetchCount++;
            _echoCompetitorQueued = true;
            _diagnostics?.ObserveQueueDepth(_queue.Count);
        }

        SignalWorker();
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
                    TryUpgradeQueuedPriorityLocked(in job, key);

                bool inFlight = _cache.IsInFlight(key.StreamEpoch, key.StartSample, key.EndSampleExclusive, key.Mode);
                if (!job.IsPrefetch && !job.CandidateId.IsNone && inFlight)
                    TrackCandidateWindowLocked(job.CandidateId, key);

                return inFlight ? SpeakerScheduleReceipt.AlreadyInFlight(requestedRange) : SpeakerScheduleReceipt.AlreadyPublished;
            }

            if (job.IsPrefetch && (_queuedPrefetchCount >= _prefetchCapacity || _queue.Count >= _prefetchCapacity))
            {
                _cache.Release(job.StreamEpoch, job.StartSample, job.EndSampleExclusive, notify: false, mode: job.Mode);
                _diagnostics?.RecordPrefetchRejected();
                return SpeakerScheduleReceipt.PrefetchRejected;
            }

            if (_queue.Count >= _capacity && !TryEvictQueuedPrefetchLocked(in job))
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
                TrackCandidateWindowLocked(job.CandidateId, key);
            _diagnostics?.ObserveQueueDepth(_queue.Count);
            _diagnostics?.RecordInferenceScheduled(job.IsPrefetch);
        }

        SignalWorker();
        return SpeakerScheduleReceipt.Queued(requestedRange);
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

    public int Cancel(SpeakerCandidateId candidateId)
    {
        if (candidateId.IsNone)
            return 0;

        int removedCount;
        lock (_lock)
        {
            _candidateWindows.Remove(candidateId);
            List<QueuedJob>? removed = null;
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
            {
                _queue.Remove(queued);
                _cache.Release(queued.Job.StreamEpoch, queued.Job.StartSample, queued.Job.EndSampleExclusive, notify: false, mode: queued.Job.Mode);
            }
            removedCount = removed.Count;
        }

        _cache.Pulse();
        return removedCount;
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
            Volatile.Write(ref _isRunning, 0);
            worker = _worker;
            stop = _stopSource;
            pending = [.. _queue];
            _queue.Clear();
            _queuedPrefetchCount = 0;
            _competitorQueued = false;
            _echoCompetitorQueued = false;
        }

        foreach (QueuedJob queued in pending)
        {
            if (queued.Job.Mode is not (SpeakerInferenceMode.CompetitorRender or SpeakerInferenceMode.CompetitorEcho))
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
            if (ReferenceEquals(_worker, worker))
            {
                _worker = null;
                _stopSource?.Dispose();
                _stopSource = null;
                _started = false;
                _stopping = false;
                Volatile.Write(ref _isRunning, 0);
                _candidateWindows.Clear();
                _queuedPrefetchCount = 0;
                _competitorQueued = false;
                _echoCompetitorQueued = false;
                _executor.ResetFeatureState();
            }
        }
    }

    public void Dispose()
    {
        lock (_lock)
            _disposed = true;
        try { StopAsync().GetAwaiter().GetResult(); }
        catch { }
        _available.Dispose();
    }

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

    private void SignalWorker()
    {
        if (Interlocked.Exchange(ref _signalPending, 1) != 0)
            return;

        try { _available.Release(); }
        catch (SemaphoreFullException) { }
        catch (ObjectDisposedException) { }
    }

    private void TryUpgradeQueuedPriorityLocked(in SpeakerInferenceJob incoming, (long Epoch, long Start, long End, SpeakerInferenceMode Mode) key)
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

        if (found is { } existing && existing.Job.Priority < incoming.Priority)
        {
            _queue.Remove(existing);
            if (existing.Job.IsPrefetch)
                _queuedPrefetchCount--;
            _queue.Add(existing with { Job = incoming });
        }
    }

    private void TrackCandidateWindowLocked(SpeakerCandidateId candidateId, (long Epoch, long Start, long End, SpeakerInferenceMode Mode) window)
    {
        if (_candidateWindows.TryGetValue(candidateId, out var previous) && previous == window)
            return;

        _candidateWindows[candidateId] = window;
        _cache.Pulse();
    }

    private bool TryEvictQueuedPrefetchLocked(in SpeakerInferenceJob incoming)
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
        else if (prefetch.Job.Mode == SpeakerInferenceMode.CompetitorEcho)
            _echoCompetitorQueued = false;
        else
            _cache.Release(prefetch.Job.StreamEpoch, prefetch.Job.StartSample, prefetch.Job.EndSampleExclusive, mode: prefetch.Job.Mode);
        return true;
    }

    private void WorkerLoop(CancellationToken cancellationToken)
    {
        float[] scratch = new float[_scratchLength];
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
                    else if (next.Value.Job.Mode == SpeakerInferenceMode.CompetitorEcho)
                        _echoCompetitorQueued = false;
                    Volatile.Write(ref _executingJob, 1);
                    queueDepth = _queue.Count;
                }
            }

            if (next is not { } queued)
            {
                try { _available.Wait(cancellationToken); }
                catch (OperationCanceledException) { return; }
                Interlocked.Exchange(ref _signalPending, 0);
                continue;
            }

            if (queued.Job.Mode is SpeakerInferenceMode.CompetitorRender or SpeakerInferenceMode.CompetitorEcho)
            {
                try { _executor.ExecuteCompetitorJob(queued.Job, scratch); }
                finally { Volatile.Write(ref _executingJob, 0); }
                continue;
            }

            long dequeuedAt = Stopwatch.GetTimestamp();
            double queueWaitMs = Stopwatch.GetElapsedTime(queued.EnqueuedAt, dequeuedAt).TotalMilliseconds;
            _diagnostics?.RecordQueueWait(dequeuedAt - queued.EnqueuedAt);
            long started = Stopwatch.GetTimestamp();
            long completedAt;
            long embeddingTicks = 0;
            long cacheGeneration = _cache.ClearGeneration;
            SpeakerWindowEvidence? evidence = null;
            bool stored = false;
            try
            {
                evidence = _executor.ExecuteJob(queued.Job, scratch, out embeddingTicks);
                _ = _cache.TryStore(evidence, cacheGeneration);
                stored = true;
            }
            catch (Exception ex) when (ex is not OperationCanceledException)
            {
                evidence = _executor.CreateUnexpectedFailureEvidence(queued.Job, ex);
                _ = _cache.TryStore(evidence, cacheGeneration);
                stored = true;
            }
            finally
            {
                if (!stored)
                {
                    _cache.Release(
                        queued.Job.StreamEpoch,
                        queued.Job.StartSample,
                        queued.Job.EndSampleExclusive,
                        cacheGeneration,
                        notify: false,
                        mode: queued.Job.Mode);
                }
                completedAt = Stopwatch.GetTimestamp();
                _diagnostics?.RecordInferenceCompleted(completedAt - started);
                RemoveCompletedCandidateWindows(queued.Job, cacheGeneration);
                Volatile.Write(ref _executingJob, 0);
                _cache.Pulse();
            }

            if (evidence is not null)
                _executor.LogCompletedJob(queued.Job, queued.EnqueuedAt, evidence, queueDepth, queueWaitMs, embeddingTicks, started, completedAt);
        }
    }

    private void RemoveCompletedCandidateWindows(in SpeakerInferenceJob job, long expectedClearGeneration)
    {
        lock (_lock)
        {
            if (_cache.ClearGeneration != expectedClearGeneration)
                return;
            var key = (job.StreamEpoch, job.StartSample, job.EndSampleExclusive, job.Mode);
            _candidateRemovalScratch.Clear();
            foreach (KeyValuePair<SpeakerCandidateId, (long Epoch, long Start, long End, SpeakerInferenceMode Mode)> pair in _candidateWindows)
            {
                if (pair.Value == key)
                    _candidateRemovalScratch.Add(pair.Key);
            }

            for (int i = 0; i < _candidateRemovalScratch.Count; i++)
                _candidateWindows.Remove(_candidateRemovalScratch[i]);
            _candidateRemovalScratch.Clear();
        }
    }

    private readonly record struct QueuedJob(SpeakerInferenceJob Job, long Sequence, long EnqueuedAt);

    private sealed class QueuedJobComparer : IComparer<QueuedJob>
    {
        public static QueuedJobComparer Instance { get; } = new();

        public int Compare(QueuedJob x, QueuedJob y)
        {
            int priority = ((int)x.Job.Priority).CompareTo((int)y.Job.Priority);
            return priority != 0 ? priority : y.Sequence.CompareTo(x.Sequence);
        }
    }
}
