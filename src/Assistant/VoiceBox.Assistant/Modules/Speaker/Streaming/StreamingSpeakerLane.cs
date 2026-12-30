using System.Buffers;
using System.Diagnostics;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Streaming;

/// <summary>
/// Real-time causal streaming speaker producer lane: zero-allocation PCM/quality ingress rings,
/// dedicated single worker thread executing 80/120ms <c>batch=1</c> / playback <c>batch=2</c> ONNX
/// steps outside locks, strict <c>(StreamEpoch, ResetGen)</c> generation barriers, tail-flush on
/// <c>InputComplete</c>, and zero-ONNX echo-competitor pooling.
/// Lock order: <c>_lifecycleLock</c> (0) -&gt; <c>_stateLock</c> (1) -&gt; <c>_signalLock</c> (2).
/// </summary>
internal sealed class StreamingSpeakerLane : IDisposable
{
    private const int QualityFrameMs = 10;

    private readonly IStreamingSpeakerService _encoder;
    private readonly SpeakerDecisionPolicy _policy;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly ILogger _logger;

    private readonly object _lifecycleLock = new();
    private readonly object _stateLock = new();
    private readonly object _signalLock = new();

    private readonly PcmStreamRing _primaryPcm;
    private readonly PcmStreamRing _linearPcm;
    private readonly NearEndQualityRing _qualityRing;
    private readonly StreamingFrameRing _primaryFrameRing;
    private readonly StreamingFrameRing _linearFrameRing;
    private readonly IStreamingSpeakerState _primaryState;
    private readonly IStreamingSpeakerState _linearState;

    private readonly AutoResetEvent _wakeEvent = new(false);
    private readonly List<AudioTargetWaiter> _audioWaiters = [];
    private TaskCompletionSource _evidenceSignal = CreateSignal();

    private Thread? _workerThread;
    private volatile bool _started;
    private volatile bool _stopping;
    private volatile bool _playbackActive;
    private volatile bool _workerBusy;
    private bool _workerExited = true;
    private bool _disposeResourcesOnWorkerExit;
    private int _disposed;

    // Protected by _stateLock
    private long _flushTargetEpoch;
    private long _flushTargetSample;
    private long _encodedEpoch;
    private long _encodedWatermark;
    private int _encodedPrimaryGen;
    private int _encodedLinearGen;
    private long _encodedLinearWatermark;

    // Lowest-priority single-slot latest-wins TTS competitor jobs (protected by _stateLock)
    private bool _hasPendingRenderComp;
    private long _pendingRenderCompEpoch;
    private float[]? _pendingRenderCompPooled;
    private int _pendingRenderCompLength;
    private bool _hasPendingEchoComp;
    private long _pendingEchoCompEpoch;
    private long _pendingEchoCompStart;
    private long _pendingEchoCompEnd;

    // Worker-only step cursors
    private long _workerPrimaryNextStepSample;
    private long _workerLinearNextStepSample;

    public StreamingSpeakerLane(
        IStreamingSpeakerService encoder,
        SpeakerDecisionPolicy policy,
        SpeakerCompetitorBank competitors,
        SpeakerVerificationDiagnostics diagnostics,
        ILogger logger)
    {
        _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        _competitors = competitors ?? throw new ArgumentNullException(nameof(competitors));
        _diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));

        int pcmCapacity = checked((int)Math.Max(policy.RetentionSamples, policy.SampleRate * 2L));
        int frameSamples = Math.Max(1, policy.SampleRate * QualityFrameMs / 1000);
        int stepCapacity = checked((int)((pcmCapacity + policy.StepSamples - 1) / policy.StepSamples + 8));

        _primaryPcm = new PcmStreamRing(pcmCapacity);
        _linearPcm = new PcmStreamRing(pcmCapacity);
        _qualityRing = new NearEndQualityRing(pcmCapacity, frameSamples);
        _primaryFrameRing = new StreamingFrameRing(stepCapacity, encoder.FrameEmbeddingDimension, policy.StepSamples, policy.StepSupportSamples);
        _linearFrameRing = new StreamingFrameRing(stepCapacity, encoder.FrameEmbeddingDimension, policy.StepSamples, policy.StepSupportSamples);
        _primaryState = encoder.CreateState();
        _linearState = encoder.CreateState();
    }

    public bool IsStarted => _started && !_stopping && Volatile.Read(ref _disposed) == 0;

    public Task EvidenceChanged
    {
        get { lock (_signalLock) return _evidenceSignal.Task; }
    }

    public bool PlaybackActive
    {
        get => _playbackActive;
        set
        {
            bool prev = _playbackActive;
            _playbackActive = value;
            if (prev && !value)
            {
                lock (_stateLock)
                {
                    if (_linearPcm.Active)
                        InvalidateLinearLocked(0);
                }
            }
        }
    }

    public bool HasPendingBackgroundWork
    {
        get
        {
            lock (_stateLock)
            {
                if (_workerBusy || _hasPendingRenderComp || _hasPendingEchoComp)
                    return true;
                if (_primaryPcm.Active)
                {
                    int activeChunk = _playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples;
                    long avail = _primaryPcm.UnpoppedSamples;
                    if (IsFlushDueLocked(avail))
                        return true;
                    bool waitPairedLinear = _playbackActive
                        && _linearPcm.Active
                        && _linearPcm.Epoch == _primaryPcm.Epoch
                        && _linearPcm.RawEnd < _primaryPcm.RawEnd
                        && (_primaryPcm.RawEnd - _linearPcm.RawEnd) <= _policy.StepSamples;
                    if (!waitPairedLinear && avail >= activeChunk)
                        return true;
                }
                if (_playbackActive && _linearPcm.Active && _linearPcm.Epoch == _primaryPcm.Epoch && _linearPcm.UnpoppedSamples >= _policy.PlaybackChunkSamples)
                    return true;
            }
            return false;
        }
    }

    public void Start()
    {
        lock (_lifecycleLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started)
                return;
            if (_workerThread is { IsAlive: true })
                throw new InvalidOperationException("Previous streaming speaker worker has not exited yet.");

            ResetState(resetWorkerStates: true);
            lock (_stateLock)
            {
                _stopping = false;
                _started = true;
                _workerExited = false;
            }
            _workerThread = new Thread(WorkerLoop)
            {
                Name = "voicebox-speaker-stream-lane",
                IsBackground = true,
            };
            _workerThread.Start();
        }
    }

    public Task StopAsync()
    {
        lock (_lifecycleLock)
        {
            if (!_started && _workerThread is null)
                return Task.CompletedTask;

            if (StopWorkerLocked())
                ResetState(resetWorkerStates: true);
            else
                _logger.LogWarning("Streaming speaker worker thread did not exit within 5s; deferring state reset.");

            CancelAllWaiters();
            return Task.CompletedTask;
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        bool canDisposeResources;
        lock (_lifecycleLock)
        {
            if (StopWorkerLocked())
            {
                ResetState(resetWorkerStates: false);
                canDisposeResources = true;
            }
            else
            {
                lock (_stateLock)
                {
                    if (_workerExited)
                    {
                        canDisposeResources = true;
                    }
                    else
                    {
                        _disposeResourcesOnWorkerExit = true;
                        canDisposeResources = false;
                    }
                }
                if (!canDisposeResources)
                    _logger.LogWarning("Streaming speaker worker still running on Dispose; deferring state disposal to worker exit.");
            }
            CancelAllWaiters();
        }

        if (canDisposeResources)
            DisposeWorkerResources();
    }

    public bool AppendPrimaryFrame(in SpeakerCaptureFrame frame, out long streamEpoch, out long retainedStart, out bool timelineReset)
    {
        timelineReset = false;
        if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
        {
            streamEpoch = 0;
            retainedStart = 0;
            return false;
        }

        if (!frame.IsValid || frame.SampleRate != _policy.SampleRate || frame.Channels != 1)
        {
            lock (_stateLock)
            {
                if (!IsStarted)
                {
                    streamEpoch = 0;
                    retainedStart = 0;
                    return false;
                }
                _primaryPcm.MarkInvalidSegment();
                InvalidateLinearLocked(0);
                _qualityRing.Reset();
                streamEpoch = _primaryPcm.Epoch;
                retainedStart = _primaryPcm.RetainedStart;
            }
            timelineReset = true;
            _diagnostics.RecordInvalidFrame();
            return false;
        }

        ReadOnlySpan<float> audio = frame.Audio.Span;
        CaptureRange range = frame.SourceRange;
        float renderRms = float.IsFinite(frame.RenderRms) && frame.RenderRms > 0f ? frame.RenderRms : 0f;
        long rawEnd;

        lock (_stateLock)
        {
            if (!IsStarted)
            {
                streamEpoch = 0;
                retainedStart = 0;
                return false;
            }

            bool newStream = !_primaryPcm.Active || range.StreamEpoch != _primaryPcm.Epoch;
            if (newStream)
            {
                _primaryPcm.StartNewStream(range.StreamEpoch, range.StartSample);
                _flushTargetEpoch = 0;
                _flushTargetSample = 0;
                ClearBothRingsLocked(_primaryPcm.Epoch, _primaryPcm.Generation, range.StartSample);
                timelineReset = true;
            }
            else if (frame.HasDiscontinuity || range.StartSample != _primaryPcm.RawEnd)
            {
                long missing = Math.Max(0, range.StartSample - _primaryPcm.RawEnd);
                bool backwardJump = range.StartSample < _primaryPcm.RawEnd;
                _primaryPcm.HandleDiscontinuity(range.StartSample, backwardJump);
                if (backwardJump)
                {
                    _qualityRing.Reset();
                    ClearBothRingsLocked(_primaryPcm.Epoch, _primaryPcm.Generation, range.StartSample);
                }
                else
                {
                    InvalidateLinearLocked(0);
                }
                timelineReset = true;
                _diagnostics.RecordTimelineGap(missing);
            }

            if (_primaryPcm.Append(audio, range.StartSample, range.EndSampleExclusive, out long writtenStart))
                timelineReset = true;

            _qualityRing.StampRender(_primaryPcm.Epoch, writtenStart, _primaryPcm.RawEnd, renderRms);
            _diagnostics.RecordAppendedFrame();

            streamEpoch = _primaryPcm.Epoch;
            retainedStart = _primaryPcm.RetainedStart;
            rawEnd = _primaryPcm.RawEnd;

            int activeChunk = _playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples;
            long unpopped = _primaryPcm.UnpoppedSamples;
            bool flushDue = IsFlushDueLocked(unpopped);
            bool waitPairedLinear = !flushDue
                && _playbackActive
                && _linearPcm.Active
                && _linearPcm.Epoch == _primaryPcm.Epoch
                && _linearPcm.RawEnd < _primaryPcm.RawEnd
                && (_primaryPcm.RawEnd - _linearPcm.RawEnd) <= Math.Min(audio.Length, _policy.StepSamples);
            if (!waitPairedLinear && (unpopped >= activeChunk || flushDue))
                _wakeEvent.Set();
        }

        NotifyAudioProgress(streamEpoch, rawEnd);
        return true;
    }

    public void RecordNearEndQuality(in SpeakerNearEndFrameQuality quality)
    {
        if (!IsStarted || quality.EndSampleExclusive <= quality.StartSample || quality.StreamEpoch <= 0)
            return;

        lock (_stateLock)
        {
            if (!IsStarted)
                return;
            _qualityRing.RecordNearEndQuality(in quality, _primaryPcm.Active, _primaryPcm.Epoch, _primaryPcm.RetainedStart);
        }
    }

    public void RecordLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged)
    {
        if (!IsStarted || !_playbackActive || streamEpoch <= 0 || endSampleExclusive <= startSample)
            return;

        lock (_stateLock)
        {
            if (!IsStarted || !_playbackActive)
                return;
            if (_primaryPcm.Active && streamEpoch < _primaryPcm.Epoch)
                return;

            long sourceSpan = endSampleExclusive - startSample;
            int targetHopSamples = !audio.IsEmpty ? audio.Length : _policy.StepSamples;
            int copyLen;
            long mappedStart;
            long mappedEnd;
            if (sourceSpan > targetHopSamples)
            {
                // Source timeline runs at a higher rate or channel count than the 16 kHz mono linear-AEC hop;
                // project source coordinates into encoder-rate mono coordinates for both converged and unconverged hops.
                copyLen = audio.Length;
                mappedStart = (long)Math.Round(startSample * ((double)targetHopSamples / sourceSpan));
                if (_linearPcm.Active && _linearPcm.Epoch == streamEpoch && Math.Abs(mappedStart - _linearPcm.RawEnd) <= 1)
                    mappedStart = _linearPcm.RawEnd;
                mappedEnd = mappedStart + targetHopSamples;
            }
            else
            {
                copyLen = (int)Math.Min(audio.Length, sourceSpan);
                mappedStart = startSample;
                mappedEnd = !audio.IsEmpty ? mappedStart + copyLen : endSampleExclusive;
            }

            if (!isConverged || audio.IsEmpty)
            {
                if (_linearPcm.Active)
                    InvalidateLinearLocked(mappedStart);
                _qualityRing.StampLinearAec(streamEpoch, mappedStart, mappedEnd, isConverged: false);
                if (_primaryPcm.Active && _primaryPcm.Epoch == streamEpoch && _primaryPcm.UnpoppedSamples >= _policy.PlaybackChunkSamples)
                    _wakeEvent.Set();
                return;
            }

            if (copyLen <= 0)
                return;

            long writtenEnd = mappedStart + copyLen;
            if (!_linearPcm.Active || _linearPcm.Epoch != streamEpoch || mappedStart != _linearPcm.RawEnd)
            {
                _linearPcm.StartNewStream(streamEpoch, mappedStart);
                _linearFrameRing.Clear();
                _encodedLinearGen = _linearPcm.Generation;
                _encodedLinearWatermark = mappedStart;
            }

            _ = _linearPcm.Append(audio.Slice(0, copyLen), mappedStart, writtenEnd, out long writtenStart);
            _qualityRing.StampLinearAec(streamEpoch, writtenStart, writtenEnd, isConverged: true);

            bool linearReady = _linearPcm.UnpoppedSamples >= _policy.PlaybackChunkSamples;
            bool primaryReady = _primaryPcm.Active && _linearPcm.Epoch == _primaryPcm.Epoch && _primaryPcm.UnpoppedSamples >= _policy.PlaybackChunkSamples;
            if (linearReady || primaryReady)
                _wakeEvent.Set();
        }
    }

    public void RequestFlush(long streamEpoch, long targetEndSample)
    {
        if (!IsStarted)
            return;

        lock (_stateLock)
        {
            if (!IsStarted || !_primaryPcm.Active || _primaryPcm.Epoch != streamEpoch)
                return;
            if (_flushTargetEpoch != streamEpoch || targetEndSample > _flushTargetSample)
            {
                _flushTargetEpoch = streamEpoch;
                _flushTargetSample = targetEndSample;
            }
            if (_primaryPcm.UnpoppedSamples > 0)
                _wakeEvent.Set();
        }
    }

    public void ScheduleRenderCompetitor(long streamEpoch, float[] pooledRenderAudio, int length)
    {
        if (pooledRenderAudio is null)
            return;
        if (length <= 0 || length > pooledRenderAudio.Length || !IsStarted)
        {
            ArrayPool<float>.Shared.Return(pooledRenderAudio);
            return;
        }

        float[]? superseded = null;
        lock (_stateLock)
        {
            if (!IsStarted)
            {
                superseded = pooledRenderAudio;
            }
            else
            {
                superseded = _pendingRenderCompPooled;
                _hasPendingRenderComp = true;
                _pendingRenderCompEpoch = streamEpoch;
                _pendingRenderCompPooled = pooledRenderAudio;
                _pendingRenderCompLength = length;
                _wakeEvent.Set();
            }
        }

        if (superseded is not null)
            ArrayPool<float>.Shared.Return(superseded);
    }

    public void ScheduleEchoCompetitor(long streamEpoch, long startSample, long endSampleExclusive)
    {
        if (!IsStarted || endSampleExclusive <= startSample)
            return;

        lock (_stateLock)
        {
            if (!IsStarted)
                return;
            _hasPendingEchoComp = true;
            _pendingEchoCompEpoch = streamEpoch;
            _pendingEchoCompStart = startSample;
            _pendingEchoCompEnd = endSampleExclusive;
            _wakeEvent.Set();
        }
    }

    public Bounds GetBounds()
    {
        lock (_stateLock)
        {
            long encodedWatermark = _encodedEpoch == _primaryPcm.Epoch && _encodedPrimaryGen == _primaryPcm.Generation
                ? _encodedWatermark
                : _primaryPcm.SegmentStart;
            return new Bounds(
                _primaryPcm.Active,
                _primaryPcm.Epoch,
                _primaryPcm.SegmentStart,
                _primaryPcm.RetainedStart,
                _primaryPcm.RawEnd,
                encodedWatermark,
                _primaryPcm.Generation,
                _linearPcm.Generation,
                _linearPcm.Active && _linearPcm.Epoch == _primaryPcm.Epoch,
                IsStarted);
        }
    }

    public SpeakerIntervalPooler.PoolResult PoolInterval(
        long streamEpoch,
        long poolStart,
        long poolEnd,
        bool useNearEndMask,
        bool preferLinearAec,
        int minPooledSteps,
        int halfSplitMinSteps,
        Span<float> dstFullEmbedding,
        Span<float> dstHalf1Embedding,
        Span<float> dstHalf2Embedding)
    {
        SpeakerIntervalPooler.IntervalSnapshot snapshot;
        lock (_stateLock)
        {
            snapshot = SpeakerIntervalPooler.CaptureSnapshotLocked(
                _encoder,
                _policy,
                _primaryFrameRing,
                _linearFrameRing,
                _qualityRing,
                streamEpoch,
                poolStart,
                poolEnd,
                _primaryPcm.Active,
                _primaryPcm.Epoch,
                _primaryPcm.Generation,
                _linearPcm.Active,
                _linearPcm.Epoch,
                _linearPcm.Generation,
                _encodedLinearGen,
                _encodedLinearWatermark,
                useNearEndMask,
                preferLinearAec,
                minPooledSteps,
                halfSplitMinSteps);
        }

        return SpeakerIntervalPooler.ProjectSnapshot(_encoder, snapshot, dstFullEmbedding, dstHalf1Embedding, dstHalf2Embedding);
    }

    public Task WaitForAudioTarget(long streamEpoch, long targetEndSample, CancellationToken cancellationToken = default)
    {
        if (cancellationToken.IsCancellationRequested)
            return Task.FromCanceled(cancellationToken);

        TaskCompletionSource tcs;
        AudioTargetWaiter waiter;
        lock (_stateLock)
        {
            if (!IsStarted)
                return Task.CompletedTask;
            if (_primaryPcm.Active && (_primaryPcm.Epoch != streamEpoch || _primaryPcm.RawEnd >= targetEndSample))
                return Task.CompletedTask;

            lock (_signalLock)
            {
                tcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                waiter = new AudioTargetWaiter(streamEpoch, targetEndSample, tcs);
                _audioWaiters.Add(waiter);
            }
        }

        if (cancellationToken.CanBeCanceled)
        {
            CancellationTokenRegistration reg = cancellationToken.Register(
                static state =>
                {
                    var (lane, w, ct) = ((StreamingSpeakerLane, AudioTargetWaiter, CancellationToken))state!;
                    lock (lane._signalLock)
                        lane._audioWaiters.Remove(w);
                    w.Tcs.TrySetCanceled(ct);
                },
                (this, waiter, cancellationToken));
            _ = tcs.Task.ContinueWith(static (_, s) => ((CancellationTokenRegistration)s!).Dispose(), reg, TaskContinuationOptions.ExecuteSynchronously);
        }

        return tcs.Task;
    }

    private bool StopWorkerLocked()
    {
        Thread? thread = _workerThread;
        lock (_stateLock)
        {
            _stopping = true;
            _started = false;
            if (Volatile.Read(ref _disposed) == 0 || !_disposeResourcesOnWorkerExit)
                _wakeEvent.Set();
        }

        bool exited = thread is null || !thread.IsAlive || thread == Thread.CurrentThread || thread.Join(TimeSpan.FromSeconds(5));
        if (exited)
            _workerThread = null;
        return exited;
    }

    private void DisposeWorkerResources()
    {
        float[]? pendingRenderToReturn;
        lock (_stateLock)
        {
            pendingRenderToReturn = _pendingRenderCompPooled;
            _pendingRenderCompPooled = null;
            _hasPendingRenderComp = false;
            _pendingRenderCompLength = 0;
            _hasPendingEchoComp = false;
        }
        if (pendingRenderToReturn is not null)
            ArrayPool<float>.Shared.Return(pendingRenderToReturn);

        _primaryState.Dispose();
        _linearState.Dispose();
        _wakeEvent.Dispose();
    }

    private void WorkerLoop()
    {
        int maxWorkSamples = Math.Max(_policy.SampleRate, Math.Max(_policy.ChunkSamples, _policy.PlaybackChunkSamples) * 4);
        int maxWorkSteps = maxWorkSamples / _policy.StepSamples + 4;
        int dim = _encoder.FrameEmbeddingDimension;

        var pcm0 = new float[maxWorkSamples];
        var pcm1 = new float[maxWorkSamples];
        var h0 = new float[checked(maxWorkSteps * dim)];
        var w0 = new float[checked(maxWorkSteps * dim)];
        var q0 = new float[maxWorkSteps];
        var rms0 = new float[maxWorkSteps];
        var h1 = new float[checked(maxWorkSteps * dim)];
        var w1 = new float[checked(maxWorkSteps * dim)];
        var q1 = new float[maxWorkSteps];
        var rms1 = new float[maxWorkSteps];
        var echoEmb = new float[_encoder.EmbeddingDimension];

        try
        {
            while (!_stopping)
            {
                try
                {
                    if (!RunSingleIteration(pcm0, pcm1, h0, w0, q0, rms0, h1, w1, q1, rms1, echoEmb) && !_stopping)
                        _wakeEvent.WaitOne(25);
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "Streaming speaker worker iteration failed; resetting causal states.");
                    lock (_stateLock)
                    {
                        _workerBusy = false;
                        _primaryPcm.RequestReset();
                        _linearPcm.RequestReset();
                    }
                    Thread.Sleep(5);
                }
            }
        }
        finally
        {
            bool disposeResources;
            lock (_stateLock)
            {
                _workerBusy = false;
                _workerExited = true;
                disposeResources = _disposeResourcesOnWorkerExit;
            }
            if (disposeResources)
                DisposeWorkerResources();
        }
    }

    private bool RunSingleIteration(
        float[] pcm0,
        float[] pcm1,
        float[] h0,
        float[] w0,
        float[] q0,
        float[] rms0,
        float[] h1,
        float[] w1,
        float[] q1,
        float[] rms1,
        float[] echoEmb)
    {
        int len0 = 0, len1 = 0, gen0 = 0, gen1 = 0;
        long start0 = 0, start1 = 0, epoch0 = 0, epoch1 = 0;
        bool reset0 = false, reset1 = false;
        long resetPrimaryStart = 0, resetLinearStart = 0;

        float[]? renderCompPooled = null;
        int renderCompLen = 0;
        bool runEchoComp = false;
        long echoCompEpoch = 0, echoCompStart = 0, echoCompEnd = 0;

        lock (_stateLock)
        {
            reset0 = _primaryPcm.TakeResetPending(out resetPrimaryStart);
            reset1 = _linearPcm.TakeResetPending(out resetLinearStart);

            int buf0 = reset0 ? 0 : _primaryState.BufferedSampleCount;
            int buf1 = reset1 ? 0 : _linearState.BufferedSampleCount;
            int activeChunk = _playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples;
            long avail0 = _primaryPcm.Active ? _primaryPcm.UnpoppedSamples : 0;
            bool flushDue = IsFlushDueLocked(avail0);
            bool primaryReady = _primaryPcm.Active && (avail0 >= activeChunk || flushDue);
            bool linearCandidate = _playbackActive && _linearPcm.Active && _primaryPcm.Active
                && _linearPcm.Epoch == _primaryPcm.Epoch && _linearPcm.UnpoppedSamples > 0;

            if (primaryReady)
            {
                int cap0 = (int)Math.Min(avail0, pcm0.Length);
                int steps0 = CountSteps(buf0 + cap0);
                int cap1 = linearCandidate ? (int)Math.Min(_linearPcm.UnpoppedSamples, pcm1.Length) : 0;
                int steps1 = cap1 > 0 ? CountSteps(buf1 + cap1) : 0;

                if (steps0 >= 1 && steps1 >= 1)
                {
                    int commonSteps = Math.Min(steps0, steps1);
                    len0 = Math.Min(cap0, ExactSamplesForSteps(commonSteps, buf0));
                    len1 = Math.Min(cap1, ExactSamplesForSteps(commonSteps, buf1));
                }
                else
                {
                    len0 = steps0 >= 1 ? Math.Min(cap0, ExactSamplesForSteps(steps0, buf0)) : cap0;
                }

                if (len0 > 0)
                    _primaryPcm.Pop(pcm0.AsSpan(0, len0), out epoch0, out gen0, out start0);
                if (len1 > 0)
                    _linearPcm.Pop(pcm1.AsSpan(0, len1), out epoch1, out gen1, out start1);
            }
            else if (linearCandidate && _linearPcm.UnpoppedSamples >= _policy.PlaybackChunkSamples)
            {
                int cap1 = (int)Math.Min(_linearPcm.UnpoppedSamples, pcm1.Length);
                int steps1 = CountSteps(buf1 + cap1);
                if (steps1 >= 1)
                {
                    len1 = Math.Min(cap1, ExactSamplesForSteps(steps1, buf1));
                    _linearPcm.Pop(pcm1.AsSpan(0, len1), out epoch1, out gen1, out start1);
                }
            }
            else if (_hasPendingRenderComp)
            {
                float[]? pooled = _pendingRenderCompPooled;
                int len = _pendingRenderCompLength;
                long compEpoch = _pendingRenderCompEpoch;
                _pendingRenderCompPooled = null;
                _pendingRenderCompLength = 0;
                _hasPendingRenderComp = false;

                if (pooled is not null)
                {
                    if (!_primaryPcm.Active || compEpoch == _primaryPcm.Epoch)
                    {
                        renderCompPooled = pooled;
                        renderCompLen = len;
                    }
                    else
                    {
                        ArrayPool<float>.Shared.Return(pooled);
                    }
                }
            }
            else if (_hasPendingEchoComp)
            {
                _hasPendingEchoComp = false;
                if (_primaryPcm.Active && _pendingEchoCompEpoch == _primaryPcm.Epoch)
                {
                    runEchoComp = true;
                    echoCompEpoch = _pendingEchoCompEpoch;
                    echoCompStart = _pendingEchoCompStart;
                    echoCompEnd = _pendingEchoCompEnd;
                }
            }

            if (len0 > 0 || len1 > 0 || renderCompPooled is not null || runEchoComp)
                _workerBusy = true;
        }

        if (reset0)
        {
            _primaryState.Reset();
            _workerPrimaryNextStepSample = resetPrimaryStart;
        }
        if (reset1)
        {
            _linearState.Reset();
            _workerLinearNextStepSample = resetLinearStart;
        }

        if (len0 == 0 && len1 == 0 && renderCompPooled is null && !runEchoComp)
            return reset0 || reset1;

        try
        {
            if (len0 > 0 && len1 > 0)
            {
                long t0 = Stopwatch.GetTimestamp();
                int emitted = _encoder.ProcessDualChunk(
                    pcm0.AsSpan(0, len0),
                    _primaryState,
                    pcm1.AsSpan(0, len1),
                    _linearState,
                    new StreamingSpeakerChunkOutput(h0, w0, q0, rms0),
                    new StreamingSpeakerChunkOutput(h1, w1, q1, rms1));
                _diagnostics.RecordInferenceCompleted(Stopwatch.GetTimestamp() - t0);

                long stepStart0 = _workerPrimaryNextStepSample;
                long stepStart1 = _workerLinearNextStepSample;
                _workerPrimaryNextStepSample += (long)emitted * _policy.StepSamples;
                _workerLinearNextStepSample += (long)emitted * _policy.StepSamples;
                CommitOutputs(
                    hasPrimary: true,
                    epoch0,
                    gen0,
                    stepStart0,
                    start0 + len0,
                    emitted,
                    h0,
                    w0,
                    q0,
                    rms0,
                    hasLinear: true,
                    epoch1,
                    gen1,
                    stepStart1,
                    start1 + len1,
                    emitted,
                    h1,
                    w1,
                    q1,
                    rms1);
                return true;
            }

            if (len0 > 0)
            {
                long t0 = Stopwatch.GetTimestamp();
                int emitted = _encoder.ProcessChunk(pcm0.AsSpan(0, len0), _primaryState, new StreamingSpeakerChunkOutput(h0, w0, q0, rms0));
                if (emitted > 0)
                    _diagnostics.RecordInferenceCompleted(Stopwatch.GetTimestamp() - t0);

                long stepStart0 = _workerPrimaryNextStepSample;
                _workerPrimaryNextStepSample += (long)emitted * _policy.StepSamples;
                CommitOutputs(
                    hasPrimary: true,
                    epoch0,
                    gen0,
                    stepStart0,
                    start0 + len0,
                    emitted,
                    h0,
                    w0,
                    q0,
                    rms0,
                    hasLinear: false,
                    0,
                    0,
                    0,
                    0,
                    0,
                    [],
                    [],
                    [],
                    []);
                return true;
            }

            if (len1 > 0)
            {
                long t0 = Stopwatch.GetTimestamp();
                int emitted = _encoder.ProcessChunk(pcm1.AsSpan(0, len1), _linearState, new StreamingSpeakerChunkOutput(h1, w1, q1, rms1));
                if (emitted > 0)
                    _diagnostics.RecordInferenceCompleted(Stopwatch.GetTimestamp() - t0);

                long stepStart1 = _workerLinearNextStepSample;
                _workerLinearNextStepSample += (long)emitted * _policy.StepSamples;
                CommitOutputs(
                    hasPrimary: false,
                    0,
                    0,
                    0,
                    0,
                    0,
                    [],
                    [],
                    [],
                    [],
                    hasLinear: true,
                    epoch1,
                    gen1,
                    stepStart1,
                    start1 + len1,
                    emitted,
                    h1,
                    w1,
                    q1,
                    rms1);
                return true;
            }

            if (renderCompPooled is not null)
            {
                try { TryExtractRenderCompetitor(renderCompPooled.AsSpan(0, renderCompLen)); }
                finally { ArrayPool<float>.Shared.Return(renderCompPooled); }
                return true;
            }

            if (runEchoComp)
            {
                int minEchoSteps = Math.Max(1, _policy.Scoring.MinPooledSpeechSamples / _policy.StepSamples);
                if (SpeakerIntervalPooler.TryPoolEchoEmbedding(_stateLock, _encoder, _policy, _primaryFrameRing, echoCompEpoch, echoCompStart, echoCompEnd, minEchoSteps, echoEmb)
                    && SpeakerEmbeddingMath.IsFiniteNonZero(echoEmb))
                {
                    _competitors.ObservePrototype(echoEmb, isAcousticEcho: true);
                }
                return true;
            }

            return false;
        }
        finally
        {
            lock (_stateLock)
                _workerBusy = false;
        }
    }

    private void CommitOutputs(
        bool hasPrimary, long epoch0, int gen0, long firstStep0, long fedEnd0, int emitted0, float[] h0, float[] w0, float[] q0, float[] rms0,
        bool hasLinear, long epoch1, int gen1, long firstStep1, long fedEnd1, int emitted1, float[] h1, float[] w1, float[] q1, float[] rms1)
    {
        bool committed = false;
        lock (_stateLock)
        {
            if (hasPrimary && _primaryPcm.Active && _primaryPcm.Epoch == epoch0 && _primaryPcm.Generation == gen0)
            {
                if (emitted0 > 0)
                    _primaryFrameRing.AppendSteps(epoch0, gen0, firstStep0, emitted0, h0, w0, q0, rms0);
                _encodedEpoch = epoch0;
                _encodedPrimaryGen = gen0;
                _encodedWatermark = fedEnd0;
                committed = true;
            }

            if (hasLinear && emitted1 > 0 && _linearPcm.Active && _linearPcm.Epoch == epoch1 && _linearPcm.Generation == gen1)
            {
                _linearFrameRing.AppendSteps(epoch1, gen1, firstStep1, emitted1, h1, w1, q1, rms1);
                _encodedLinearGen = gen1;
                _encodedLinearWatermark = fedEnd1;
                committed = true;
            }
        }

        if (committed)
            PulseEvidenceChanged();
    }

    private void TryExtractRenderCompetitor(ReadOnlySpan<float> pcm)
    {
        if (pcm.Length < _policy.StepSupportSamples)
            return;
        try
        {
            float[] emb = _encoder.ExtractUtteranceEmbedding(pcm);
            if (emb is { Length: > 0 } && SpeakerEmbeddingMath.IsFiniteNonZero(emb))
                _competitors.ObservePrototype(emb, isAcousticEcho: false);
        }
        catch (ArgumentException ex)
        {
            _logger.LogTrace(ex, "TTS render competitor extraction skipped (degenerate audio).");
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private bool IsFlushDueLocked(long avail0)
        => _primaryPcm.Active && _flushTargetEpoch == _primaryPcm.Epoch && _flushTargetSample > _primaryPcm.PoppedEnd && avail0 > 0;

    private void ClearBothRingsLocked(long epoch, int primaryGen, long startSample)
    {
        _linearPcm.Clear();
        _primaryFrameRing.Clear();
        _linearFrameRing.Clear();
        _encodedEpoch = epoch;
        _encodedPrimaryGen = primaryGen;
        _encodedWatermark = startSample;
        _encodedLinearGen = _linearPcm.Generation;
        _encodedLinearWatermark = startSample;
    }

    private void InvalidateLinearLocked(long startSample)
    {
        _linearPcm.Clear();
        _linearFrameRing.Clear();
        _encodedLinearGen = _linearPcm.Generation;
        _encodedLinearWatermark = startSample;
    }

    private int CountSteps(int totalSamples)
    {
        if (totalSamples < _policy.FrameLengthSamples)
            return 0;
        return ((totalSamples - _policy.FrameLengthSamples) / _policy.FrameShiftSamples + 1) / 2;
    }

    private int ExactSamplesForSteps(int steps, int alreadyBuffered)
    {
        int requiredTotal = checked(steps * _policy.StepSamples + (_policy.StepSupportSamples - _policy.StepSamples));
        return Math.Max(0, requiredTotal - alreadyBuffered);
    }

    private void PulseEvidenceChanged()
    {
        TaskCompletionSource prev;
        lock (_signalLock)
        {
            prev = _evidenceSignal;
            _evidenceSignal = CreateSignal();
        }
        prev.TrySetResult();
    }

    private void NotifyAudioProgress(long streamEpoch, long rawEnd)
    {
        List<TaskCompletionSource>? ready = null;
        TaskCompletionSource? single = null;
        lock (_signalLock)
        {
            for (int i = _audioWaiters.Count - 1; i >= 0; i--)
            {
                AudioTargetWaiter w = _audioWaiters[i];
                if (w.StreamEpoch != streamEpoch || rawEnd >= w.TargetEndSample)
                {
                    _audioWaiters.RemoveAt(i);
                    if (single is null && ready is null)
                    {
                        single = w.Tcs;
                    }
                    else
                    {
                        ready ??= [single!];
                        single = null;
                        ready.Add(w.Tcs);
                    }
                }
            }
        }

        single?.TrySetResult();
        if (ready is not null)
        {
            for (int i = 0; i < ready.Count; i++)
                ready[i].TrySetResult();
        }
    }

    private void CancelAllWaiters()
    {
        TaskCompletionSource prevSignal;
        AudioTargetWaiter[] waiters;
        lock (_signalLock)
        {
            prevSignal = _evidenceSignal;
            _evidenceSignal = CreateSignal();
            waiters = _audioWaiters.ToArray();
            _audioWaiters.Clear();
        }

        prevSignal.TrySetResult();
        for (int i = 0; i < waiters.Length; i++)
            waiters[i].Tcs.TrySetResult();
    }

    private void ResetState(bool resetWorkerStates)
    {
        float[]? pendingComp;
        lock (_stateLock)
        {
            _primaryPcm.ResetAll();
            _linearPcm.ResetAll();
            _flushTargetEpoch = 0;
            _flushTargetSample = 0;
            pendingComp = _pendingRenderCompPooled;
            _pendingRenderCompPooled = null;
            _pendingRenderCompLength = 0;
            _hasPendingRenderComp = false;
            _hasPendingEchoComp = false;
            _workerBusy = false;
            _qualityRing.Reset();
            _primaryFrameRing.Clear();
            _linearFrameRing.Clear();
            _encodedEpoch = 0;
            _encodedWatermark = 0;
            _encodedPrimaryGen = 0;
            _encodedLinearGen = 0;
            _encodedLinearWatermark = 0;
        }

        if (pendingComp is not null)
            ArrayPool<float>.Shared.Return(pendingComp);

        if (resetWorkerStates)
        {
            _primaryState.Reset();
            _linearState.Reset();
            _workerPrimaryNextStepSample = 0;
            _workerLinearNextStepSample = 0;
        }
    }

    private static TaskCompletionSource CreateSignal() => new(TaskCreationOptions.RunContinuationsAsynchronously);

    internal readonly record struct Bounds(
        bool HasStream,
        long StreamEpoch,
        long SegmentStart,
        long RetainedStart,
        long RawPcmEnd,
        long EncodedWatermark,
        int PrimaryGen,
        int LinearGen,
        bool HasLinearStream,
        bool IsStarted);

    private readonly record struct AudioTargetWaiter(long StreamEpoch, long TargetEndSample, TaskCompletionSource Tcs);

    /// <summary>Circular PCM ring with monotonic sample cursors and causal reset generation tracking.</summary>
    private sealed class PcmStreamRing(int capacity)
    {
        private readonly float[] _ring = new float[capacity];

        public bool Active { get; private set; }
        public long Epoch { get; private set; }
        public long SegmentStart { get; private set; }
        public long RetainedStart { get; private set; }
        public long RawEnd { get; private set; }
        public long PoppedEnd { get; private set; }
        public int Generation { get; private set; }
        public bool ResetPending { get; private set; }
        public long UnpoppedSamples => RawEnd - PoppedEnd;

        public void StartNewStream(long epoch, long startSample)
        {
            Active = true;
            Epoch = epoch;
            SegmentStart = startSample;
            RetainedStart = startSample;
            RawEnd = startSample;
            PoppedEnd = startSample;
            Generation++;
            ResetPending = true;
        }

        public void MarkInvalidSegment()
        {
            Generation++;
            ResetPending = true;
            SegmentStart = RawEnd;
            PoppedEnd = RawEnd;
        }

        public void HandleDiscontinuity(long startSample, bool backwardJump)
        {
            if (backwardJump)
            {
                RetainedStart = startSample;
                RawEnd = startSample;
            }
            SegmentStart = startSample;
            PoppedEnd = startSample;
            Generation++;
            ResetPending = true;
        }

        public bool Append(ReadOnlySpan<float> audio, long rangeStart, long rangeEnd, out long writtenStart)
        {
            bool reset = false;
            if (audio.Length >= _ring.Length)
            {
                audio = audio.Slice(audio.Length - _ring.Length);
                writtenStart = rangeEnd - _ring.Length;
                RetainedStart = writtenStart;
                if (writtenStart > PoppedEnd)
                {
                    SegmentStart = writtenStart;
                    PoppedEnd = writtenStart;
                    Generation++;
                    ResetPending = true;
                    reset = true;
                }
            }
            else
            {
                writtenStart = rangeStart;
            }

            CopyIn(audio, writtenStart);
            RawEnd = rangeEnd;
            long floor = RawEnd - _ring.Length;
            if (RetainedStart < floor)
                RetainedStart = floor;
            if (PoppedEnd < RetainedStart)
            {
                SegmentStart = Math.Max(SegmentStart, RetainedStart);
                PoppedEnd = RetainedStart;
                Generation++;
                ResetPending = true;
                reset = true;
            }
            return reset;
        }

        public void Pop(Span<float> destination, out long epoch, out int generation, out long startSample)
        {
            epoch = Epoch;
            generation = Generation;
            startSample = PoppedEnd;
            CopyOut(destination, startSample);
            PoppedEnd += destination.Length;
        }

        public bool TakeResetPending(out long startSample)
        {
            if (!ResetPending)
            {
                startSample = 0;
                return false;
            }
            ResetPending = false;
            startSample = PoppedEnd;
            return true;
        }

        public void RequestReset()
        {
            Generation++;
            ResetPending = true;
        }

        public void Clear()
        {
            Active = false;
            Epoch = 0;
            SegmentStart = 0;
            RetainedStart = 0;
            RawEnd = 0;
            PoppedEnd = 0;
            Generation++;
            ResetPending = true;
        }

        public void ResetAll()
        {
            Active = false;
            Epoch = 0;
            SegmentStart = 0;
            RetainedStart = 0;
            RawEnd = 0;
            PoppedEnd = 0;
            Generation = 0;
            ResetPending = false;
        }

        private void CopyIn(ReadOnlySpan<float> src, long startSample)
        {
            int cap = _ring.Length;
            int offset = RingIndex(startSample, cap);
            int first = Math.Min(src.Length, cap - offset);
            src.Slice(0, first).CopyTo(_ring.AsSpan(offset, first));
            if (first < src.Length)
                src.Slice(first).CopyTo(_ring.AsSpan(0, src.Length - first));
        }

        private void CopyOut(Span<float> dst, long startSample)
        {
            int cap = _ring.Length;
            int offset = RingIndex(startSample, cap);
            int first = Math.Min(dst.Length, cap - offset);
            _ring.AsSpan(offset, first).CopyTo(dst.Slice(0, first));
            if (first < dst.Length)
                _ring.AsSpan(0, dst.Length - first).CopyTo(dst.Slice(first));
        }

        private static int RingIndex(long sample, int capacity)
        {
            int idx = (int)(sample % capacity);
            return idx < 0 ? idx + capacity : idx;
        }
    }
}
