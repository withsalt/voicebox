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

namespace VoiceBox.Assistant.Modules.Speaker.Streaming;

/// <summary>
/// Layer 1 of the native streaming speaker engine: zero-allocation audio/quality ingress rings,
/// dedicated single worker thread (<c>voicebox-speaker-stream-lane</c>) executing 80/120ms causal
/// <c>batch=1</c> / playback <c>batch=2</c> ONNX steps outside all locks, strict
/// <c>(StreamEpoch, ResetGen)</c> generation barriers, tail-flush support, and lowest-priority
/// bounded TTS competitor extraction.
/// Lock order: <c>_lifecycleLock</c> (0) -&gt; <c>_ingressLock</c> (1) -&gt; <c>_ringLock</c> (2) -&gt; <c>_signalLock</c> (3).
/// </summary>
internal sealed class StreamingSpeakerLane : IDisposable
{
    private const int QualityFrameMs = 10;

    private readonly IStreamSpeakerService _encoder;
    private readonly SpeakerVerificationPolicy _policy;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly ILogger _logger;
    private readonly float[]? _deviceResidualPrior;

    private readonly object _lifecycleLock = new();
    private readonly object _ingressLock = new();
    private readonly object _ringLock = new();
    private readonly object _signalLock = new();

    private readonly float[] _primaryPcmRing;
    private readonly float[] _linearPcmRing;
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
    private volatile bool _disposeResourcesOnWorkerExit;
    private int _disposed;

    // Protected by _ingressLock
    private bool _hasPrimaryStream;
    private long _primaryEpoch;
    private long _primarySegmentStart;
    private long _primaryRetainedStart;
    private long _primaryRawEnd;
    private long _primaryPoppedEnd;
    private int _ingressPrimaryGen;
    private bool _primaryResetPending;
    private long _flushTargetEpoch;
    private long _flushTargetSample;

    private bool _hasLinearStream;
    private long _linearEpoch;
    private long _linearRetainedStart;
    private long _linearRawEnd;
    private long _linearPoppedEnd;
    private int _ingressLinearGen;
    private bool _linearResetPending;

    // Lowest-priority single-slot latest-wins TTS competitor requests (protected by _ingressLock)
    private bool _hasPendingRenderComp;
    private long _pendingRenderCompEpoch;
    private float[]? _pendingRenderCompPooled;
    private int _pendingRenderCompLength;
    private bool _hasPendingEchoComp;
    private long _pendingEchoCompEpoch;
    private long _pendingEchoCompStart;
    private long _pendingEchoCompEnd;

    // Worker-only step cursors (only touched on worker thread)
    private long _workerPrimaryNextStepSample;
    private long _workerLinearNextStepSample;

    // Protected by _ringLock
    private long _encodedEpoch;
    private long _encodedWatermark;
    private int _encodedPrimaryGen;
    private int _encodedLinearGen;
    private long _encodedLinearWatermark;

    public StreamingSpeakerLane(
        IStreamSpeakerService encoder,
        SpeakerVerificationPolicy policy,
        SpeakerCompetitorBank competitors,
        SpeakerVerificationDiagnostics diagnostics,
        ILogger logger,
        float[]? deviceResidualPrior = null)
    {
        _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        _competitors = competitors ?? throw new ArgumentNullException(nameof(competitors));
        _diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _deviceResidualPrior = deviceResidualPrior;

        int pcmCapacity = checked((int)Math.Max(policy.RetentionSamples, policy.SampleRate * 2L));
        int frameSamples = Math.Max(1, policy.SampleRate * QualityFrameMs / 1000);
        int stepCapacity = checked((int)((pcmCapacity + policy.StepSamples - 1) / policy.StepSamples + 8));

        _primaryPcmRing = new float[pcmCapacity];
        _linearPcmRing = new float[pcmCapacity];
        _qualityRing = new NearEndQualityRing(pcmCapacity, frameSamples);
        _primaryFrameRing = new StreamingFrameRing(stepCapacity, encoder.FrameEmbeddingDim, policy.StepSamples, policy.StepSupportSamples);
        _linearFrameRing = new StreamingFrameRing(stepCapacity, encoder.FrameEmbeddingDim, policy.StepSamples, policy.StepSupportSamples);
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
                lock (_ingressLock)
                {
                    if (_hasLinearStream)
                        InvalidateLinearLocked(0);
                }
            }
        }
    }

    /// <summary>True when the worker is busy or has ready streaming chunks, flush work, or queued TTS competitor jobs.</summary>
    public bool HasPendingBackgroundWork
    {
        get
        {
            lock (_ingressLock)
            {
                if (_workerBusy || _hasPendingRenderComp || _hasPendingEchoComp)
                    return true;
                if (_hasPrimaryStream)
                {
                    int activeChunk = _playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples;
                    long avail = _primaryRawEnd - _primaryPoppedEnd;
                    bool flushDue = _flushTargetEpoch == _primaryEpoch && _flushTargetSample > _primaryPoppedEnd && avail > 0;
                    if (flushDue)
                        return true;
                    bool waitPairedLinear = _playbackActive
                        && _hasLinearStream
                        && _linearEpoch == _primaryEpoch
                        && _linearRawEnd < _primaryRawEnd
                        && (_primaryRawEnd - _linearRawEnd) <= _policy.StepSamples;
                    if (!waitPairedLinear && avail >= activeChunk)
                        return true;
                }
                if (_playbackActive && _hasLinearStream && _linearEpoch == _primaryEpoch)
                {
                    if (_linearRawEnd - _linearPoppedEnd >= _policy.PlaybackChunkSamples)
                        return true;
                }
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
            lock (_ingressLock)
            {
                _stopping = false;
                _started = true;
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

            Thread? thread = _workerThread;
            lock (_ingressLock)
            {
                _stopping = true;
                _started = false;
                if (Volatile.Read(ref _disposed) == 0 || !_disposeResourcesOnWorkerExit)
                    _wakeEvent.Set();
            }

            bool workerExited = true;
            if (thread is not null && thread.IsAlive && thread != Thread.CurrentThread)
                workerExited = thread.Join(TimeSpan.FromSeconds(5));

            if (workerExited)
            {
                _workerThread = null;
                ResetState(resetWorkerStates: true);
            }
            else
            {
                _logger.LogWarning("Streaming speaker worker thread did not exit within 5s; deferring state reset.");
            }

            CancelAllWaiters();
            return Task.CompletedTask;
        }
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
            lock (_ingressLock)
            {
                if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
                {
                    streamEpoch = 0;
                    retainedStart = 0;
                    return false;
                }
                _ingressPrimaryGen++;
                _primaryResetPending = true;
                _primarySegmentStart = _primaryRawEnd;
                _primaryPoppedEnd = _primaryRawEnd;
                InvalidateLinearLocked(0);
                _qualityRing.ResetFrames();
                _qualityRing.ResetPending();
                streamEpoch = _primaryEpoch;
                retainedStart = _primaryRetainedStart;
            }
            timelineReset = true;
            _diagnostics.RecordInvalidFrame();
            return false;
        }

        ReadOnlySpan<float> audio = frame.Audio.Span;
        CaptureRange range = frame.SourceRange;
        float renderRms = float.IsFinite(frame.RenderRms) && frame.RenderRms > 0f ? frame.RenderRms : 0f;
        long rawEnd;

        lock (_ingressLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
            {
                streamEpoch = 0;
                retainedStart = 0;
                return false;
            }

            bool newStream = !_hasPrimaryStream || range.StreamEpoch != _primaryEpoch;
            if (newStream)
            {
                _hasPrimaryStream = true;
                _primaryEpoch = range.StreamEpoch;
                _primarySegmentStart = range.StartSample;
                _primaryRetainedStart = range.StartSample;
                _primaryRawEnd = range.StartSample;
                _primaryPoppedEnd = range.StartSample;
                _ingressPrimaryGen++;
                _primaryResetPending = true;
                _flushTargetEpoch = 0;
                _flushTargetSample = 0;
                ClearBothRingsLocked(_primaryEpoch, _ingressPrimaryGen, range.StartSample);
                _qualityRing.ResetFrames();
                _qualityRing.ResetPendingIfEpochMismatch(_primaryEpoch);
                timelineReset = true;
            }
            else if (frame.HasDiscontinuity || range.StartSample != _primaryRawEnd)
            {
                long missing = Math.Max(0, range.StartSample - _primaryRawEnd);
                bool backwardJump = range.StartSample < _primaryRawEnd;
                if (backwardJump)
                {
                    _primaryRetainedStart = range.StartSample;
                    _primaryRawEnd = range.StartSample;
                    _qualityRing.ResetFrames();
                    _qualityRing.ResetPending();
                }

                _primarySegmentStart = range.StartSample;
                _primaryPoppedEnd = range.StartSample;
                _ingressPrimaryGen++;
                _primaryResetPending = true;
                if (backwardJump)
                    ClearBothRingsLocked(_primaryEpoch, _ingressPrimaryGen, range.StartSample);
                else
                    InvalidateLinearLocked(0);
                timelineReset = true;
                _diagnostics.RecordTimelineGap(missing);
            }

            long writtenStart;
            if (audio.Length >= _primaryPcmRing.Length)
            {
                audio = audio.Slice(audio.Length - _primaryPcmRing.Length);
                writtenStart = range.EndSampleExclusive - _primaryPcmRing.Length;
                _primaryRetainedStart = writtenStart;
                if (writtenStart > _primaryPoppedEnd)
                {
                    _primarySegmentStart = writtenStart;
                    _primaryPoppedEnd = writtenStart;
                    _ingressPrimaryGen++;
                    _primaryResetPending = true;
                    timelineReset = true;
                }
            }
            else
            {
                writtenStart = range.StartSample;
            }

            CopyInRing(_primaryPcmRing, audio, writtenStart);
            _primaryRawEnd = range.EndSampleExclusive;
            long retentionFloor = _primaryRawEnd - _primaryPcmRing.Length;
            if (_primaryRetainedStart < retentionFloor)
                _primaryRetainedStart = retentionFloor;
            if (_primaryPoppedEnd < _primaryRetainedStart)
            {
                _primarySegmentStart = Math.Max(_primarySegmentStart, _primaryRetainedStart);
                _primaryPoppedEnd = _primaryRetainedStart;
                _ingressPrimaryGen++;
                _primaryResetPending = true;
                timelineReset = true;
            }

            _qualityRing.StampRender(writtenStart, _primaryRawEnd, renderRms);
            _qualityRing.ApplyPending(_primaryEpoch, _primaryRetainedStart, _primaryRawEnd);
            _diagnostics.RecordAppendedFrame();

            streamEpoch = _primaryEpoch;
            retainedStart = _primaryRetainedStart;
            rawEnd = _primaryRawEnd;

            int activeChunk = _playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples;
            long unpopped = _primaryRawEnd - _primaryPoppedEnd;
            bool flushDue = _flushTargetEpoch == _primaryEpoch && _flushTargetSample > _primaryPoppedEnd && unpopped > 0;
            // In AudioFrameRouter.RouteDuplexFrame, OnSpeakerCapture runs right before OnRenderReference
            // (which feeds Linear-AEC for the same frame). Deferring wake by 1 paired frame lets batch=2
            // hit the pinned (batch=2, T=8/12) OrtIoBinding hot slots deterministically.
            bool waitPairedLinear = !flushDue
                && _playbackActive
                && _hasLinearStream
                && _linearEpoch == _primaryEpoch
                && _linearRawEnd < _primaryRawEnd
                && (_primaryRawEnd - _linearRawEnd) <= Math.Min(audio.Length, _policy.StepSamples);
            if (!waitPairedLinear && (unpopped >= activeChunk || flushDue))
                _wakeEvent.Set();
        }

        NotifyAudioProgress(streamEpoch, rawEnd);
        return true;
    }

    public void RecordNearEndQuality(in SpeakerNearEndFrameQuality quality)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
            return;
        if (quality.EndSampleExclusive <= quality.StartSample || quality.StreamEpoch <= 0)
            return;

        lock (_ingressLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
                return;
            _qualityRing.RecordNearEndQuality(in quality, _hasPrimaryStream, _primaryEpoch, _primaryRetainedStart, _primaryRawEnd);
        }
    }

    public void RecordLinearAecAudio(long streamEpoch, long startSample, long endSampleExclusive, ReadOnlySpan<float> audio, bool isConverged)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping || !_playbackActive)
            return;
        if (streamEpoch <= 0 || endSampleExclusive <= startSample)
            return;

        lock (_ingressLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping || !_playbackActive)
                return;
            if (_hasPrimaryStream && streamEpoch < _primaryEpoch)
                return;

            if (!isConverged || audio.IsEmpty)
            {
                if (_hasLinearStream)
                    InvalidateLinearLocked(startSample);
                _qualityRing.StampLinearAec(startSample, endSampleExclusive, isConverged: false);
                if (_hasPrimaryStream && _primaryEpoch == streamEpoch && (_primaryRawEnd - _primaryPoppedEnd) >= _policy.PlaybackChunkSamples)
                    _wakeEvent.Set();
                return;
            }

            int copyLen = (int)Math.Min(audio.Length, endSampleExclusive - startSample);
            if (copyLen <= 0)
                return;

            long writtenEnd = startSample + copyLen;
            if (!_hasLinearStream || _linearEpoch != streamEpoch || startSample != _linearRawEnd)
            {
                _hasLinearStream = true;
                _linearEpoch = streamEpoch;
                _linearRetainedStart = startSample;
                _linearRawEnd = startSample;
                _linearPoppedEnd = startSample;
                _ingressLinearGen++;
                _linearResetPending = true;
                lock (_ringLock)
                {
                    _linearFrameRing.Clear();
                    _encodedLinearGen = _ingressLinearGen;
                    _encodedLinearWatermark = startSample;
                }
            }

            ReadOnlySpan<float> slice = audio.Slice(0, copyLen);
            long writtenStart = startSample;
            if (slice.Length >= _linearPcmRing.Length)
            {
                slice = slice.Slice(slice.Length - _linearPcmRing.Length);
                writtenStart = writtenEnd - _linearPcmRing.Length;
                _linearRetainedStart = writtenStart;
                if (writtenStart > _linearPoppedEnd)
                {
                    _linearPoppedEnd = writtenStart;
                    _ingressLinearGen++;
                    _linearResetPending = true;
                }
            }

            CopyInRing(_linearPcmRing, slice, writtenStart);
            _linearRawEnd = writtenEnd;
            long floor = _linearRawEnd - _linearPcmRing.Length;
            if (_linearRetainedStart < floor)
                _linearRetainedStart = floor;
            if (_linearPoppedEnd < _linearRetainedStart)
            {
                _linearPoppedEnd = _linearRetainedStart;
                _ingressLinearGen++;
                _linearResetPending = true;
            }

            _qualityRing.StampLinearAec(writtenStart, writtenEnd, isConverged: true);
            bool linearReady = (_linearRawEnd - _linearPoppedEnd) >= _policy.PlaybackChunkSamples;
            bool primaryReady = _hasPrimaryStream && _linearEpoch == _primaryEpoch && (_primaryRawEnd - _primaryPoppedEnd) >= _policy.PlaybackChunkSamples;
            if (linearReady || primaryReady)
                _wakeEvent.Set();
        }
    }

    public void RequestFlush(long streamEpoch, long targetEndSample)
    {
        if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
            return;

        lock (_ingressLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
                return;
            if (!_hasPrimaryStream || _primaryEpoch != streamEpoch)
                return;
            if (_flushTargetEpoch != streamEpoch || targetEndSample > _flushTargetSample)
            {
                _flushTargetEpoch = streamEpoch;
                _flushTargetSample = targetEndSample;
            }
            if (_primaryRawEnd > _primaryPoppedEnd)
                _wakeEvent.Set();
        }
    }

    public void ScheduleRenderCompetitor(long streamEpoch, float[] pooledRenderAudio, int length)
    {
        if (pooledRenderAudio is null)
            return;
        if (length <= 0 || length > pooledRenderAudio.Length || Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
        {
            ArrayPool<float>.Shared.Return(pooledRenderAudio);
            return;
        }

        float[]? superseded = null;
        lock (_ingressLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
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
        if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping || endSampleExclusive <= startSample)
            return;

        lock (_ingressLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
                return;
            _hasPendingEchoComp = true;
            _pendingEchoCompEpoch = streamEpoch;
            _pendingEchoCompStart = startSample;
            _pendingEchoCompEnd = endSampleExclusive;
            _wakeEvent.Set();
        }
    }

    public StreamingLaneBounds GetBounds()
    {
        lock (_ingressLock)
        {
            bool hasStream = _hasPrimaryStream;
            long epoch = _primaryEpoch;
            long segStart = _primarySegmentStart;
            long retStart = _primaryRetainedStart;
            long rawEnd = _primaryRawEnd;
            int primaryGen = _ingressPrimaryGen;
            int linearGen = _ingressLinearGen;
            bool hasLinear = _hasLinearStream && _linearEpoch == epoch;
            bool started = IsStarted;

            long encodedWatermark;
            lock (_ringLock)
                encodedWatermark = _encodedEpoch == epoch && _encodedPrimaryGen == primaryGen ? _encodedWatermark : segStart;

            return new StreamingLaneBounds(hasStream, epoch, segStart, retStart, rawEnd, encodedWatermark, primaryGen, linearGen, hasLinear, started);
        }
    }

    /// <summary>
    /// Pools an embedding (and optional 0%-overlap H1/H2 halves) over <c>[poolStart, poolEnd)</c>
    /// from the live streaming frame rings and near-end quality metadata.
    /// Acquires <c>_ingressLock</c> then <c>_ringLock</c> briefly to snapshot metadata and steps;
    /// runs double-precision ASTP + head projection completely outside locks.
    /// </summary>
    public StreamingPoolResult PoolInterval(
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
        int maxSteps = _primaryFrameRing.CapacitySteps;
        int[] primarySlots = ArrayPool<int>.Shared.Rent(maxSteps);
        int[] linearSlots = ArrayPool<int>.Shared.Rent(maxSteps);
        int[] keptSlots = ArrayPool<int>.Shared.Rent(maxSteps);
        try
        {
            bool useLinear = false;
            int totalActiveSteps = 0;
            int echoMaskedSteps = 0;
            int keptCount = 0;
            int renderActiveKept = 0;
            double nearEndProbSum = 0;
            int nearEndProbCount = 0;
            double qualityQSum = 0;
            long firstKeptStart = long.MaxValue;
            long lastKeptEnd = long.MinValue;
            int h1Count = 0;
            int h2Start = 0;
            int h2Count = 0;

            int dim = _encoder.FrameEmbeddingDim;
            float[]? keptH = null;
            float[]? keptW = null;
            try
            {
                lock (_ingressLock)
                {
                    lock (_ringLock)
                    {
                        int primaryCount = _primaryFrameRing.CollectMatchingSlots(
                            streamEpoch,
                            poolStart,
                            poolEnd,
                            primarySlots.AsSpan(0, maxSteps),
                            out int primaryGen,
                            out _);
                        if (primaryCount > 0 && (!_hasPrimaryStream || _primaryEpoch != streamEpoch || primaryGen != _ingressPrimaryGen))
                            primaryCount = 0;

                        bool tryLinear = preferLinearAec && primaryCount > 0 && _hasLinearStream && _linearEpoch == streamEpoch;
                        int linearCount = 0;
                        if (tryLinear)
                        {
                            linearCount = _linearFrameRing.CollectMatchingSlots(
                                streamEpoch,
                                poolStart,
                                poolEnd,
                                linearSlots.AsSpan(0, maxSteps),
                                out int linearGen,
                                out _);
                            bool linearFresh = linearGen == _ingressLinearGen
                                && _encodedLinearGen == _ingressLinearGen
                                && _encodedLinearWatermark >= poolEnd - _policy.PlaybackChunkSamples;
                            float coverage = linearCount / (float)primaryCount;
                            tryLinear = linearFresh && linearCount >= minPooledSteps && coverage >= _policy.Scoring.LinearAecMinCoverageRatio;
                        }

                        StreamingFrameRing chosenRing = _primaryFrameRing;
                        if (tryLinear)
                        {
                            FilterStepsLocked(
                                _linearFrameRing,
                                linearSlots.AsSpan(0, linearCount),
                                useNearEndMask,
                                requireLinearConverged: true,
                                keptSlots,
                                out keptCount,
                                out totalActiveSteps,
                                out echoMaskedSteps,
                                out renderActiveKept,
                                out nearEndProbSum,
                                out nearEndProbCount,
                                out qualityQSum,
                                out firstKeptStart,
                                out lastKeptEnd);
                            if (keptCount >= minPooledSteps)
                            {
                                useLinear = true;
                                chosenRing = _linearFrameRing;
                            }
                        }

                        if (!useLinear)
                        {
                            FilterStepsLocked(
                                _primaryFrameRing,
                                primarySlots.AsSpan(0, primaryCount),
                                useNearEndMask,
                                requireLinearConverged: false,
                                keptSlots,
                                out keptCount,
                                out totalActiveSteps,
                                out echoMaskedSteps,
                                out renderActiveKept,
                                out nearEndProbSum,
                                out nearEndProbCount,
                                out qualityQSum,
                                out firstKeptStart,
                                out lastKeptEnd);
                            chosenRing = _primaryFrameRing;
                        }

                        if (keptCount >= minPooledSteps)
                        {
                            int hwLen = checked(keptCount * dim);
                            keptH = ArrayPool<float>.Shared.Rent(hwLen);
                            keptW = ArrayPool<float>.Shared.Rent(hwLen);
                            for (int i = 0; i < keptCount; i++)
                            {
                                int slot = keptSlots[i];
                                chosenRing.GetStepH(slot).CopyTo(keptH.AsSpan(i * dim, dim));
                                chosenRing.GetStepW(slot).CopyTo(keptW.AsSpan(i * dim, dim));
                            }

                            if (keptCount >= halfSplitMinSteps)
                                ComputeZeroOverlapHalfSplitLocked(chosenRing, keptSlots.AsSpan(0, keptCount), out h1Count, out h2Start, out h2Count);
                        }
                    }
                }

                float meanQ = keptCount > 0 ? (float)(qualityQSum / keptCount) : 0f;
                float meanNearEnd = nearEndProbCount > 0 ? (float)(nearEndProbSum / nearEndProbCount) : float.NaN;
                float renderRatio = keptCount > 0 ? renderActiveKept / (float)keptCount : 0f;
                SpeakerSampleRange range = keptCount > 0 && lastKeptEnd > firstKeptStart
                    ? new SpeakerSampleRange(firstKeptStart, lastKeptEnd)
                    : SpeakerSampleRange.Empty;

                if (keptH is null || keptW is null || keptCount < minPooledSteps)
                {
                    return new StreamingPoolResult(
                        HasEmbedding: false,
                        HasHalfSplit: false,
                        EffectiveSteps: keptCount,
                        TotalActiveSteps: totalActiveSteps,
                        EchoMaskedSteps: echoMaskedSteps,
                        MeanQualityQ: meanQ,
                        MeanNearEndProbability: meanNearEnd,
                        RenderActiveRatio: renderRatio,
                        UsedLinearAec: useLinear,
                        EvidenceRange: range);
                }

                bool hasFull = StreamingIntervalPooler.PoolAndProject(
                    _encoder,
                    keptH.AsSpan(0, keptCount * dim),
                    keptW.AsSpan(0, keptCount * dim),
                    keptCount,
                    dstFullEmbedding);

                bool hasHalves = false;
                if (hasFull && h1Count > 0 && h2Count > 0 && !dstHalf1Embedding.IsEmpty && !dstHalf2Embedding.IsEmpty)
                {
                    bool ok1 = StreamingIntervalPooler.PoolAndProject(
                        _encoder,
                        keptH.AsSpan(0, h1Count * dim),
                        keptW.AsSpan(0, h1Count * dim),
                        h1Count,
                        dstHalf1Embedding);
                    bool ok2 = ok1 && StreamingIntervalPooler.PoolAndProject(
                        _encoder,
                        keptH.AsSpan(h2Start * dim, h2Count * dim),
                        keptW.AsSpan(h2Start * dim, h2Count * dim),
                        h2Count,
                        dstHalf2Embedding);
                    hasHalves = ok2;
                }

                return new StreamingPoolResult(
                    HasEmbedding: hasFull,
                    HasHalfSplit: hasHalves,
                    EffectiveSteps: keptCount,
                    TotalActiveSteps: totalActiveSteps,
                    EchoMaskedSteps: echoMaskedSteps,
                    MeanQualityQ: meanQ,
                    MeanNearEndProbability: meanNearEnd,
                    RenderActiveRatio: renderRatio,
                    UsedLinearAec: useLinear,
                    EvidenceRange: range);
            }
            finally
            {
                if (keptW is not null)
                    ArrayPool<float>.Shared.Return(keptW);
                if (keptH is not null)
                    ArrayPool<float>.Shared.Return(keptH);
            }
        }
        finally
        {
            ArrayPool<int>.Shared.Return(keptSlots);
            ArrayPool<int>.Shared.Return(linearSlots);
            ArrayPool<int>.Shared.Return(primarySlots);
        }
    }

    public Task WaitForAudioTarget(long streamEpoch, long targetEndSample, CancellationToken cancellationToken = default)
    {
        if (cancellationToken.IsCancellationRequested)
            return Task.FromCanceled(cancellationToken);

        TaskCompletionSource tcs;
        AudioTargetWaiter waiter;
        lock (_ingressLock)
        {
            if (Volatile.Read(ref _disposed) != 0 || !_started || _stopping)
                return Task.CompletedTask;
            if (_hasPrimaryStream && (_primaryEpoch != streamEpoch || _primaryRawEnd >= targetEndSample))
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

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        bool canDisposeResources;
        lock (_lifecycleLock)
        {
            Thread? thread = _workerThread;
            lock (_ingressLock)
            {
                _stopping = true;
                _started = false;
                _wakeEvent.Set();
            }

            bool exited = true;
            if (thread is not null && thread.IsAlive && thread != Thread.CurrentThread)
                exited = thread.Join(TimeSpan.FromSeconds(5));

            if (exited)
            {
                _workerThread = null;
                ResetState(resetWorkerStates: false);
                canDisposeResources = true;
            }
            else
            {
                _disposeResourcesOnWorkerExit = true;
                canDisposeResources = false;
                _logger.LogWarning("Streaming speaker worker still running on Dispose; deferring state disposal to worker exit.");
            }

            CancelAllWaiters();
        }

        if (canDisposeResources)
        {
            _primaryState.Dispose();
            _linearState.Dispose();
            _wakeEvent.Dispose();
        }
    }

    private void WorkerLoop()
    {
        int maxWorkSamples = Math.Max(_policy.SampleRate, Math.Max(_policy.ChunkSamples, _policy.PlaybackChunkSamples) * 4);
        int maxWorkSteps = maxWorkSamples / _policy.StepSamples + 4;
        int dim = _encoder.FrameEmbeddingDim;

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
        var echoSnap = new float[_policy.SampleRate];

        try
        {
            while (!_stopping)
            {
                try
                {
                    bool didWork = RunSingleIteration(pcm0, pcm1, h0, w0, q0, rms0, h1, w1, q1, rms1, echoSnap);
                    if (!didWork && !_stopping)
                        _wakeEvent.WaitOne(25);
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "Streaming speaker worker iteration failed; resetting causal states.");
                    lock (_ingressLock)
                    {
                        _workerBusy = false;
                        _primaryResetPending = true;
                        _linearResetPending = true;
                        _ingressPrimaryGen++;
                        _ingressLinearGen++;
                    }
                    Thread.Sleep(5);
                }
            }
        }
        finally
        {
            lock (_ingressLock)
                _workerBusy = false;
            if (_disposeResourcesOnWorkerExit)
            {
                _primaryState.Dispose();
                _linearState.Dispose();
                _wakeEvent.Dispose();
            }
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
        float[] echoSnap)
    {
        int len0 = 0;
        long start0 = 0;
        long epoch0 = 0;
        int gen0 = 0;
        bool reset0 = false;
        long resetPrimaryStart = 0;

        int len1 = 0;
        long start1 = 0;
        long epoch1 = 0;
        int gen1 = 0;
        bool reset1 = false;
        long resetLinearStart = 0;

        float[]? renderCompPooled = null;
        int renderCompLen = 0;
        int echoCompLen = 0;

        lock (_ingressLock)
        {
            if (_primaryResetPending)
            {
                _primaryResetPending = false;
                reset0 = true;
                resetPrimaryStart = _primaryPoppedEnd;
            }
            if (_linearResetPending)
            {
                _linearResetPending = false;
                reset1 = true;
                resetLinearStart = _linearPoppedEnd;
            }

            int buf0 = reset0 ? 0 : _primaryState.BufferedSampleCount;
            int buf1 = reset1 ? 0 : _linearState.BufferedSampleCount;
            int activeChunk = _playbackActive ? _policy.PlaybackChunkSamples : _policy.ChunkSamples;
            long avail0 = _hasPrimaryStream ? _primaryRawEnd - _primaryPoppedEnd : 0;
            bool flushDue = _hasPrimaryStream && _flushTargetEpoch == _primaryEpoch && _flushTargetSample > _primaryPoppedEnd && avail0 > 0;

            bool primaryReady = _hasPrimaryStream && (avail0 >= activeChunk || flushDue);
            bool linearCandidate = _playbackActive
                && _hasLinearStream
                && _hasPrimaryStream
                && _linearEpoch == _primaryEpoch
                && (_linearRawEnd - _linearPoppedEnd) > 0;

            if (primaryReady)
            {
                int cap0 = (int)Math.Min(avail0, pcm0.Length);
                int steps0 = CountSteps(buf0 + cap0);
                int steps1 = 0;
                int cap1 = 0;
                if (linearCandidate)
                {
                    cap1 = (int)Math.Min(_linearRawEnd - _linearPoppedEnd, pcm1.Length);
                    steps1 = CountSteps(buf1 + cap1);
                }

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
                {
                    start0 = _primaryPoppedEnd;
                    epoch0 = _primaryEpoch;
                    gen0 = _ingressPrimaryGen;
                    CopyOutRing(_primaryPcmRing, pcm0.AsSpan(0, len0), start0);
                    _primaryPoppedEnd += len0;
                }
                if (len1 > 0)
                {
                    start1 = _linearPoppedEnd;
                    epoch1 = _linearEpoch;
                    gen1 = _ingressLinearGen;
                    CopyOutRing(_linearPcmRing, pcm1.AsSpan(0, len1), start1);
                    _linearPoppedEnd += len1;
                }
            }
            else if (linearCandidate && (_linearRawEnd - _linearPoppedEnd) >= _policy.PlaybackChunkSamples)
            {
                int cap1 = (int)Math.Min(_linearRawEnd - _linearPoppedEnd, pcm1.Length);
                int steps1 = CountSteps(buf1 + cap1);
                if (steps1 >= 1)
                {
                    len1 = Math.Min(cap1, ExactSamplesForSteps(steps1, buf1));
                    start1 = _linearPoppedEnd;
                    epoch1 = _linearEpoch;
                    gen1 = _ingressLinearGen;
                    CopyOutRing(_linearPcmRing, pcm1.AsSpan(0, len1), start1);
                    _linearPoppedEnd += len1;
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
                    if (!_hasPrimaryStream || compEpoch == _primaryEpoch)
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
                long validStart = Math.Max(_primaryRetainedStart, _primarySegmentStart);
                if (_hasPrimaryStream && _pendingEchoCompEpoch == _primaryEpoch && _pendingEchoCompStart >= validStart && _pendingEchoCompEnd <= _primaryRawEnd)
                {
                    long req = _pendingEchoCompEnd - _pendingEchoCompStart;
                    if (req > 0 && req <= echoSnap.Length)
                    {
                        echoCompLen = (int)req;
                        CopyOutRing(_primaryPcmRing, echoSnap.AsSpan(0, echoCompLen), _pendingEchoCompStart);
                    }
                }
            }

            if (len0 > 0 || len1 > 0 || renderCompPooled is not null || echoCompLen > 0)
                _workerBusy = true;
        }

        // Execute heavy 364KB cache clears outside _ingressLock (worker is sole owner of streaming states).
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

        if (len0 == 0 && len1 == 0 && renderCompPooled is null && echoCompLen == 0)
            return reset0 || reset1;

        try
        {
            ReadOnlySpan<float> prior = _deviceResidualPrior is { Length: > 0 } p ? p : ReadOnlySpan<float>.Empty;

            if (len0 > 0 && len1 > 0)
            {
                long t0 = Stopwatch.GetTimestamp();
                int emitted = _encoder.ProcessDualChunkBatch2(
                    pcm0.AsSpan(0, len0),
                    _primaryState,
                    pcm1.AsSpan(0, len1),
                    _linearState,
                    h0,
                    w0,
                    q0,
                    rms0,
                    h1,
                    w1,
                    q1,
                    rms1,
                    prior);
                _diagnostics.RecordInferenceCompleted(Stopwatch.GetTimestamp() - t0);

                long stepStart0 = _workerPrimaryNextStepSample;
                long stepStart1 = _workerLinearNextStepSample;
                _workerPrimaryNextStepSample += (long)emitted * _policy.StepSamples;
                _workerLinearNextStepSample += (long)emitted * _policy.StepSamples;

                CommitDualOutputs(
                    epoch0,
                    gen0,
                    stepStart0,
                    start0 + len0,
                    epoch1,
                    gen1,
                    stepStart1,
                    start1 + len1,
                    emitted,
                    h0,
                    w0,
                    q0,
                    rms0,
                    h1,
                    w1,
                    q1,
                    rms1);
                return true;
            }

            if (len0 > 0)
            {
                long t0 = Stopwatch.GetTimestamp();
                int emitted = _encoder.ProcessChunk(pcm0.AsSpan(0, len0), _primaryState, h0, w0, q0, rms0, prior);
                if (emitted > 0)
                    _diagnostics.RecordInferenceCompleted(Stopwatch.GetTimestamp() - t0);

                long stepStart0 = _workerPrimaryNextStepSample;
                _workerPrimaryNextStepSample += (long)emitted * _policy.StepSamples;

                CommitPrimaryOutput(epoch0, gen0, stepStart0, start0 + len0, emitted, h0, w0, q0, rms0);
                return true;
            }

            if (len1 > 0)
            {
                long t0 = Stopwatch.GetTimestamp();
                int emitted = _encoder.ProcessChunk(pcm1.AsSpan(0, len1), _linearState, h1, w1, q1, rms1, prior);
                if (emitted > 0)
                    _diagnostics.RecordInferenceCompleted(Stopwatch.GetTimestamp() - t0);

                long stepStart1 = _workerLinearNextStepSample;
                _workerLinearNextStepSample += (long)emitted * _policy.StepSamples;

                CommitLinearOutput(epoch1, gen1, stepStart1, start1 + len1, emitted, h1, w1, q1, rms1);
                return true;
            }

            if (renderCompPooled is not null)
            {
                try
                {
                    TryExtractCompetitor(renderCompPooled.AsSpan(0, renderCompLen), isAcousticEcho: false);
                    PulseEvidenceChanged();
                }
                finally
                {
                    ArrayPool<float>.Shared.Return(renderCompPooled);
                }
                return true;
            }

            if (echoCompLen > 0)
            {
                TryExtractCompetitor(echoSnap.AsSpan(0, echoCompLen), isAcousticEcho: true);
                PulseEvidenceChanged();
                return true;
            }

            return false;
        }
        finally
        {
            lock (_ingressLock)
                _workerBusy = false;
        }
    }

    private void CommitPrimaryOutput(long epoch, int gen, long firstStepStart, long newFedEnd, int emitted, float[] h, float[] w, float[] q, float[] rms)
    {
        bool committed = false;
        lock (_ingressLock)
        {
            if (_hasPrimaryStream && _primaryEpoch == epoch && _ingressPrimaryGen == gen)
            {
                lock (_ringLock)
                {
                    if (emitted > 0)
                        _primaryFrameRing.AppendSteps(epoch, gen, firstStepStart, emitted, h, w, q, rms);
                    _encodedEpoch = epoch;
                    _encodedPrimaryGen = gen;
                    _encodedWatermark = newFedEnd;
                }
                committed = true;
            }
        }

        if (committed)
            PulseEvidenceChanged();
    }

    private void CommitLinearOutput(long epoch, int gen, long firstStepStart, long newFedEnd, int emitted, float[] h, float[] w, float[] q, float[] rms)
    {
        if (emitted <= 0)
            return;
        bool committed = false;
        lock (_ingressLock)
        {
            if (_hasLinearStream && _linearEpoch == epoch && _ingressLinearGen == gen)
            {
                lock (_ringLock)
                {
                    _linearFrameRing.AppendSteps(epoch, gen, firstStepStart, emitted, h, w, q, rms);
                    _encodedLinearGen = gen;
                    _encodedLinearWatermark = newFedEnd;
                }
                committed = true;
            }
        }
        if (committed)
            PulseEvidenceChanged();
    }

    private void CommitDualOutputs(
        long epoch0,
        int gen0,
        long firstStepStart0,
        long newFedEnd0,
        long epoch1,
        int gen1,
        long firstStepStart1,
        long newFedEnd1,
        int emitted,
        float[] h0,
        float[] w0,
        float[] q0,
        float[] rms0,
        float[] h1,
        float[] w1,
        float[] q1,
        float[] rms1)
    {
        bool committed = false;
        lock (_ingressLock)
        {
            bool primaryCurrent = _hasPrimaryStream && _primaryEpoch == epoch0 && _ingressPrimaryGen == gen0;
            bool linearCurrent = _hasLinearStream && _linearEpoch == epoch1 && _ingressLinearGen == gen1;
            if (primaryCurrent || linearCurrent)
            {
                lock (_ringLock)
                {
                    if (primaryCurrent)
                    {
                        if (emitted > 0)
                            _primaryFrameRing.AppendSteps(epoch0, gen0, firstStepStart0, emitted, h0, w0, q0, rms0);
                        _encodedEpoch = epoch0;
                        _encodedPrimaryGen = gen0;
                        _encodedWatermark = newFedEnd0;
                    }
                    if (linearCurrent && emitted > 0)
                    {
                        _linearFrameRing.AppendSteps(epoch1, gen1, firstStepStart1, emitted, h1, w1, q1, rms1);
                        _encodedLinearGen = gen1;
                        _encodedLinearWatermark = newFedEnd1;
                    }
                }
                committed = true;
            }
        }

        if (committed)
            PulseEvidenceChanged();
    }

    private void FilterStepsLocked(
        StreamingFrameRing ring,
        ReadOnlySpan<int> slots,
        bool useNearEndMask,
        bool requireLinearConverged,
        int[] keptSlots,
        out int keptCount,
        out int totalActiveSteps,
        out int echoMaskedSteps,
        out int renderActiveKept,
        out double nearEndProbSum,
        out int nearEndProbCount,
        out double qualityQSum,
        out long firstKeptStart,
        out long lastKeptEnd)
    {
        keptCount = 0;
        totalActiveSteps = 0;
        echoMaskedSteps = 0;
        renderActiveKept = 0;
        nearEndProbSum = 0;
        nearEndProbCount = 0;
        qualityQSum = 0;
        firstKeptStart = long.MaxValue;
        lastKeptEnd = long.MinValue;

        for (int i = 0; i < slots.Length; i++)
        {
            int slot = slots[i];
            long stepStart = ring.GetStepStartSample(slot);
            float stepRms = ring.GetStepRms(slot);
            if (!float.IsFinite(stepRms) || stepRms < _policy.MinFrameRms)
                continue;

            totalActiveSteps++;
            bool hasMeta = TryGetStepMetaLocked(stepStart, out bool isEchoMasked, out bool renderActive, out float nearEndProb, out bool linearConverged);
            if (requireLinearConverged && hasMeta && !linearConverged)
                continue;
            if (useNearEndMask && hasMeta && isEchoMasked)
            {
                echoMaskedSteps++;
                continue;
            }

            keptSlots[keptCount++] = slot;
            qualityQSum += ring.GetStepQualityQ(slot);
            if (stepStart < firstKeptStart)
                firstKeptStart = stepStart;
            long stepEnd = stepStart + _policy.StepSupportSamples;
            if (stepEnd > lastKeptEnd)
                lastKeptEnd = stepEnd;

            if (hasMeta)
            {
                if (renderActive)
                    renderActiveKept++;
                if (nearEndProb >= 0f)
                {
                    nearEndProbSum += nearEndProb;
                    nearEndProbCount++;
                }
            }
        }
    }

    private void ComputeZeroOverlapHalfSplitLocked(StreamingFrameRing ring, ReadOnlySpan<int> keptSlots, out int h1Count, out int h2Start, out int h2Count)
    {
        int count = keptSlots.Length;
        int mid = count / 2;
        if (mid <= 0 || count < 3)
        {
            h1Count = 0;
            h2Start = 0;
            h2Count = 0;
            return;
        }

        // Adjacent 20ms steps overlap by 240 samples (560 - 320); skip boundary step(s) so H1.supportEnd <= H2.supportStart (strict 0%-overlap).
        long h1SupportEnd = ring.GetStepStartSample(keptSlots[mid - 1]) + _policy.StepSupportSamples;
        int s2 = mid;
        while (s2 < count && ring.GetStepStartSample(keptSlots[s2]) < h1SupportEnd)
            s2++;

        int c2 = count - s2;
        if (c2 <= 0)
        {
            h1Count = 0;
            h2Start = 0;
            h2Count = 0;
            return;
        }

        h1Count = mid;
        h2Start = s2;
        h2Count = c2;
    }

    private void TryExtractCompetitor(ReadOnlySpan<float> pcm, bool isAcousticEcho)
    {
        if (pcm.Length < _policy.StepSupportSamples)
            return;
        try
        {
            ReadOnlySpan<float> prior = _deviceResidualPrior is { Length: > 0 } p ? p : ReadOnlySpan<float>.Empty;
            float[] emb = _encoder.ExtractUtteranceEmbedding(pcm, default, prior);
            if (emb is { Length: > 0 } && SpeakerEmbeddingMath.IsFiniteNonZero(emb))
                _competitors.ObservePrototype(emb, isAcousticEcho);
        }
        catch (ArgumentException ex)
        {
            _logger.LogTrace(ex, "TTS competitor extraction skipped (degenerate audio, isAcousticEcho={IsAcousticEcho}).", isAcousticEcho);
        }
        catch (ObjectDisposedException)
        {
        }
    }

    private bool TryGetStepMetaLocked(long stepStart, out bool isEchoMasked, out bool renderActive, out float nearEndProbability, out bool linearConverged)
    {
        // Step k covers full 35ms support [stepStart, stepStart + 560), spanning four 10ms quality frames.
        int shift = _policy.FrameShiftSamples;
        int halfShift = shift / 2;
        long supportEnd = stepStart + _policy.StepSupportSamples;
        float minProb = _policy.Scoring.NearEndMaskMinProbability;
        float renderTh = _policy.Scoring.RenderActiveRms;

        int found = 0;
        int maskedCount = 0;
        bool anyEchoLike = false;
        bool anyNearEnd = false;
        bool anyRender = false;
        int linearMetaCount = 0;
        float pSum = 0f;
        int pCount = 0;

        for (long sample = stepStart + halfShift; sample < supportEnd; sample += shift)
        {
            if (!_qualityRing.TryGetFrameMeta(sample, out NearEndQualityRing.FrameMeta m))
                continue;

            found++;
            if (NearEndQualityRing.IsEchoMasked(in m, minProb, renderTh))
                maskedCount++;
            if (NearEndQualityRing.IsEchoLike(in m))
                anyEchoLike = true;
            if (NearEndQualityRing.IsNearEndSpeech(in m))
                anyNearEnd = true;
            if (m.RenderRms >= renderTh)
                anyRender = true;
            if (NearEndQualityRing.HasLinearAec(in m))
                linearMetaCount++;
            if (NearEndQualityRing.HasDtd(in m) && m.NearEndProbability >= 0f)
            {
                pSum += m.NearEndProbability;
                pCount++;
            }
        }

        if (found == 0)
        {
            isEchoMasked = false;
            renderActive = false;
            nearEndProbability = -1f;
            linearConverged = true;
            return false;
        }

        isEchoMasked = maskedCount == found || (anyEchoLike && !anyNearEnd);
        renderActive = anyRender;
        nearEndProbability = pCount > 0 ? pSum / pCount : -1f;
        linearConverged = linearMetaCount == found;
        return true;
    }

    private void ClearBothRingsLocked(long epoch, int primaryGen, long startSample)
    {
        _hasLinearStream = false;
        _linearEpoch = 0;
        _linearRetainedStart = 0;
        _linearRawEnd = 0;
        _linearPoppedEnd = 0;
        _ingressLinearGen++;
        _linearResetPending = true;

        lock (_ringLock)
        {
            _primaryFrameRing.Clear();
            _linearFrameRing.Clear();
            _encodedEpoch = epoch;
            _encodedPrimaryGen = primaryGen;
            _encodedWatermark = startSample;
            _encodedLinearGen = _ingressLinearGen;
            _encodedLinearWatermark = startSample;
        }
    }

    private void InvalidateLinearLocked(long startSample)
    {
        _hasLinearStream = false;
        _linearEpoch = 0;
        _linearRetainedStart = 0;
        _linearRawEnd = 0;
        _linearPoppedEnd = 0;
        _ingressLinearGen++;
        _linearResetPending = true;

        lock (_ringLock)
        {
            _linearFrameRing.Clear();
            _encodedLinearGen = _ingressLinearGen;
            _encodedLinearWatermark = startSample;
        }
    }

    private int CountSteps(int totalSamples)
    {
        if (totalSamples < _policy.FrameLengthSamples)
            return 0;
        int frames = (totalSamples - _policy.FrameLengthSamples) / _policy.FrameShiftSamples + 1;
        return frames / 2;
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
        TaskCompletionSource? single = null;
        TaskCompletionSource[]? rented = null;
        int readyCount = 0;
        lock (_signalLock)
        {
            for (int i = _audioWaiters.Count - 1; i >= 0; i--)
            {
                AudioTargetWaiter w = _audioWaiters[i];
                if (w.StreamEpoch != streamEpoch || rawEnd >= w.TargetEndSample)
                {
                    _audioWaiters.RemoveAt(i);
                    if (readyCount == 0 && single is null)
                    {
                        single = w.Tcs;
                        readyCount = 1;
                    }
                    else
                    {
                        if (rented is null)
                        {
                            rented = ArrayPool<TaskCompletionSource>.Shared.Rent(Math.Max(4, _audioWaiters.Count + 2));
                            rented[0] = single!;
                            single = null;
                        }
                        if (readyCount == rented.Length)
                        {
                            TaskCompletionSource[] bigger = ArrayPool<TaskCompletionSource>.Shared.Rent(rented.Length * 2);
                            Array.Copy(rented, bigger, readyCount);
                            ArrayPool<TaskCompletionSource>.Shared.Return(rented, clearArray: true);
                            rented = bigger;
                        }
                        rented[readyCount++] = w.Tcs;
                    }
                }
            }
        }

        if (single is not null)
        {
            single.TrySetResult();
        }
        else if (rented is not null)
        {
            try
            {
                for (int i = 0; i < readyCount; i++)
                    rented[i].TrySetResult();
            }
            finally
            {
                ArrayPool<TaskCompletionSource>.Shared.Return(rented, clearArray: true);
            }
        }
    }

    private void CancelAllWaiters()
    {
        TaskCompletionSource sig;
        List<TaskCompletionSource> waiters;
        lock (_signalLock)
        {
            sig = _evidenceSignal;
            _evidenceSignal = CreateSignal();
            waiters = _audioWaiters.Select(static w => w.Tcs).ToList();
            _audioWaiters.Clear();
        }
        sig.TrySetResult();
        for (int i = 0; i < waiters.Count; i++)
            waiters[i].TrySetResult();
    }

    private void ResetState(bool resetWorkerStates)
    {
        float[]? pendingRender = null;
        lock (_ingressLock)
        {
            _hasPrimaryStream = false;
            _primaryEpoch = 0;
            _primarySegmentStart = 0;
            _primaryRetainedStart = 0;
            _primaryRawEnd = 0;
            _primaryPoppedEnd = 0;
            _ingressPrimaryGen++;
            _primaryResetPending = true;
            _flushTargetEpoch = 0;
            _flushTargetSample = 0;

            _hasLinearStream = false;
            _linearEpoch = 0;
            _linearRetainedStart = 0;
            _linearRawEnd = 0;
            _linearPoppedEnd = 0;
            _ingressLinearGen++;
            _linearResetPending = true;

            _hasPendingRenderComp = false;
            pendingRender = _pendingRenderCompPooled;
            _pendingRenderCompPooled = null;
            _pendingRenderCompLength = 0;
            _hasPendingEchoComp = false;
            _qualityRing.ResetFrames();
            _qualityRing.ResetPending();

            lock (_ringLock)
            {
                _primaryFrameRing.Clear();
                _linearFrameRing.Clear();
                _encodedEpoch = 0;
                _encodedWatermark = 0;
                _encodedPrimaryGen = 0;
                _encodedLinearGen = 0;
                _encodedLinearWatermark = 0;
            }
        }

        if (pendingRender is not null)
            ArrayPool<float>.Shared.Return(pendingRender);

        if (resetWorkerStates)
        {
            _primaryState.Reset();
            _linearState.Reset();
            _workerPrimaryNextStepSample = 0;
            _workerLinearNextStepSample = 0;
        }
    }

    private static void CopyInRing(float[] ring, ReadOnlySpan<float> src, long startSample)
    {
        int cap = ring.Length;
        int pos = Mod(startSample, cap);
        int first = Math.Min(src.Length, cap - pos);
        src.Slice(0, first).CopyTo(ring.AsSpan(pos, first));
        if (first < src.Length)
            src.Slice(first).CopyTo(ring.AsSpan(0, src.Length - first));
    }

    private static void CopyOutRing(float[] ring, Span<float> dst, long startSample)
    {
        int cap = ring.Length;
        int pos = Mod(startSample, cap);
        int first = Math.Min(dst.Length, cap - pos);
        ring.AsSpan(pos, first).CopyTo(dst.Slice(0, first));
        if (first < dst.Length)
            ring.AsSpan(0, dst.Length - first).CopyTo(dst.Slice(first));
    }

    private static int Mod(long value, int modulus)
    {
        int rem = (int)(value % modulus);
        return rem < 0 ? rem + modulus : rem;
    }

    private static TaskCompletionSource CreateSignal() => new(TaskCreationOptions.RunContinuationsAsynchronously);

    private readonly record struct AudioTargetWaiter(long StreamEpoch, long TargetEndSample, TaskCompletionSource Tcs);
}
