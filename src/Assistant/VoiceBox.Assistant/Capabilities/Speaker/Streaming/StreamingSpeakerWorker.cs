using System.Buffers;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Capabilities.Speaker.Diagnostics;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.Speaker.State;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;

namespace VoiceBox.Assistant.Capabilities.Speaker.Streaming;

/// <summary>
/// 实时因果流式声纹后台推理工作器：独占后台 OS 线程、因果编码器状态（主通道 + 线性 AEC 通道）、
/// 唤醒信号量与锁外复用的工作缓冲，配合 <see cref="StreamingSpeakerLane"/> 严守
/// <c>_lifecycleLock(0) -&gt; _stateLock(1) -&gt; _signalLock(2)</c> 锁序与延迟资源释放契约。
/// </summary>
internal sealed class StreamingSpeakerWorker
{
    private readonly StreamingSpeakerLane _lane;
    private readonly IStreamingSpeakerService _encoder;
    private readonly SpeakerDecisionPolicy _policy;
    private readonly SpeakerCompetitorBank _competitors;
    private readonly SpeakerVerificationDiagnostics _diagnostics;
    private readonly TimeProvider _timeProvider;
    private readonly ILogger _logger;

    private readonly IStreamingSpeakerState _primaryState;
    private readonly IStreamingSpeakerState _linearState;
    private readonly AutoResetEvent _wakeEvent;

    private Thread? _workerThread;
    private long _workerPrimaryNextStepSample;
    private long _workerLinearNextStepSample;

    public StreamingSpeakerWorker(
        StreamingSpeakerLane lane,
        IStreamingSpeakerService encoder,
        SpeakerDecisionPolicy policy,
        SpeakerCompetitorBank competitors,
        SpeakerVerificationDiagnostics diagnostics,
        TimeProvider timeProvider,
        ILogger logger)
    {
        _lane = lane ?? throw new ArgumentNullException(nameof(lane));
        _encoder = encoder ?? throw new ArgumentNullException(nameof(encoder));
        _policy = policy ?? throw new ArgumentNullException(nameof(policy));
        _competitors = competitors ?? throw new ArgumentNullException(nameof(competitors));
        _diagnostics = diagnostics ?? throw new ArgumentNullException(nameof(diagnostics));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));

        IStreamingSpeakerState? primaryState = null;
        IStreamingSpeakerState? linearState = null;
        AutoResetEvent? wakeEvent = null;
        try
        {
            primaryState = encoder.CreateState();
            linearState = encoder.CreateState();
            wakeEvent = new AutoResetEvent(false);
        }
        catch
        {
            wakeEvent?.Dispose();
            linearState?.Dispose();
            primaryState?.Dispose();
            throw;
        }

        _primaryState = primaryState;
        _linearState = linearState;
        _wakeEvent = wakeEvent;
    }

    public bool IsThreadAlive => _workerThread is { IsAlive: true };

    public bool HasThread => _workerThread is not null;

    public void SignalWake() => _wakeEvent.Set();

    public void ResetStates()
    {
        _primaryState.Reset();
        _linearState.Reset();
        _workerPrimaryNextStepSample = 0;
        _workerLinearNextStepSample = 0;
    }

    public void StartThread()
    {
        _workerThread = new Thread(WorkerLoop)
        {
            Name = "voicebox-speaker-stream-lane",
            IsBackground = true,
        };
        _workerThread.Start();
    }

    public bool JoinThread(TimeSpan timeout)
    {
        Thread? thread = _workerThread;
        bool exited = thread is null || !thread.IsAlive || thread == Thread.CurrentThread || thread.Join(timeout);
        if (exited)
            _workerThread = null;
        return exited;
    }

    public void DisposeResources()
    {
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
            while (!_lane.IsStopping)
            {
                try
                {
                    if (!RunSingleIteration(pcm0, pcm1, h0, w0, q0, rms0, h1, w1, q1, rms1, echoEmb) && !_lane.IsStopping)
                        _wakeEvent.WaitOne(25);
                }
                catch (Exception ex)
                {
                    _logger.LogWarning(ex, "Streaming speaker worker iteration failed; resetting causal states.");
                    _lane.OnWorkerIterationFailed();
                    if (!_lane.IsStopping)
                        _wakeEvent.WaitOne(5);
                }
            }
        }
        finally
        {
            _lane.OnWorkerThreadExiting();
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
        WorkBatch work = _lane.DequeueWorkBatch(_primaryState, _linearState, pcm0, pcm1);

        if (work.ResetPrimary)
        {
            _primaryState.Reset();
            _workerPrimaryNextStepSample = work.ResetPrimaryStart;
        }

        if (work.ResetLinear)
        {
            _linearState.Reset();
            _workerLinearNextStepSample = work.ResetLinearStart;
        }

        if (work.Len0 == 0 && work.Len1 == 0 && work.RenderCompPooled is null && !work.RunEchoComp)
            return work.ResetPrimary || work.ResetLinear;

        try
        {
            if (work.Len0 > 0 && work.Len1 > 0)
            {
                long t0 = _timeProvider.GetTimestamp();
                int emitted = _encoder.ProcessDualChunk(
                    pcm0.AsSpan(0, work.Len0),
                    _primaryState,
                    pcm1.AsSpan(0, work.Len1),
                    _linearState,
                    new StreamingSpeakerChunkOutput(h0, w0, q0, rms0),
                    new StreamingSpeakerChunkOutput(h1, w1, q1, rms1));
                _diagnostics.RecordInferenceCompleted(_timeProvider.GetTimestamp() - t0);

                long stepStart0 = _workerPrimaryNextStepSample;
                long stepStart1 = _workerLinearNextStepSample;
                _workerPrimaryNextStepSample += (long)emitted * _policy.StepSamples;
                _workerLinearNextStepSample += (long)emitted * _policy.StepSamples;
                _lane.CommitWorkerOutputs(
                    hasPrimary: true,
                    work.Epoch0,
                    work.Gen0,
                    stepStart0,
                    work.Start0 + work.Len0,
                    emitted,
                    h0,
                    w0,
                    q0,
                    rms0,
                    hasLinear: true,
                    work.Epoch1,
                    work.Gen1,
                    stepStart1,
                    work.Start1 + work.Len1,
                    emitted,
                    h1,
                    w1,
                    q1,
                    rms1);
                return true;
            }

            if (work.Len0 > 0)
            {
                long t0 = _timeProvider.GetTimestamp();
                int emitted = _encoder.ProcessChunk(pcm0.AsSpan(0, work.Len0), _primaryState, new StreamingSpeakerChunkOutput(h0, w0, q0, rms0));
                if (emitted > 0)
                    _diagnostics.RecordInferenceCompleted(_timeProvider.GetTimestamp() - t0);

                long stepStart0 = _workerPrimaryNextStepSample;
                _workerPrimaryNextStepSample += (long)emitted * _policy.StepSamples;
                _lane.CommitWorkerOutputs(
                    hasPrimary: true,
                    work.Epoch0,
                    work.Gen0,
                    stepStart0,
                    work.Start0 + work.Len0,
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

            if (work.Len1 > 0)
            {
                long t0 = _timeProvider.GetTimestamp();
                int emitted = _encoder.ProcessChunk(pcm1.AsSpan(0, work.Len1), _linearState, new StreamingSpeakerChunkOutput(h1, w1, q1, rms1));
                if (emitted > 0)
                    _diagnostics.RecordInferenceCompleted(_timeProvider.GetTimestamp() - t0);

                long stepStart1 = _workerLinearNextStepSample;
                _workerLinearNextStepSample += (long)emitted * _policy.StepSamples;
                _lane.CommitWorkerOutputs(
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
                    work.Epoch1,
                    work.Gen1,
                    stepStart1,
                    work.Start1 + work.Len1,
                    emitted,
                    h1,
                    w1,
                    q1,
                    rms1);
                return true;
            }

            if (work.RenderCompPooled is not null)
            {
                try { TryExtractRenderCompetitor(work.RenderCompPooled.AsSpan(0, work.RenderCompLen)); }
                finally { ArrayPool<float>.Shared.Return(work.RenderCompPooled); }
                return true;
            }

            if (work.RunEchoComp)
            {
                int minEchoSteps = Math.Max(1, _policy.Scoring.MinPooledSpeechSamples / _policy.StepSamples);
                if (_lane.TryPoolEchoEmbedding(work.EchoCompEpoch, work.EchoCompStart, work.EchoCompEnd, minEchoSteps, echoEmb)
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
            _lane.ClearWorkerBusy();
        }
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

    internal readonly record struct WorkBatch(
        bool ResetPrimary,
        long ResetPrimaryStart,
        bool ResetLinear,
        long ResetLinearStart,
        int Len0,
        long Epoch0,
        int Gen0,
        long Start0,
        int Len1,
        long Epoch1,
        int Gen1,
        long Start1,
        float[]? RenderCompPooled,
        int RenderCompLen,
        bool RunEchoComp,
        long EchoCompEpoch,
        long EchoCompStart,
        long EchoCompEnd);
}
