using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>
/// 渲染参考数据面路由器。仅在安装播放期打断检测器时注册。
/// 每帧通过 <see cref="IPlaybackBargeInDetector.ProcessFrame"/> 单锁批处理推帧、决策聚合、快照与声纹队列出队，
/// 释放 <c>_frameLock</c> 后再隔离转发声纹观测与汇报致命 DTD 故障（严守锁内零外部回调并修复 BUG-18）。
/// </summary>
internal sealed class RenderReferenceRouter
{
    private const int StackQualityCapacity = 32;
    private const int StackLinearHopCapacity = 8;
    private const int LinearHopSamples = 320;
    private const uint LinearAecSampleRate = 16000u;
    private static readonly TimeSpan DiagnosticLogInterval = TimeSpan.FromSeconds(1);

    private readonly RuntimeContext _runtime;
    private readonly IPlaybackBargeInDetector _detector;
    private readonly AecMetricsSampler _aecMetrics;
    private readonly PlaybackStartupGuard _playbackStartupGuard;
    private readonly int _bargeInMinDurationMs;
    private readonly float _bargeInMinRms;
    private readonly TimeSpan _activeNearEndWindow;
    private readonly ActiveNearEndConversationView _conversation;
    private readonly BargeInSessionCoordinator _nearEnd;
    private readonly VoiceAssistantBenchmarkProbe? _benchmarkProbe;
    private readonly ILogger _logger;
    private readonly PlaybackCoordinator _playback;
    private readonly ISpeakerVerifier? _speaker;
    private readonly uint _speakerSampleRate;
    private readonly TimeProvider _timeProvider;
    private readonly Lock _frameLock = new();
    private long _lastLinearSourceEpoch;
    private long _lastLinearSourceEnd;
    private long _lastLinearTargetEnd;
    private double _lastLinearCoordinateScale;
    private long _lastNearEndDiagnosticTimestamp;
    private int _nearEndDiagnosticLogged;

    public RenderReferenceRouter(
        RuntimeContext runtime,
        IPlaybackBargeInDetector detector,
        AecMetricsSampler aecMetrics,
        PlaybackStartupGuard playbackStartupGuard,
        ActiveNearEndConversationView conversation,
        BargeInSessionCoordinator nearEnd,
        PlaybackCoordinator playback,
        ISpeakerVerifier? speaker = null,
        VoiceAssistantBenchmarkProbe? benchmarkProbe = null,
        ILogger? logger = null)
    {
        _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        _detector = detector ?? throw new ArgumentNullException(nameof(detector));
        _aecMetrics = aecMetrics ?? throw new ArgumentNullException(nameof(aecMetrics));
        _playbackStartupGuard = playbackStartupGuard ?? throw new ArgumentNullException(nameof(playbackStartupGuard));
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _nearEnd = nearEnd ?? throw new ArgumentNullException(nameof(nearEnd));
        BargeInRuntimeOptions runtimeOptions = _nearEnd.RuntimeOptions;
        _bargeInMinDurationMs = runtimeOptions.MinDurationMs;
        _bargeInMinRms = runtimeOptions.MinRms;
        _activeNearEndWindow = TimeSpan.FromMilliseconds(runtimeOptions.ActiveNearEndWindowMs);
        _playback = playback ?? throw new ArgumentNullException(nameof(playback));
        _speaker = speaker;
        _speakerSampleRate = speaker is not null && speaker.Descriptor.SampleRate > 0 ? (uint)speaker.Descriptor.SampleRate : 0u;
        _benchmarkProbe = benchmarkProbe;
        _logger = logger ?? runtime.Loggers.CreateLogger<RenderReferenceRouter>();
        _timeProvider = runtime.Time;
    }

    public void OnRenderReference(in DuplexAudioFrame frame)
    {
        if (_runtime.IsStopping)
            return;

        DtdProcessBatch batch = default;
        RenderAwareBargeInSnapshot snapshot = default;
        BargeInDecision precomputedDecision = default;
        bool hasPrecomputedDecision = false;
        bool startupGuardActive = false;
        bool playbackTransportActive = false;
        bool decisionEnabled = false;
        bool echoLearningEnabled = false;
        bool debugLogDue = false;
        bool needDiagnostics = false;
        ActiveNearEndProcessingState processingState = default;

        Span<ResolvedNearEndQuality> stackQualities = _speaker is not null ? stackalloc ResolvedNearEndQuality[StackQualityCapacity] : default;
        Span<LinearAecHopMetadata> stackLinearMeta = _speaker is not null ? stackalloc LinearAecHopMetadata[StackLinearHopCapacity] : default;
        Span<float> stackLinearSamples = _speaker is not null ? stackalloc float[LinearHopSamples * StackLinearHopCapacity] : default;
        int qualityCount = 0;
        int linearCount = 0;
        List<ResolvedNearEndQuality>? overflowQualities = null;
        List<(LinearAecHopMetadata Meta, float[] Samples)>? overflowLinearHops = null;
        Exception? fatalDetectorException = null;

        lock (_frameLock)
        {
            if (_runtime.IsStopping)
                return;

            startupGuardActive = _playbackStartupGuard.IsActive;
            // DTD 参考路由必须锚定真实硬件传输态（而非 TTS 句前合成期），避免静音参考帧驱动对齐与回声学习。
            playbackTransportActive = _playback.IsPlaybackActive;
            processingState = _nearEnd.GetProcessingState();
            debugLogDue = _logger.IsEnabled(LogLevel.Debug) && IsNearEndDiagnosticLogDue();
            needDiagnostics = debugLogDue || _benchmarkProbe is not null;

            if (playbackTransportActive)
            {
                if (frame.HasDiscontinuity)
                {
                    _aecMetrics.Reset();
                    ResetLinearCoordinateTrackingLocked();
                }
                _aecMetrics.SampleIfDue(frame.TimestampTicks);

                RenderDelayHint? delayHint = null;
                if (_aecMetrics.TryGetLatest(out AcousticProcessingMetrics metrics) && metrics.TimestampTicks > 0)
                {
                    if (metrics.HasDelayMedianMs && metrics.DelayMedianMs >= 0)
                        delayHint = new RenderDelayHint(metrics.DelayMedianMs, metrics.TimestampTicks, IsStable: true);
                    else if (metrics.HasDelayMs && metrics.DelayMs >= 0)
                        delayHint = new RenderDelayHint(metrics.DelayMs, metrics.TimestampTicks, IsStable: false);
                }

                decisionEnabled = !startupGuardActive && (_conversation.IsSpeakingWithoutPendingCandidate || processingState.HasActiveCapture);
                echoLearningEnabled = !processingState.HasActiveCapture && !processingState.HasPendingCandidate;
                bool qualityObservationEnabled = _speaker is not null;
                // 播放传输活跃时始终在同一次 _sync 锁内提取预计算决策，彻底避免 ObserveDuplexAudio 在锁外回退触碰 DTD。
                const bool includeDecision = true;
                var request = new DtdFrameRequest(
                    delayHint,
                    decisionEnabled,
                    echoLearningEnabled,
                    qualityObservationEnabled,
                    includeDecision,
                    _activeNearEndWindow,
                    _bargeInMinDurationMs,
                    _bargeInMinRms,
                    IncludeSnapshot: needDiagnostics);

                try
                {
                    DtdFrameResult result = _detector.ProcessFrame(in frame, in request, stackQualities, stackLinearSamples, stackLinearMeta);
                    batch = result.Batch;
                    if (includeDecision)
                    {
                        precomputedDecision = result.Decision;
                        hasPrecomputedDecision = true;
                    }
                    if (needDiagnostics)
                        snapshot = result.Snapshot;

                    qualityCount = result.ResolvedQualityCount;
                    linearCount = result.LinearAecHopCount;

                    if (qualityObservationEnabled && qualityCount == StackQualityCapacity)
                        DrainOverflowQualitiesLocked(ref overflowQualities);
                    if (qualityObservationEnabled && linearCount == StackLinearHopCapacity)
                        DrainOverflowLinearHopsLocked(ref overflowLinearHops);

                    if (batch.StateReset || !qualityObservationEnabled || _speakerSampleRate != LinearAecSampleRate)
                    {
                        ResetLinearCoordinateTrackingLocked();
                    }

                    if (qualityObservationEnabled && _speakerSampleRate == LinearAecSampleRate && linearCount > 0)
                    {
                        bool validFormat = frame.SampleRate > 0u && frame.Channels > 0u;
                        bool scaleLinear = validFormat && (frame.SampleRate != _speakerSampleRate || frame.Channels != 1u);
                        if (scaleLinear)
                        {
                            double linearScale = (double)_speakerSampleRate / ((double)frame.SampleRate * frame.Channels);
                            MapLinearHopMetadataLocked(stackLinearMeta[..linearCount], overflowLinearHops, linearScale);
                        }
                        else
                        {
                            ResetLinearCoordinateTrackingLocked();
                        }
                    }
                }
                catch (ObjectDisposedException ex) when (_runtime.IsStopping)
                {
                    _logger.LogDebug(ex, "Ignoring render-aware DTD callback during shutdown.");
                    return;
                }
                catch (Exception ex)
                {
                    fatalDetectorException = ex;
                }
            }
            else
            {
                ResetLinearCoordinateTrackingLocked();
                if (needDiagnostics)
                {
                    try
                    {
                        snapshot = _detector.GetSnapshot();
                        precomputedDecision = _detector.GetRecentDecision(_activeNearEndWindow, _bargeInMinDurationMs, _bargeInMinRms);
                        hasPrecomputedDecision = true;
                    }
                    catch (ObjectDisposedException ex) when (_runtime.IsStopping)
                    {
                        _logger.LogDebug(ex, "Ignoring render-aware DTD snapshot read during shutdown.");
                        return;
                    }
                    catch (Exception ex)
                    {
                        fatalDetectorException = ex;
                    }
                }
            }
        }

        if (fatalDetectorException is not null)
        {
            _nearEnd.ReportFatalDetectorFault(fatalDetectorException);
            return;
        }

        // 锁外隔离转发声纹质量/线性 AEC 观测，严禁锁内跨模块调用或将声纹异常误判为 DTD 致命故障 VBX-CTRL-006（BUG-18）。
        if (playbackTransportActive && _speaker is not null)
        {
            ForwardSpeakerObservationsIsolated(
                in frame,
                stackQualities[..qualityCount],
                overflowQualities,
                stackLinearMeta[..linearCount],
                stackLinearSamples,
                overflowLinearHops);
        }

        bool decisionEvaluated = false;
        BargeInDecision decision = default;
        try
        {
            _nearEnd.ObserveDuplexAudio(
                in frame,
                startupGuardActive,
                batch.IsNearEndSpeech,
                batch.AcousticPathChangeGuardActive,
                out decisionEvaluated,
                out decision,
                playbackTransportActive,
                hasPrecomputedDecision,
                precomputedDecision);
        }
        catch (ObjectDisposedException ex) when (_runtime.IsStopping)
        {
            _logger.LogDebug(ex, "Ignoring render-aware near-end observation during shutdown.");
            return;
        }
        catch (Exception ex)
        {
            // BUG-18: ObserveDuplexAudio 使用预计算决策时不触碰 DTD，非 DTD 异常仅降级告警，绝不升级为 VBX-CTRL-006。
            _logger.LogWarning(ex, "播放期近端双工观测异常，已降级跳过（非 DTD 致命故障）。");
            return;
        }

        if (_runtime.IsStopping)
            return;

        if (needDiagnostics && !decisionEvaluated && hasPrecomputedDecision)
            decision = precomputedDecision;

        ActiveNearEndDiagnosticSnapshot nearEndDiagnostic = needDiagnostics ? _nearEnd.GetDiagnosticSnapshot() : default;
        if (debugLogDue)
        {
            LogNearEndDecisionDiagnosticsIfDue(
                batch,
                snapshot,
                decision,
                startupGuardActive,
                playbackTransportActive,
                decisionEnabled,
                echoLearningEnabled,
                processingState,
                nearEndDiagnostic);
        }

        _benchmarkProbe?.Observe(
            decision,
            snapshot,
            startupGuardActive,
            _playback.IsPlaybackActive,
            nearEndDiagnostic,
            _conversation.ConversationState,
            _conversation.IsSpeakingWithoutPendingCandidate);
    }

    private void DrainOverflowQualitiesLocked(ref List<ResolvedNearEndQuality>? overflow)
    {
        Span<ResolvedNearEndQuality> batch = stackalloc ResolvedNearEndQuality[StackQualityCapacity];
        int count;
        while ((count = _detector.DrainResolvedQualities(batch)) > 0)
        {
            overflow ??= new List<ResolvedNearEndQuality>(count);
            for (int i = 0; i < count; i++)
                overflow.Add(batch[i]);
        }
    }

    private void DrainOverflowLinearHopsLocked(ref List<(LinearAecHopMetadata Meta, float[] Samples)>? overflow)
    {
        Span<float> scratch = stackalloc float[LinearHopSamples];
        while (_detector.TryDequeueLinearAecHop(scratch, out long epoch, out long start, out long end, out bool isConverged))
        {
            var hop = new float[LinearHopSamples];
            scratch.CopyTo(hop);
            overflow ??= new List<(LinearAecHopMetadata, float[])>(4);
            overflow.Add((new LinearAecHopMetadata(epoch, start, end, isConverged), hop));
        }
    }

    private void ForwardSpeakerObservationsIsolated(
        in DuplexAudioFrame frame,
        ReadOnlySpan<ResolvedNearEndQuality> stackQualities,
        List<ResolvedNearEndQuality>? overflowQualities,
        ReadOnlySpan<LinearAecHopMetadata> stackLinearMeta,
        ReadOnlySpan<float> stackLinearSamples,
        List<(LinearAecHopMetadata Meta, float[] Samples)>? overflowLinearHops)
    {
        bool validFormat = frame.SampleRate > 0u && frame.Channels > 0u;
        bool scaleQuality = _speakerSampleRate > 0u && validFormat && (frame.SampleRate != _speakerSampleRate || frame.Channels != 1u);
        double qualityScale = scaleQuality ? (double)_speakerSampleRate / ((double)frame.SampleRate * frame.Channels) : 1.0;

        for (int i = 0; i < stackQualities.Length; i++)
        {
            if (!TryForwardSingleQuality(stackQualities[i], scaleQuality, qualityScale))
                return;
        }

        if (overflowQualities is not null)
        {
            for (int i = 0; i < overflowQualities.Count; i++)
            {
                if (!TryForwardSingleQuality(overflowQualities[i], scaleQuality, qualityScale))
                    return;
            }
        }

        if (_speakerSampleRate != LinearAecSampleRate)
            return;

        for (int i = 0; i < stackLinearMeta.Length; i++)
        {
            LinearAecHopMetadata meta = stackLinearMeta[i];
            if (meta.EndSampleExclusive <= meta.StartSample)
                continue;

            if (!TryForwardLinearHop(meta, stackLinearSamples.Slice(i * LinearHopSamples, LinearHopSamples)))
                return;
        }

        if (overflowLinearHops is not null)
        {
            for (int i = 0; i < overflowLinearHops.Count; i++)
            {
                (LinearAecHopMetadata meta, float[] samples) = overflowLinearHops[i];
                if (meta.EndSampleExclusive <= meta.StartSample)
                    continue;

                if (!TryForwardLinearHop(meta, samples))
                    return;
            }
        }
    }

    private void ResetLinearCoordinateTrackingLocked()
    {
        _lastLinearSourceEpoch = 0;
        _lastLinearSourceEnd = 0;
        _lastLinearTargetEnd = 0;
        _lastLinearCoordinateScale = 0;
    }

    private void MapLinearHopMetadataLocked(
        Span<LinearAecHopMetadata> stackLinearMeta,
        List<(LinearAecHopMetadata Meta, float[] Samples)>? overflowLinearHops,
        double coordinateScale)
    {
        for (int i = 0; i < stackLinearMeta.Length; i++)
        {
            LinearAecHopMetadata meta = stackLinearMeta[i];
            if (meta.EndSampleExclusive <= meta.StartSample)
                continue;

            stackLinearMeta[i] = MapSingleLinearHopLocked(meta, LinearHopSamples, coordinateScale);
        }

        if (overflowLinearHops is not null)
        {
            for (int i = 0; i < overflowLinearHops.Count; i++)
            {
                (LinearAecHopMetadata meta, float[] samples) = overflowLinearHops[i];
                if (meta.EndSampleExclusive <= meta.StartSample)
                    continue;

                overflowLinearHops[i] = (MapSingleLinearHopLocked(meta, samples.Length, coordinateScale), samples);
            }
        }
    }

    private LinearAecHopMetadata MapSingleLinearHopLocked(in LinearAecHopMetadata meta, int targetLength, double coordinateScale)
    {
        bool contiguous = _lastLinearSourceEpoch == meta.StreamEpoch
            && meta.StartSample == _lastLinearSourceEnd
            && _lastLinearCoordinateScale == coordinateScale;
        long targetStart = contiguous ? _lastLinearTargetEnd : (long)Math.Round(meta.StartSample * coordinateScale);
        long targetEnd = targetStart + targetLength;
        _lastLinearSourceEpoch = meta.StreamEpoch;
        _lastLinearSourceEnd = meta.EndSampleExclusive;
        _lastLinearTargetEnd = targetEnd;
        _lastLinearCoordinateScale = coordinateScale;
        return meta with { StartSample = targetStart, EndSampleExclusive = targetEnd };
    }

    private bool TryForwardSingleQuality(in ResolvedNearEndQuality resolved, bool scaleQuality, double qualityScale)
    {
        if (resolved.EndSampleExclusive <= resolved.StartSample)
            return true;

        long qStart = scaleQuality ? (long)Math.Round(resolved.StartSample * qualityScale) : resolved.StartSample;
        long qEnd = scaleQuality ? (long)Math.Round(resolved.EndSampleExclusive * qualityScale) : resolved.EndSampleExclusive;
        if (qEnd <= qStart)
            return true;

        try
        {
            ResolvedNearEndQuality scaled = scaleQuality
                ? resolved with { StartSample = qStart, EndSampleExclusive = qEnd }
                : resolved;
            _speaker!.ObserveNearEndQuality(in scaled);
            return true;
        }
        catch (ObjectDisposedException) when (_runtime.IsStopping)
        {
            return false;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "声纹近端质量观测异常，已降级跳过（不影响 DTD 主链路）。");
            return true;
        }
    }

    private bool TryForwardLinearHop(in LinearAecHopMetadata meta, ReadOnlySpan<float> samples)
    {
        try
        {
            _speaker!.ObserveLinearAecAudio(meta.StreamEpoch, meta.StartSample, meta.EndSampleExclusive, samples, meta.IsConverged);
            return true;
        }
        catch (ObjectDisposedException) when (_runtime.IsStopping)
        {
            return false;
        }
        catch (Exception ex)
        {
            _logger.LogWarning(ex, "声纹线性 AEC 辅助音频观测异常，已降级跳过（不影响 DTD 主链路）。");
            return true;
        }
    }

    private bool IsNearEndDiagnosticLogDue()
    {
        if (Volatile.Read(ref _nearEndDiagnosticLogged) == 0)
            return true;

        long last = Volatile.Read(ref _lastNearEndDiagnosticTimestamp);
        return _timeProvider.GetElapsedTime(last, _timeProvider.GetTimestamp()) >= DiagnosticLogInterval;
    }

    private void LogNearEndDecisionDiagnosticsIfDue(
        DtdProcessBatch batch,
        RenderAwareBargeInSnapshot snapshot,
        BargeInDecision decision,
        bool startupGuardActive,
        bool playbackTransportActive,
        bool decisionEnabled,
        bool echoLearningEnabled,
        ActiveNearEndProcessingState processingState,
        ActiveNearEndDiagnosticSnapshot nearEndDiagnostic)
    {
        if (!_logger.IsEnabled(LogLevel.Debug)
            || (_conversation.ConversationState != AssistantState.Speaking
                && decision.Action != BargeInAction.Interrupt
                && !nearEndDiagnostic.CandidateActive
                && nearEndDiagnostic.ActiveTurnId == 0))
        {
            return;
        }

        long now = _timeProvider.GetTimestamp();
        if (Volatile.Read(ref _nearEndDiagnosticLogged) == 0)
        {
            if (Interlocked.CompareExchange(ref _nearEndDiagnosticLogged, 1, 0) != 0)
                return;
            Volatile.Write(ref _lastNearEndDiagnosticTimestamp, now);
        }
        else
        {
            long last = Volatile.Read(ref _lastNearEndDiagnosticTimestamp);
            if (_timeProvider.GetElapsedTime(last, now) < DiagnosticLogInterval
                || Interlocked.CompareExchange(ref _lastNearEndDiagnosticTimestamp, now, last) != last)
            {
                return;
            }
        }

        _logger.LogDebug(
            "Render-aware DTD: state={State}, decisionEnabled={DecisionEnabled}, echoLearning={EchoLearningEnabled}, playback={PlaybackTransportActive}, "
            + "startupGuard={StartupGuardActive}, hops={HopCount}, observations={ObservationCount}, probability={Probability:F3}/{SmoothedProbability:F3}, "
            + "nearEnd={NearEnd}, targetProb={TargetProbability:F3}/{SmoothedTargetProbability:F3}, spkCond={SpeakerCondActive}, spkTier={SpeakerTier}, "
            + "linearAec={LinearAecActive}, decision={Action}, reason={Reason}, frames={Frames}, acceptedFrames={AcceptedFrames}, "
            + "scoreMs={ScoreMs:F0}/{RequiredMs:F0}, peakScoreMs={PeakScoreMs:F0}, alignment={AlignmentReady}, delayMs={DelayMs:F2}, "
            + "renderStatus={RenderStatus}, streamEpoch={StreamEpoch}, candidate={CandidateActive}/{CandidateAuthorized}, activeTurn={ActiveTurnId}, "
            + "processing={HasActiveCapture}/{HasPendingCandidate}, pathGuard={PathGuardActive}/{PathGuardRemainingMs:F0}ms.",
            _conversation.ConversationState,
            decisionEnabled,
            echoLearningEnabled,
            playbackTransportActive,
            startupGuardActive,
            batch.HopCount,
            batch.ObservationCount,
            snapshot.LatestProbability,
            snapshot.LatestSmoothedProbability,
            snapshot.LatestNearEndSpeech,
            snapshot.LatestTargetProbability,
            snapshot.LatestSmoothedTargetProbability,
            snapshot.SpeakerConditioningActive,
            decision.SpeakerTier,
            snapshot.LinearAecMainActive,
            decision.Action,
            decision.Reason,
            decision.FrameCount,
            decision.AcceptedFrameCount,
            decision.ScoreDurationMs,
            decision.RequiredDurationMs,
            decision.PeakScoreDurationMs,
            snapshot.AlignmentReady,
            snapshot.EstimatedDelayMs,
            snapshot.RenderStatus,
            snapshot.StreamEpoch,
            nearEndDiagnostic.CandidateActive,
            nearEndDiagnostic.CandidateAuthorized,
            nearEndDiagnostic.ActiveTurnId,
            processingState.HasActiveCapture,
            processingState.HasPendingCandidate,
            snapshot.AcousticPathChangeGuardActive,
            snapshot.AcousticPathChangeGuardRemainingMs);
    }
}
