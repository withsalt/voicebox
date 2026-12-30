using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Configuration;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Diagnostics.Metrics;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Runtime.Pipelines;

/// <summary>
/// Render-reference data-plane path. Registered only when a playback barge-in detector is
/// installed; otherwise the router has no render sink.
/// </summary>
internal sealed class RenderReferencePipeline
{
    private static readonly TimeSpan DiagnosticLogInterval = TimeSpan.FromSeconds(1);

    private readonly IPlaybackBargeInDetector _detector;
    private readonly AecMetricsSampler _aecMetrics;
    private readonly PlaybackStartupGuard _playbackStartupGuard;
    private readonly VoiceAssistantBargeInOptions _bargeInOptions;
    private readonly int _bargeInMinDurationMs;
    private readonly TimeSpan _activeNearEndWindow;
    private readonly ActiveNearEndConversationView _conversation;
    private readonly NearEndCoordinator _nearEnd;
    private readonly VoiceAssistantBenchmarkProbe? _benchmarkProbe;
    private readonly ILogger _logger;
    private readonly IRuntimeLivenessView _runtime;
    private readonly SpeechPlaybackCoordinator _playback;
    private readonly BargeInDataPlaneController _faults;
    private readonly ISpeakerVerifier? _speaker;
    private readonly uint _speakerSampleRate;
    private readonly ResolvedNearEndQuality[]? _resolvedQualityBatch;
    private readonly float[]? _linearAecHopScratch;
    private readonly TimeProvider _timeProvider;
    private long _lastNearEndDiagnosticTimestamp;
    private int _nearEndDiagnosticLogged;

    public RenderReferencePipeline(
        IPlaybackBargeInDetector detector,
        AecMetricsSampler aecMetrics,
        PlaybackStartupGuard playbackStartupGuard,
        VoiceAssistantBargeInOptions bargeInOptions,
        ActiveNearEndConversationView conversation,
        NearEndCoordinator nearEnd,
        VoiceAssistantBenchmarkProbe? benchmarkProbe,
        ILogger logger,
        IRuntimeLivenessView runtime,
        SpeechPlaybackCoordinator playback,
        BargeInDataPlaneController faults,
        ISpeakerVerifier? speaker = null,
        TimeProvider? timeProvider = null,
        BargeInInternalOptions? internalOptions = null)
    {
        _detector = detector ?? throw new ArgumentNullException(nameof(detector));
        _aecMetrics = aecMetrics ?? throw new ArgumentNullException(nameof(aecMetrics));
        _playbackStartupGuard = playbackStartupGuard ?? throw new ArgumentNullException(nameof(playbackStartupGuard));
        _bargeInOptions = bargeInOptions ?? throw new ArgumentNullException(nameof(bargeInOptions));
        BargeInInternalOptions tuning = internalOptions ?? new BargeInInternalOptions();
        _bargeInMinDurationMs = BargeInInternalOptions.NormalizeMinDurationMs(_bargeInOptions.MinDurationMs);
        _activeNearEndWindow = TimeSpan.FromMilliseconds(tuning.ActiveNearEndWindowMs);
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _nearEnd = nearEnd ?? throw new ArgumentNullException(nameof(nearEnd));
        _benchmarkProbe = benchmarkProbe;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        _playback = playback ?? throw new ArgumentNullException(nameof(playback));
        _faults = faults ?? throw new ArgumentNullException(nameof(faults));
        _speaker = speaker;
        _speakerSampleRate = speaker is not null && speaker.Descriptor.SampleRate > 0 ? (uint)speaker.Descriptor.SampleRate : 0u;
        _resolvedQualityBatch = speaker is not null ? new ResolvedNearEndQuality[32] : null;
        _linearAecHopScratch = speaker is not null ? new float[320] : null;
        _timeProvider = timeProvider ?? TimeProvider.System;
    }

    public void OnRenderReference(in DuplexAudioFrame frame)
    {
        if (_runtime.IsStopping)
            return;

        DtdProcessBatch batch;
        RenderAwareBargeInSnapshot snapshot = default;
        bool startupGuardActive;
        bool playbackTransportActive = false;
        bool decisionEnabled = false;
        bool echoLearningEnabled = false;
        bool debugLogDue = false;
        ActiveNearEndProcessingState processingState = default;
        try
        {
            startupGuardActive = _playbackStartupGuard.IsActive;
            playbackTransportActive = _playback.IsPlaybackActive;
            processingState = _nearEnd.GetProcessingState();
            if (playbackTransportActive)
            {
                if (frame.HasDiscontinuity)
                    _aecMetrics.Reset();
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
                batch = _detector.Push(in frame, delayHint, decisionEnabled, echoLearningEnabled, qualityObservationEnabled);
                if (_speaker is not null && _resolvedQualityBatch is { } qualityBatch)
                {
                    bool scaleQuality = _speakerSampleRate > 0u && (frame.SampleRate != _speakerSampleRate || frame.Channels != 1u);
                    double qualityScale = scaleQuality ? (double)_speakerSampleRate / ((double)frame.SampleRate * frame.Channels) : 1.0;
                    int resolvedCount;
                    while ((resolvedCount = _detector.DrainResolvedQualities(qualityBatch)) > 0)
                    {
                        for (int i = 0; i < resolvedCount; i++)
                        {
                            ResolvedNearEndQuality resolved = qualityBatch[i];
                            if (resolved.EndSampleExclusive <= resolved.StartSample)
                                continue;

                            long qStart = scaleQuality ? (long)Math.Round(resolved.StartSample * qualityScale) : resolved.StartSample;
                            long qEnd = scaleQuality ? (long)Math.Round(resolved.EndSampleExclusive * qualityScale) : resolved.EndSampleExclusive;
                            if (qEnd <= qStart)
                                continue;

                            _speaker.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(
                                resolved.StreamEpoch,
                                qStart,
                                qEnd,
                                resolved.NearEndProbability,
                                resolved.IsNearEndSpeech,
                                resolved.IsEchoLike));
                        }
                    }
                }

                if (_speaker is not null && _linearAecHopScratch is { } linearScratch)
                {
                    while (_detector.TryDequeueLinearAecHop(linearScratch, out long epoch, out long start, out long end, out bool isConverged))
                    {
                        if (end > start)
                            _speaker.ObserveLinearAecAudio(epoch, start, end, linearScratch, isConverged);
                    }
                }
            }
            else
            {
                batch = default;
            }

            debugLogDue = _logger.IsEnabled(LogLevel.Debug) && IsNearEndDiagnosticLogDue();
            bool needSnapshot = debugLogDue || _benchmarkProbe is not null;
            if (needSnapshot)
                snapshot = _detector.GetSnapshot();
        }
        catch (ObjectDisposedException ex) when (_runtime.IsStopping)
        {
            _logger.LogDebug(ex, "Ignoring render-aware DTD callback during shutdown.");
            return;
        }
        catch (Exception ex)
        {
            _faults.HandleFatalDetectorFault(ex);
            return;
        }

        bool decisionEvaluated;
        BargeInDecision decision;
        try
        {
            _nearEnd.ObserveDuplexAudio(
                in frame,
                startupGuardActive,
                batch.IsNearEndSpeech,
                batch.AcousticPathChangeGuardActive,
                out decisionEvaluated,
                out decision,
                playbackTransportActive);
        }
        catch (ObjectDisposedException ex) when (_runtime.IsStopping)
        {
            _logger.LogDebug(ex, "Ignoring render-aware DTD decision read during shutdown.");
            return;
        }
        catch (Exception ex)
        {
            _faults.HandleFatalDetectorFault(ex);
            return;
        }

        if (_runtime.IsStopping)
            return;

        // The diagnostic snapshot takes the near-end coordinator lock. Both consumers read
        // the same instant, so take it once, and skip it entirely when neither debug
        // logging (when due) nor a benchmark probe will read it.
        bool needDiagnostics = debugLogDue || _benchmarkProbe is not null;
        if (needDiagnostics && !decisionEvaluated)
        {
            try
            {
                decision = _detector.GetRecentDecision(_activeNearEndWindow, _bargeInMinDurationMs, _bargeInOptions.MinRms);
            }
            catch (ObjectDisposedException ex) when (_runtime.IsStopping)
            {
                _logger.LogDebug(ex, "Ignoring render-aware DTD decision read during shutdown.");
                return;
            }
            catch (Exception ex)
            {
                _faults.HandleFatalDetectorFault(ex);
                return;
            }
        }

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
        if (!_logger.IsEnabled(LogLevel.Debug) ||
            (_conversation.ConversationState != AssistantState.Speaking &&
             decision.Action != BargeInAction.Interrupt &&
             !nearEndDiagnostic.CandidateActive &&
             nearEndDiagnostic.ActiveTurnId == 0))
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
            if (_timeProvider.GetElapsedTime(last, now) < DiagnosticLogInterval ||
                Interlocked.CompareExchange(ref _lastNearEndDiagnosticTimestamp, now, last) != last)
            {
                return;
            }
        }

        _logger.LogDebug(
            "Render-aware DTD: state={State}, decisionEnabled={DecisionEnabled}, " +
            "echoLearning={EchoLearningEnabled}, playback={PlaybackTransportActive}, " +
            "startupGuard={StartupGuardActive}, hops={HopCount}, observations={ObservationCount}, " +
            "probability={Probability:F3}/{SmoothedProbability:F3}, nearEnd={NearEnd}, " +
            "targetProb={TargetProbability:F3}/{SmoothedTargetProbability:F3}, spkCond={SpeakerCondActive}, spkTier={SpeakerTier}, linearAec={LinearAecActive}, " +
            "decision={Action}, reason={Reason}, frames={Frames}, acceptedFrames={AcceptedFrames}, " +
            "rejectedFrames={RejectedFrames}, echoFrames={EchoFrames}, totalMs={TotalMs:F0}, " +
            "acceptedMs={AcceptedMs:F0}, scoreMs={ScoreMs:F0}/{RequiredMs:F0}, peakScoreMs={PeakScoreMs:F0}, " +
            "latestAccepted={LatestAccepted}, rms={LastRms:F4}/{LastRequiredRms:F4}, " +
            "postAecFrames={PostAecFrames}, residual={MeanResidual:F3}, " +
            "corr={MeanCorrelation:F3}/{MeanPostAecCorrelation:F3}, discontinuity={Discontinuity}, " +
            "alignment={AlignmentReady}, delayMs={DelayMs:F2}, driftPpm={DriftPpm:F1}, " +
            "confidence={Confidence:F2}, generation={Generation}, renderStatus={RenderStatus}, " +
            "streamEpoch={StreamEpoch}, range=[{StartSample},{EndSample}), reset={StateReset}, " +
            "candidate={CandidateActive}/{CandidateAuthorized}, candidateOutcome={CandidateOutcome}, " +
            "candidateEnd={CandidateEndSample}, mainEnd={MainAudioEndSample}, activeTurn={ActiveTurnId}, " +
            "processing={HasActiveCapture}/{HasPendingCandidate}, " +
            "pathGuard={PathGuardActive}/{PathGuardRemainingMs:F0}ms, pathChanges={PathChangeCount}, " +
            "lastPathChange={LastPathChange}/{LastPathGuarded}/{LastPathChangeReason}.",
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
            decision.RejectedFrameCount,
            decision.EchoLikeFrameCount,
            decision.TotalDurationMs,
            decision.AcceptedDurationMs,
            decision.ScoreDurationMs,
            decision.RequiredDurationMs,
            decision.PeakScoreDurationMs,
            decision.LatestFrameAccepted,
            decision.LastFrameRms,
            decision.LastRequiredRms,
            decision.PostAecEvidenceFrameCount,
            decision.MeanPostAecResidualRatio,
            decision.MeanAbsoluteRenderCorrelation,
            decision.MeanAbsolutePostAecRenderCorrelation,
            decision.HasDiscontinuity,
            snapshot.AlignmentReady,
            snapshot.EstimatedDelayMs,
            snapshot.DriftPpm,
            snapshot.AlignmentConfidence,
            snapshot.AlignmentGeneration,
            snapshot.RenderStatus,
            snapshot.StreamEpoch,
            snapshot.LastStartSample,
            snapshot.LastEndSampleExclusive,
            batch.StateReset,
            nearEndDiagnostic.CandidateActive,
            nearEndDiagnostic.CandidateAuthorized,
            nearEndDiagnostic.LastCandidateOutcome,
            nearEndDiagnostic.CandidateDecisionEndSample,
            nearEndDiagnostic.MainAudioEndSample,
            nearEndDiagnostic.ActiveTurnId,
            processingState.HasActiveCapture,
            processingState.HasPendingCandidate,
            snapshot.AcousticPathChangeGuardActive,
            snapshot.AcousticPathChangeGuardRemainingMs,
            snapshot.AcousticPathChangeCount,
            snapshot.LastObservationAcousticPathChange,
            snapshot.LastObservationPathChangeGuarded,
            snapshot.LastAcousticPathChangeReason);
    }
}
