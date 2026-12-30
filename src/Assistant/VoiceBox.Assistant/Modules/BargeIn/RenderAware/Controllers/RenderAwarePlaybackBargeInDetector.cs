using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.State;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Dtd.RenderAware;
using VoiceBox.Dtd.RenderAware.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;

internal sealed class RenderAwarePlaybackBargeInDetector : IPlaybackBargeInDetector, IDisposable
{
    private readonly record struct PendingDtdObservation(
        long StartSample,
        long EndSampleExclusive,
        bool DecisionEnabled,
        bool EchoLearningEnabled,
        bool IsNearEndSpeech,
        float Probability,
        float SmoothedProbability,
        double CaptureRms,
        double RenderRms,
        double RenderCorrelation,
        double AlignmentConfidence,
        long StreamEpoch,
        long StartSourceSample,
        long EndSourceSampleExclusive,
        bool HasDiscontinuity,
        double DelaySamples,
        long DecisionGeneration,
        bool HasSpeakerConditioning,
        float TargetProbability,
        float SmoothedTargetProbability);

    private readonly record struct LinearAecHopMeta(long StreamEpoch, long StartSourceSample, long EndSourceSampleExclusive, bool IsConverged);

    private const int TargetSampleRate = 16000;
    private const int LinearAecQueueCapacity = 16;
    private const int MaxRenderGapMs = 120;
    private const int GapDelayHoldoverSamples = TargetSampleRate; // One second after render resumes.
    private const double GuardedEchoLearningMinimumCorrelation = 0.45;
    private const int UnalignedFallbackRequiredActiveHops = 10;
    private const double UnalignedFallbackAecCancellationRatio = 0.70;

    /// <summary>Full decay for frames with echo evidence or an active path-change guard.</summary>
    private const double CausalEchoRejectDecay = 1.0;

    /// <summary>Mild decay for frames without near-end evidence, so brief speech gaps do not erase the score.</summary>
    private const double EvidenceAbsentRejectDecay = 0.35;

    /// <summary>Gentle decay for non-echo frames with moderate near-end probability (e.g. unvoiced consonants).</summary>
    private const double ModerateSpeechDipRejectDecay = 0.15;

    private readonly object _sync = new();
    private readonly IRenderAwareDtdService _dtd;
    private readonly IRenderDelayEstimator? _delayEstimator;
    private readonly AdaptiveRenderDelayTracker _delayTracker;
    private readonly BoundedFractionalRenderBuffer _renderBuffer;
    private readonly BoundedFractionalRenderBuffer _postAecBuffer;
    private readonly TimelineMonoResampler _postAecResampler = new();
    private readonly BargeInDecisionAccumulator _decisions;
    private readonly RuntimeEchoProfile _echoProfile = new();
    private readonly CausalEchoCoherenceAnalyzer _coherenceAnalyzer = new();
    private readonly AdaptivePostAecNoiseFloorEstimator _postAecNoiseFloor = new();
    private readonly RenderAwareDtdEvidencePolicy _evidencePolicy;
    private readonly TimelinePairResampler _resampler = new();
    private readonly TimelinePairResampler.ResampledPairHandler _resampledPairHandler;
    private readonly float[] _microphoneHop = new float[320];
    private readonly float[] _renderHop = new float[320];
    private readonly float[] _postAecHop = new float[320];
    private readonly float[] _postAecWindow = new float[640];
    private readonly TwoPathLinearEchoCanceller? _linearAec;
    private readonly float[]? _linearAecHop;
    private readonly float[]? _linearAecQueueSamples;
    private readonly LinearAecHopMeta[]? _linearAecQueueMeta;
    private readonly PendingDtdObservation[] _pendingObservations;
    private readonly ResolvedNearEndQuality[] _resolvedQualities;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;

    // Alignment (external delay hint + refined-estimate holdover + selection priority) is owned
    // by its own pipeline stage; the detector drives it from its own push path so the model call
    // order stays deterministic.
    private readonly RenderAlignmentStage _alignmentStage;
    private readonly AcousticPathChangeGuard _pathChangeGuard;
    private readonly RenderAwareDetectorMetrics _metrics = new();
    private readonly long _postAecWaitSamples;
    private readonly long _unalignedSearchFloorSamples;

    private uint _inputSampleRate;
    private uint _inputChannels;
    private long _streamEpoch;
    private long _nextTargetSample;
    private long _sourceOriginSample;
    private long _expectedSourceSample;
    private int _hopFill;
    private bool _sourceTimelineInitialized;
    private bool _disposed;
    private bool _faulted;
    private Exception? _faultException;
    private bool _hasObservation;
    private int _pendingObservationHead;
    private int _pendingObservationCount;
    private int _resolvedQualityHead;
    private int _resolvedQualityCount;
    private long _decisionGeneration;
    private bool _postAecTimelineSeen;
    private float _probability;
    private float _smoothedProbability;
    private bool _nearEndSpeech;
    private float _previousNearEndProbability;
    private bool _hasSpeakerConditioning;
    private float _targetProbability;
    private float _smoothedTargetProbability;
    private bool _targetNearEndSpeech;
    private int _linearAecQueueHead;
    private int _linearAecQueueCount;
    private RenderAlignmentUpdate _alignment;
    private RenderTimelineStatus _renderStatus = RenderTimelineStatus.Unavailable;
    private long _lastStartSample;
    private long _lastEndSample;
    private int _pushHopCount;
    private int _pushObservationCount;
    private bool _pushStateReset;
    private bool _pushDecisionEnabled;
    private bool _pushEchoLearningEnabled;
    private bool _pushQualityObservationEnabled;
    private bool _pushPathChangeGuarded;
    private bool _decisionDiscontinuityPending;
    private RenderSignalTimeline _lastRenderTimeline;
    private int _unalignedSearchedActiveHops;
    private bool _usedUnalignedFallback;
    private long _renderGapFrames;
    private double? _heldDelaySamples;

    internal RenderAwarePlaybackBargeInDetector(
        VoiceAssistantBargeInOptions bargeInOptions,
        IRenderAwareDtdService dtd,
        IRenderDelayEstimator? delayEstimator = null,
        ILogger? logger = null,
        TimeProvider? timeProvider = null,
        bool enableLinearAecForSpeaker = false,
        BargeInTuning? tuning = null)
    {
        ArgumentNullException.ThrowIfNull(bargeInOptions, nameof(bargeInOptions));
        ArgumentNullException.ThrowIfNull(bargeInOptions.DtdModel, nameof(bargeInOptions.DtdModel));
        BargeInTuning effectiveTuning = tuning ?? BargeInTuning.Default;
        RenderAlignmentTuning alignmentTuning = effectiveTuning.RenderAlignment
            ?? throw new ArgumentNullException(nameof(effectiveTuning.RenderAlignment));
        _dtd = dtd ?? throw new ArgumentNullException(nameof(dtd));
        if (dtd.SampleRate != 16000 || dtd.ChannelCount != 1 || dtd.HopLength != 320)
            throw new ArgumentException("The playback DTD must use the render-aware model format.", nameof(dtd));

        _delayEstimator = delayEstimator;
        _delayTracker = new AdaptiveRenderDelayTracker(alignmentTuning);
        int val;
        checked
        {
            val = unchecked(checked((alignmentTuning.MaxTrackedDelayMs + 120) * 16000) / 1000) + dtd.WindowLength + 320;
        }

        _renderBuffer = new BoundedFractionalRenderBuffer(Math.Max(val, dtd.WindowLength + 320));
        _postAecBuffer = new BoundedFractionalRenderBuffer(Math.Max(val, dtd.WindowLength + 320));
        int capacity = Math.Max(1, (BargeInTuning.DecisionHistoryMs + 19) / 20);
        var speakerGate = new SpeakerConditionedGateThresholds(
            effectiveTuning.SpeakerFastConfirmThreshold,
            effectiveTuning.SpeakerFastConfirmMinHops,
            effectiveTuning.SpeakerSpeculativeDuckThreshold,
            effectiveTuning.SpeakerImpostorRejectThreshold,
            BargeInTuning.SpeakerImpostorRejectMinHops);
        _decisions = new BargeInDecisionAccumulator(capacity, speakerGate);
        bool linearAecEnabled = dtd.SupportsSpeakerConditioning
            || (enableLinearAecForSpeaker && effectiveTuning.EnableLinearAecForSpeakerVerification);
        if (effectiveTuning.EnableLinearAecFrontend && linearAecEnabled)
        {
            _linearAec = new TwoPathLinearEchoCanceller();
            _linearAecHop = new float[320];
            _linearAecQueueSamples = new float[LinearAecQueueCapacity * 320];
            _linearAecQueueMeta = new LinearAecHopMeta[LinearAecQueueCapacity];
        }
        _evidencePolicy = new RenderAwareDtdEvidencePolicy(bargeInOptions.DtdModel.Threshold);
        _pendingObservations = new PendingDtdObservation[Math.Max(16, (int)Math.Ceiling((alignmentTuning.MaxTrackedDelayMs + 500) / 20.0) + 16)];
        _resolvedQualities = new ResolvedNearEndQuality[Math.Max(32, _pendingObservations.Length * 2)];
        _resampledPairHandler = OnResampledPair;
        _logger = logger ?? NullLogger.Instance;
        _timeProvider = timeProvider ?? TimeProvider.System;
        _alignmentStage = new RenderAlignmentStage(
            _timeProvider,
            RenderAlignmentTuning.DelayHintMaxAgeMs,
            checked((long)RenderAlignmentTuning.EstimateHoldoverMs * 16));
        _postAecWaitSamples = checked((long)Math.Max(dtd.WindowLength + 320, (alignmentTuning.MaxTrackedDelayMs + 500) * 16));
        _unalignedSearchFloorSamples = checked((long)alignmentTuning.MaxTrackedDelayMs * 16 + 1024);
        if (effectiveTuning.AcousticPathChangeGuardMs is < 0 or > 60000)
            throw new ArgumentOutOfRangeException(nameof(effectiveTuning.AcousticPathChangeGuardMs));
        _pathChangeGuard = new AcousticPathChangeGuard(checked((long)effectiveTuning.AcousticPathChangeGuardMs * 16));
    }

    public DtdProcessBatch Push(
        in DuplexAudioFrame frame,
        RenderDelayHint? primaryAecDelay,
        bool decisionEnabled,
        bool echoLearningEnabled = true,
        bool qualityObservationEnabled = false)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_faulted)
            {
                throw new InvalidOperationException("Render-aware DTD detector is faulted and must be recreated.", _faultException);
            }

            _pushHopCount = 0;
            _pushObservationCount = 0;
            _pushStateReset = false;
            _pushPathChangeGuarded = false;
            _alignmentStage.DelayHint = _alignmentStage.IsFreshDelayHint(primaryAecDelay, frame.TimestampTicks) ? primaryAecDelay : null;
            try
            {
                _pushDecisionEnabled = decisionEnabled;
                _pushEchoLearningEnabled = echoLearningEnabled;
                _pushQualityObservationEnabled = qualityObservationEnabled;
                CaptureSignalTimeline microphoneTimeline = frame.CaptureBeforeAecTimeline;
                ReadOnlyMemory<float> microphone = frame.CaptureBeforeAecValid;
                if (!microphoneTimeline.IsValid || microphone.IsEmpty)
                {
                    microphoneTimeline = frame.CaptureRawTimeline;
                    microphone = frame.CaptureRawValid;
                }

                RenderTimelineStatus renderStatus = ResolveRenderStatus(in frame);
                if (!CanProcess(in frame, microphone, in microphoneTimeline))
                {
                    ResetPipeline();
                    _renderStatus = renderStatus;
                    _pushStateReset = true;
                    return Batch();
                }

                CaptureRange sourceRange = microphoneTimeline.SourceRange;
                bool formatChanged = _inputSampleRate != 0 && (_inputSampleRate != frame.SampleRate || _inputChannels != frame.Channels);
                bool epochChanged = _streamEpoch != 0L && _streamEpoch != sourceRange.StreamEpoch;
                bool captureDiscontinuous = (_sourceTimelineInitialized || _renderGapFrames > 0) && sourceRange.StartSample != _expectedSourceSample;
                bool renderDiscontinuous = HasRenderDiscontinuity(in frame);
                if (formatChanged || epochChanged || captureDiscontinuous || frame.HasDiscontinuity || renderDiscontinuous)
                {
                    ResetPipeline();
                    _renderStatus = renderStatus;
                    _pushStateReset = true;
                    return Batch();
                }

                if (renderStatus is RenderTimelineStatus.Missing or RenderTimelineStatus.Gap)
                {
                    ResetForRenderLoss(in frame, in sourceRange, renderStatus);
                    _renderStatus = renderStatus;
                    _pushStateReset = true;
                    return Batch();
                }

                _renderGapFrames = 0;
                TrackInputTimeline(in frame, in sourceRange);
                if (!_sourceTimelineInitialized)
                {
                    _sourceTimelineInitialized = true;
                    _sourceOriginSample = sourceRange.StartSample;
                }

                _renderStatus = renderStatus;
                if (_pathChangeGuard.ObservePlaybackGain(frame.PlaybackGain, _nextTargetSample))
                {
                    _pushPathChangeGuarded = true;
                    _decisionGeneration++;
                    _decisions.Reset();
                }

                checked
                {
                    try
                    {
                        AppendPostAecEvidence(in frame);
                        int length = (int)((ulong)frame.FrameCount * frame.Channels);
                        ReadOnlySpan<float> span = microphone.Span;
                        ReadOnlyMemory<float> renderReference = frame.RenderReference;
                        _resampler.Append(span.Slice(0, length), renderReference.Span.Slice(0, length), frame.Channels, frame.SampleRate, _resampledPairHandler);
                        ResolvePendingObservations(forceFallback: false);
                        return Batch();
                    }
                    catch (Exception exception)
                    {
                        MarkFaulted(exception);
                        ResetPipeline();
                        _pushStateReset = true;
                        throw;
                    }
                }
            }
            finally
            {
                _alignmentStage.DelayHint = null;
            }
        }
    }

    public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (window <= TimeSpan.Zero)
                return default;

            int requiredDurationMs = BargeInTuning.NormalizeMinDurationMs(minDurationMs);
            return _decisions.AggregateRecent(window.TotalMilliseconds, requiredDurationMs, minRms, BargeInDecisionParameters.Default);
        }
    }

    public int DrainResolvedQualities(Span<ResolvedNearEndQuality> destination)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (destination.IsEmpty || _resolvedQualityCount == 0)
                return 0;

            int count = Math.Min(destination.Length, _resolvedQualityCount);
            for (int i = 0; i < count; i++)
            {
                destination[i] = _resolvedQualities[_resolvedQualityHead];
                _resolvedQualities[_resolvedQualityHead] = default;
                _resolvedQualityHead = (_resolvedQualityHead + 1) % _resolvedQualities.Length;
            }

            _resolvedQualityCount -= count;
            return count;
        }
    }

    public bool SupportsSpeakerConditioning => _dtd.SupportsSpeakerConditioning;

    public int SpeakerEmbeddingDimension => _dtd.SpeakerEmbeddingDimension;

    public string? ExpectedSpeakerEncoderSha256 => _dtd.ExpectedSpeakerEncoderSha256;

    public string? ExpectedSpeakerEncoderId => _dtd.ExpectedSpeakerEncoderId;

    public int? ExpectedEnrollmentWindowMs => _dtd.ExpectedEnrollmentWindowMs;

    public void SetSpeakerEmbedding(ReadOnlySpan<float> embedding)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _dtd.SetSpeakerEmbedding(embedding);
        }
    }

    public void ClearSpeakerEmbedding()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _dtd.ClearSpeakerEmbedding();
            _hasSpeakerConditioning = false;
            _targetProbability = 0f;
            _smoothedTargetProbability = 0f;
            _targetNearEndSpeech = false;
        }
    }

    public void ResetSpeakerState()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _dtd.ResetSpeakerState();
            _targetProbability = 0f;
            _smoothedTargetProbability = 0f;
            _targetNearEndSpeech = false;
        }
    }

    public bool TryDequeueLinearAecHop(Span<float> sampleDestination, out long streamEpoch, out long startSample, out long endSampleExclusive, out bool isConverged)
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            if (_linearAecQueueMeta is null || _linearAecQueueSamples is null || _linearAecQueueCount == 0 || sampleDestination.Length < 320)
            {
                streamEpoch = 0;
                startSample = 0;
                endSampleExclusive = 0;
                isConverged = false;
                return false;
            }

            LinearAecHopMeta meta = _linearAecQueueMeta[_linearAecQueueHead];
            _linearAecQueueSamples.AsSpan(_linearAecQueueHead * 320, 320).CopyTo(sampleDestination);
            _linearAecQueueMeta[_linearAecQueueHead] = default;
            _linearAecQueueHead = (_linearAecQueueHead + 1) % LinearAecQueueCapacity;
            _linearAecQueueCount--;
            streamEpoch = meta.StreamEpoch;
            startSample = meta.StartSourceSample;
            endSampleExclusive = meta.EndSourceSampleExclusive;
            isConverged = meta.IsConverged;
            return true;
        }
    }

    public RenderAwareBargeInSnapshot GetSnapshot()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            RuntimeEchoProfileSnapshot latestEchoProfile = _metrics.HasEchoProfileSample ? _echoProfile.Snapshot(_metrics.LastEchoProfileRenderRms) : default;
            return _metrics.BuildSnapshot(
                _hasObservation,
                _probability,
                _smoothedProbability,
                _nearEndSpeech,
                in _alignment,
                _streamEpoch,
                _lastStartSample,
                _lastEndSample,
                _renderStatus,
                _faulted,
                _pathChangeGuard,
                _nextTargetSample,
                TargetSampleRate,
                _hasSpeakerConditioning,
                _targetProbability,
                _smoothedTargetProbability,
                _targetNearEndSpeech,
                _linearAec?.IsMainFilterActive ?? false,
                latestEchoProfile);
        }
    }

    public void ResetDecisionState()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            _decisionGeneration++;
            _decisions.Reset();
        }
    }

    public void ResetStream()
    {
        lock (_sync)
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            ResetPipeline();
        }
    }

    public void Dispose()
    {
        lock (_sync)
        {
            if (!_disposed)
            {
                _disposed = true;
                _delayEstimator?.Dispose();
                _dtd.Dispose();
                _renderBuffer.Reset();
                _decisions.Reset();
                ClearPendingObservations();
                ClearResolvedQualities();
                ClearLinearAecQueue();
                ResetEchoProfile();
            }
        }
    }

    private static bool CanProcess(in DuplexAudioFrame frame, ReadOnlyMemory<float> microphone, in CaptureSignalTimeline microphoneTimeline)
    {
        if (frame.SampleRate == 0 || frame.Channels == 0 || frame.FrameCount == 0)
            return false;

        ulong num = (ulong)frame.FrameCount * (ulong)frame.Channels;
        if (num > int.MaxValue)
            return false;

        if (frame.RenderReference.Length < (int)num || !microphoneTimeline.IsValid || microphone.Length < (int)num)
            return false;

        return !frame.RenderTimeline.IsValid || frame.RenderTimeline.Length == (long)num;
    }

    private bool HasRenderDiscontinuity(in DuplexAudioFrame frame)
    {
        RenderSignalTimeline next = frame.RenderTimeline;
        if (_renderGapFrames > 0 && !next.IsValid)
            return true;
        return next.IsValid && (next.HasDiscontinuity || (_lastRenderTimeline.IsValid && !_lastRenderTimeline.IsContiguousWith(in next)));
    }

    private void TrackInputTimeline(in DuplexAudioFrame frame, in CaptureRange source)
    {
        _inputSampleRate = frame.SampleRate;
        _inputChannels = frame.Channels;
        _streamEpoch = source.StreamEpoch;
        _expectedSourceSample = source.EndSampleExclusive;
        if (frame.RenderTimeline.IsValid)
            _lastRenderTimeline = frame.RenderTimeline;
    }

    private void ResetForRenderLoss(in DuplexAudioFrame frame, in CaptureRange source, RenderTimelineStatus status)
    {
        // A second gap during reacquisition cannot renew an unverified delay.
        double? delay = _alignment.IsAligned ? _alignment.DelaySamples : null;
        if (_renderGapFrames > 0)
            delay = _heldDelaySamples;

        long gapFrames = _renderGapFrames + frame.FrameCount;
        bool canHold = status == RenderTimelineStatus.Gap && _lastRenderTimeline.IsValid && gapFrames * 1000 <= (long)frame.SampleRate * MaxRenderGapMs;
        ResetPipeline();
        if (canHold && delay.HasValue)
        {
            // Keep only the delay and continuity checks. PCM, decisions and learning
            // restart with a new source origin on the first valid callback.
            TrackInputTimeline(in frame, in source);
            _renderGapFrames = gapFrames;
            _heldDelaySamples = delay;
        }
    }

    private static RenderTimelineStatus ResolveRenderStatus(in DuplexAudioFrame frame)
    {
        if (frame.RenderTimeline.IsValid)
            return frame.RenderTimeline.Status;
        if (frame.RenderTimeline != default)
            return RenderTimelineStatus.Missing;
        return !frame.RenderReference.IsEmpty ? RenderTimelineStatus.Valid : RenderTimelineStatus.Missing;
    }

    private void OnResampledPair(float microphone, float render)
    {
        _renderBuffer.Append(render, _nextTargetSample);
        _microphoneHop[_hopFill] = microphone;
        _renderHop[_hopFill] = render;
        _hopFill++;
        _nextTargetSample++;
        if (_hopFill != 320)
            return;

        _pushHopCount++;
        long hopStartSample = _nextTargetSample - 320;
        _hopFill = 0;
        _coherenceAnalyzer.AppendMicrophoneHop(_microphoneHop, out double captureRms);

        RenderDelayEstimate localEstimate = _delayEstimator?.Process(_renderHop, _microphoneHop) ?? default;
        if (localEstimate.HasEstimate && localEstimate.IsRefined)
            _alignmentStage.LastRefinedEstimateSample = hopStartSample;

        RenderDelayEstimate estimate = _alignmentStage.SelectDelayEstimate(localEstimate, hopStartSample);
        _metrics.RecordDelaySelection(in localEstimate, in estimate);
        _alignment = estimate.HasEstimate ? _delayTracker.Observe(hopStartSample, in estimate) : _delayTracker.Advance(hopStartSample);
        if (_alignment.PathChanged)
        {
            ResetModelForPathChange();
            return;
        }

        // Run Two-Path Pure Linear PBFDAF continuously on raw 16 kHz (mic, render) BEFORE _renderHop is overwritten with delayed render.
        if (_linearAec is not null && _linearAecHop is not null)
        {
            int? linearDelayHint = _alignment.IsAligned
                ? (int)Math.Round(_alignment.DelaySamples)
                : (localEstimate.HasEstimate ? (int)Math.Round(localEstimate.DelaySamples) : null);
            _linearAec.Process(_microphoneHop, _renderHop, _linearAecHop, _previousNearEndProbability, linearDelayHint);
            if (_pushQualityObservationEnabled)
            {
                long linearStartSource = MapTargetToSource(hopStartSample);
                long linearEndSource = MapTargetToSource(hopStartSample + 320);
                if (linearEndSource > linearStartSource)
                    EnqueueLinearAecHop(_streamEpoch, linearStartSource, linearEndSource, _linearAec.IsMainFilterActive, _linearAecHop);
            }
        }

        double effectiveDelaySamples;
        double effectiveAlignmentConfidence;
        if (_alignment.IsAligned)
        {
            _heldDelaySamples = null;
            _unalignedSearchedActiveHops = 0;
            if (_usedUnalignedFallback)
            {
                ResetModelForPathChange();
                return;
            }

            effectiveDelaySamples = _alignment.DelaySamples;
            effectiveAlignmentConfidence = _alignment.Confidence;
        }
        else if (_heldDelaySamples is double heldDelay && _nextTargetSample <= GapDelayHoldoverSamples)
        {
            // The old delay can position a fresh render window but cannot authorize echo learning.
            effectiveDelaySamples = heldDelay;
            effectiveAlignmentConfidence = 0;
            _usedUnalignedFallback = true;
        }
        else
        {
            if (_heldDelaySamples.HasValue)
                ResetModelForPathChange();

            if (_nextTargetSample < _unalignedSearchFloorSamples)
                return;
            if (captureRms > 1e-4)
            {
                // If main AEC is actively cancelling an echo path (post-AEC residual << capture),
                // an acoustic echo physically exists outside our current lock; do not fall back to
                // bogus zero-delay alignment. Only treat the stream as zero-echo (e.g. headphones)
                // when post-AEC shows no substantial echo cancellation.
                bool aecCancellingEcho = _postAecTimelineSeen &&
                    _postAecBuffer.TryRead(hopStartSample, _postAecHop) &&
                    DspHopMath.Rms(_postAecHop) < captureRms * UnalignedFallbackAecCancellationRatio;
                if (aecCancellingEcho)
                {
                    _unalignedSearchedActiveHops = 0;
                    if (_usedUnalignedFallback)
                        ResetModelForPathChange();
                    return;
                }

                _unalignedSearchedActiveHops++;
            }
            if (_unalignedSearchedActiveHops < UnalignedFallbackRequiredActiveHops)
                return;

            // After searching the full tracked delay range with no echo lock and no active AEC
            // cancellation (e.g. headphones or near-end-dominated speech), allow zero-delay DTD
            // inference with zero alignment confidence so echo-profile learning stays gated off.
            _usedUnalignedFallback = true;
            effectiveDelaySamples = 0.0;
            effectiveAlignmentConfidence = 0.0;
        }

        double startSample = (double)hopStartSample - effectiveDelaySamples;
        if (!_renderBuffer.TryRead(startSample, _renderHop))
            return;

        RenderAwareDtdObservation? renderAwareDtdObservation = _linearAec is not null && _linearAecHop is not null && !_usedUnalignedFallback
            ? _dtd.Process(_microphoneHop, _renderHop, _linearAecHop, hasAfterAec: true, 1u, 16000u)
            : _dtd.Process(_microphoneHop, _renderHop, 1u, 16000u);
        if (!renderAwareDtdObservation.HasValue)
            return;

        RenderAwareDtdObservation observation = renderAwareDtdObservation.GetValueOrDefault();
        _pushObservationCount++;
        _hasObservation = true;
        _probability = observation.Probability;
        _smoothedProbability = observation.SmoothedProbability;
        _nearEndSpeech = observation.IsNearEndSpeech;
        _previousNearEndProbability = observation.Probability;
        _hasSpeakerConditioning = observation.HasSpeakerConditioning;
        _targetProbability = observation.TargetProbability;
        _smoothedTargetProbability = observation.SmoothedTargetProbability;
        _targetNearEndSpeech = observation.IsTargetNearEndSpeech;

        double renderRms = DspHopMath.Rms(_renderHop);
        double renderCorrelation = _coherenceAnalyzer.ComputeMicrophoneRenderCorrelation(_renderBuffer, startSample, hopLength: 320);
        _metrics.RecordDtdObservation(observation.IsNearEndSpeech, captureRms, renderCorrelation);

        long startSourceSample = MapTargetToSource(hopStartSample);
        long endSourceSample = MapTargetToSource(hopStartSample + 320);
        _lastStartSample = startSourceSample;
        _lastEndSample = endSourceSample;
        if (_pushDecisionEnabled || _pushEchoLearningEnabled || _pushQualityObservationEnabled)
        {
            bool decisionDiscontinuityPending = _pushDecisionEnabled && _decisionDiscontinuityPending;
            if (_pushDecisionEnabled)
                _decisionDiscontinuityPending = false;
            EnqueuePendingObservation(new PendingDtdObservation(
                hopStartSample,
                hopStartSample + 320,
                _pushDecisionEnabled,
                _pushEchoLearningEnabled && !_heldDelaySamples.HasValue,
                observation.IsNearEndSpeech,
                observation.Probability,
                observation.SmoothedProbability,
                captureRms,
                renderRms,
                renderCorrelation,
                effectiveAlignmentConfidence,
                _streamEpoch,
                startSourceSample,
                endSourceSample,
                decisionDiscontinuityPending,
                effectiveDelaySamples,
                _decisionGeneration,
                observation.HasSpeakerConditioning,
                observation.TargetProbability,
                observation.SmoothedTargetProbability));
            ResolvePendingObservations(forceFallback: false);
        }
    }

    private void AppendPostAecEvidence(in DuplexAudioFrame frame)
    {
        CaptureSignalTimeline timeline = frame.CaptureAfterAecTimeline;
        ReadOnlyMemory<float> audio = frame.CaptureAfterAecValid;
        if (!timeline.IsValid || audio.IsEmpty)
            return;

        _postAecResampler.Append(in timeline, frame.CaptureAfterAec, frame.SampleRate, frame.Channels, _sourceOriginSample, _streamEpoch, _postAecBuffer);
        _postAecTimelineSeen = true;
    }

    private void EnqueuePendingObservation(in PendingDtdObservation observation)
    {
        if (_pendingObservationCount == _pendingObservations.Length)
            ResolvePendingObservations(forceFallback: true);

        if (_pendingObservationCount == _pendingObservations.Length)
        {
            // The queue is bounded by the maximum tracked delay. Losing the oldest
            // item is preferable to retaining unbounded callback state; resolve it
            // as model-only evidence before overwriting the slot.
            ResolveOnePendingObservation(hasPostAecEvidence: false, forceFallback: true);
        }

        int index = (_pendingObservationHead + _pendingObservationCount) % _pendingObservations.Length;
        _pendingObservations[index] = observation;
        _pendingObservationCount++;
    }

    private void ResolvePendingObservations(bool forceFallback)
    {
        while (_pendingObservationCount > 0)
        {
            PendingDtdObservation observation = _pendingObservations[_pendingObservationHead];
            bool hasPostAecEvidence = _postAecTimelineSeen && _postAecBuffer.TryRead(observation.StartSample, _postAecHop);
            bool expired = forceFallback ||
                (!_postAecTimelineSeen && _nextTargetSample - observation.EndSampleExclusive >= _postAecWaitSamples) ||
                (_postAecTimelineSeen && _postAecBuffer.Count > 0 && _postAecBuffer.StartSample > observation.StartSample);
            if (!hasPostAecEvidence && !expired)
                break;

            ResolveOnePendingObservation(hasPostAecEvidence, forceFallback: expired);
        }
    }

    private void ResolveOnePendingObservation(bool hasPostAecEvidence, bool forceFallback)
    {
        PendingDtdObservation observation = _pendingObservations[_pendingObservationHead];
        _pendingObservations[_pendingObservationHead] = default;
        _pendingObservationHead = (_pendingObservationHead + 1) % _pendingObservations.Length;
        _pendingObservationCount--;

        double postAecRms = double.NaN;
        double residualRatio = double.NaN;
        double postAecRenderCorrelation = double.NaN;
        if (hasPostAecEvidence)
        {
            postAecRms = DspHopMath.Rms(_postAecHop);
            double inputRms = observation.CaptureRms;
            residualRatio = inputRms > 1e-4 ? postAecRms / inputRms : double.PositiveInfinity;
            long postWindowStart = observation.EndSampleExclusive - _postAecWindow.Length;
            if (postWindowStart >= _postAecBuffer.StartSample && _postAecBuffer.TryRead(postWindowStart, _postAecWindow))
            {
                postAecRenderCorrelation = _coherenceAnalyzer.ComputeSignalRenderCorrelation(_postAecWindow, _renderBuffer, postWindowStart - observation.DelaySamples);
            }
            else
            {
                postAecRenderCorrelation = _coherenceAnalyzer.ComputeSignalRenderCorrelation(_postAecHop, _renderBuffer, observation.StartSample - observation.DelaySamples);
            }

            _metrics.RecordPostAecEvidence(postAecRms, residualRatio, observation.RenderCorrelation, postAecRenderCorrelation);
        }
        else
        {
            _metrics.RecordMissingPostAecEvidence(observation.RenderCorrelation);
        }

        _echoProfile.Advance(20.0, observation.RenderRms);
        RuntimeEchoProfileSnapshot profile = _echoProfile.Snapshot(observation.RenderRms);
        var evidence = new RenderAwareDtdFrameEvidence(
            observation.DecisionEnabled,
            observation.EchoLearningEnabled,
            observation.IsNearEndSpeech,
            observation.Probability,
            observation.SmoothedProbability,
            observation.CaptureRms,
            observation.RenderRms,
            observation.RenderCorrelation,
            observation.AlignmentConfidence,
            hasPostAecEvidence,
            postAecRms,
            residualRatio,
            postAecRenderCorrelation);
        RenderAwareDtdEvidenceDecision evidenceDecision = _evidencePolicy.Evaluate(in evidence, in profile);
        if (_pathChangeGuard.ObservePolicyDecision(evidenceDecision.AcousticPathChange, observation.StartSample, out bool pathChangeGuarded))
            _decisions.Reset();
        _pushPathChangeGuarded |= pathChangeGuarded;
        _metrics.RecordEvidenceDecision(evidenceDecision.EchoLike, evidenceDecision.PreservedNearEnd);
        if (observation.EndSourceSampleExclusive > observation.StartSourceSample)
        {
            EnqueueResolvedQuality(new ResolvedNearEndQuality(
                observation.StreamEpoch,
                observation.StartSourceSample,
                observation.EndSourceSampleExclusive,
                observation.Probability,
                observation.IsNearEndSpeech && !pathChangeGuarded,
                evidenceDecision.EchoLike || pathChangeGuarded));
        }

        if (observation.DecisionEnabled && observation.DecisionGeneration == _decisionGeneration)
        {
            string reason = pathChangeGuarded
                ? "acoustic-path-change-guard"
                : forceFallback && !hasPostAecEvidence ? "render-aware-dtd-no-post-aec-evidence" : evidenceDecision.Reason;
            // A rejected frame either carries positive causal echo evidence or it merely
            // failed to carry near-end evidence. Only the former justifies erasing
            // previously earned near-end duration in full. The path-change guard
            // deliberately suppresses confirmation while the acoustic path is unsettled, so
            // it keeps full decay as well.
            double fusedProb = 0.50 * observation.Probability + 0.50 * observation.SmoothedProbability;
            double rejectDecay = evidenceDecision.EchoLike || pathChangeGuarded
                ? CausalEchoRejectDecay
                : fusedProb >= 0.40 ? ModerateSpeechDipRejectDecay : EvidenceAbsentRejectDecay;
            double requiredPostAecRms = hasPostAecEvidence ? _postAecNoiseFloor.RequiredPostAecRms : 0.0;
            _decisions.Add(new NearEndFrameDecision(
                20.0,
                evidenceDecision.Accepted && !pathChangeGuarded,
                evidenceDecision.EchoLike,
                RenderActive: true,
                observation.CaptureRms,
                requiredPostAecRms,
                rejectDecay,
                reason,
                observation.StreamEpoch,
                observation.StartSourceSample,
                observation.EndSourceSampleExclusive,
                observation.HasDiscontinuity,
                PostAecResidualRatio: hasPostAecEvidence ? residualRatio : double.NaN,
                RenderCorrelation: observation.RenderCorrelation,
                PostAecRenderCorrelation: postAecRenderCorrelation,
                PostAecRms: hasPostAecEvidence ? postAecRms : double.NaN,
                FrameEvidenceWeight: evidenceDecision.EvidenceWeight,
                HasSpeakerConditioning: observation.HasSpeakerConditioning,
                TargetProbability: observation.TargetProbability,
                SmoothedTargetProbability: observation.SmoothedTargetProbability));
        }

        if (hasPostAecEvidence)
        {
            bool nearEndLikely = evidenceDecision.Accepted || observation.IsNearEndSpeech || observation.Probability >= 0.45f;
            _postAecNoiseFloor.Observe(postAecRms, nearEndLikely);
        }

        double strongestCorrelation = Math.Max(Math.Abs(observation.RenderCorrelation), double.IsFinite(postAecRenderCorrelation) ? Math.Abs(postAecRenderCorrelation) : 0);
        bool guardedEchoLearning = pathChangeGuarded &&
            observation.EchoLearningEnabled &&
            hasPostAecEvidence &&
            Math.Max(observation.RenderRms, _echoProfile.EffectiveRenderRms) > 1e-5 &&
            observation.CaptureRms > 1e-4 &&
            strongestCorrelation >= GuardedEchoLearningMinimumCorrelation;
        bool observedEcho = evidenceDecision.TrustedEcho || guardedEchoLearning;
        if (observedEcho)
            _echoProfile.ObserveEcho(in evidence, evidenceDecision.TrustedEcho, 20.0);
        _metrics.RecordEchoProfileSample(observation.RenderRms, trustedEchoObserved: observedEcho);
    }

    private void ClearPendingObservations()
    {
        Array.Clear(_pendingObservations);
        _pendingObservationHead = 0;
        _pendingObservationCount = 0;
    }

    private void EnqueueResolvedQuality(in ResolvedNearEndQuality quality)
    {
        if (_resolvedQualityCount == _resolvedQualities.Length)
        {
            _resolvedQualityHead = (_resolvedQualityHead + 1) % _resolvedQualities.Length;
            _resolvedQualityCount--;
        }

        int index = (_resolvedQualityHead + _resolvedQualityCount) % _resolvedQualities.Length;
        _resolvedQualities[index] = quality;
        _resolvedQualityCount++;
    }

    private void ClearResolvedQualities()
    {
        Array.Clear(_resolvedQualities);
        _resolvedQualityHead = 0;
        _resolvedQualityCount = 0;
    }

    private void EnqueueLinearAecHop(long streamEpoch, long startSourceSample, long endSourceSampleExclusive, bool isConverged, ReadOnlySpan<float> samples)
    {
        if (_linearAecQueueMeta is null || _linearAecQueueSamples is null)
            return;

        if (_linearAecQueueCount == LinearAecQueueCapacity)
        {
            _linearAecQueueHead = (_linearAecQueueHead + 1) % LinearAecQueueCapacity;
            _linearAecQueueCount--;
        }

        int slot = (_linearAecQueueHead + _linearAecQueueCount) % LinearAecQueueCapacity;
        _linearAecQueueMeta[slot] = new LinearAecHopMeta(streamEpoch, startSourceSample, endSourceSampleExclusive, isConverged);
        samples.Slice(0, 320).CopyTo(_linearAecQueueSamples.AsSpan(slot * 320, 320));
        _linearAecQueueCount++;
    }

    private void ClearLinearAecQueue()
    {
        if (_linearAecQueueMeta is not null)
            Array.Clear(_linearAecQueueMeta);
        _linearAecQueueHead = 0;
        _linearAecQueueCount = 0;
    }

    private void MarkFaulted(Exception exception)
    {
        _faulted = true;
        _faultException ??= exception;
        _logger.LogError(exception, "Render-aware DTD detector entered a terminal fault state.");
    }

    private long MapTargetToSource(long targetSample)
    {
        double a = (double)targetSample * ((double)_inputSampleRate * (double)_inputChannels / 16000.0);
        return checked(_sourceOriginSample + (long)Math.Round(a));
    }

    private void ResetModelForPathChange()
    {
        _heldDelaySamples = null;
        _usedUnalignedFallback = false;
        _dtd.Reset();
        _linearAec?.Reset();
        ClearLinearAecQueue();
        _decisionGeneration++;
        _decisions.Reset();
        ClearPendingObservations();
        ResetEchoProfile();
        _hasObservation = false;
        _probability = 0f;
        _smoothedProbability = 0f;
        _nearEndSpeech = false;
        _previousNearEndProbability = 0f;
        _hasSpeakerConditioning = false;
        _targetProbability = 0f;
        _smoothedTargetProbability = 0f;
        _targetNearEndSpeech = false;
        _decisionDiscontinuityPending = true;
        _pushStateReset = true;
    }

    private DtdProcessBatch Batch()
        => new(
            _pushHopCount,
            _pushObservationCount,
            _pushObservationCount > 0,
            _nearEndSpeech,
            _pushStateReset,
            _renderStatus,
            _pushPathChangeGuarded || _pathChangeGuard.IsActiveAt(_nextTargetSample));

    private void ResetPipeline()
    {
        _dtd.Reset();
        _linearAec?.Reset();
        ClearLinearAecQueue();
        _delayEstimator?.Reset();
        _delayTracker.Reset();
        _renderBuffer.Reset();
        _postAecBuffer.Reset();
        _postAecResampler.Reset();
        _resampler.Reset();
        _decisionGeneration++;
        _decisions.Reset();
        ClearPendingObservations();
        ClearResolvedQualities();
        _echoProfile.Reset();
        _coherenceAnalyzer.Reset();
        _postAecNoiseFloor.Reset();
        _pathChangeGuard.Reset();
        _metrics.Reset();
        _inputSampleRate = 0u;
        _inputChannels = 0u;
        _streamEpoch = 0L;
        _nextTargetSample = 0L;
        _sourceOriginSample = 0L;
        _expectedSourceSample = 0L;
        _hopFill = 0;
        _sourceTimelineInitialized = false;
        _hasObservation = false;
        _probability = 0f;
        _smoothedProbability = 0f;
        _nearEndSpeech = false;
        _previousNearEndProbability = 0f;
        _hasSpeakerConditioning = false;
        _targetProbability = 0f;
        _smoothedTargetProbability = 0f;
        _targetNearEndSpeech = false;
        _alignment = default;
        _lastStartSample = 0L;
        _lastEndSample = 0L;
        _lastRenderTimeline = default;
        _postAecTimelineSeen = false;
        _renderStatus = RenderTimelineStatus.Unavailable;
        _decisionDiscontinuityPending = true;
        _alignmentStage.Reset();
        _renderGapFrames = 0;
        _heldDelaySamples = null;
        _unalignedSearchedActiveHops = 0;
        _usedUnalignedFallback = false;
    }

    private void ResetEchoProfile()
    {
        _echoProfile.Reset();
        _metrics.ResetEchoStats();
    }

    DtdProcessBatch IPlaybackBargeInDetector.Push(
        in DuplexAudioFrame frame,
        RenderDelayHint? primaryAecDelay,
        bool decisionEnabled,
        bool echoLearningEnabled,
        bool qualityObservationEnabled)
        => Push(in frame, primaryAecDelay, decisionEnabled, echoLearningEnabled, qualityObservationEnabled);
}
