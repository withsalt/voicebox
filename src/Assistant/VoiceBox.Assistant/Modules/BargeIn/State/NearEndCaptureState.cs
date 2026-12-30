using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Lock-free internal collaborator (guarded by <c>NearEndCoordinator._stateLock</c>) owning
/// confirmed capture lifecycle (Idle / Pending / DirectFeed / Draining), feed watermarks,
/// pending-capture expiry timer slot, end-drain finalization, and capture start/activation planning.
/// </summary>
internal sealed class NearEndCaptureState
{
    public enum Status
    {
        Idle,
        Pending,
        DirectFeed,
        Draining,
    }

    public readonly record struct SpeechOrigin(long StreamEpoch, long EarliestEndpointSample)
    {
        public bool PredatesSpeech(long streamEpoch, long endpointSample)
            => streamEpoch > 0 && streamEpoch == StreamEpoch && endpointSample < EarliestEndpointSample;
    }

    public readonly record struct FeedReservation(long TurnId, long StreamEpoch, long StartSample, long EndSampleExclusive)
    {
        public bool IsValid => TurnId != 0 && EndSampleExclusive > StartSample;
    }

    public readonly record struct DrainOutcome(string Reason, long StreamEpoch, long TargetSample, long FedThroughSample, long MissingSamples);

    public readonly record struct FeedDecision(long TurnId, bool Handled, FeedReservation Reservation, bool Finalized, TimeSpan SpeechDuration, DrainOutcome Outcome)
    {
        public static FeedDecision NotHandled => default;
    }

    public readonly record struct Finalization(bool Claimed, long TurnId, TimeSpan SpeechDuration, DrainOutcome Outcome)
    {
        public static Finalization None => default;
    }

    public readonly record struct PendingCapture(long TurnId, NearEndCapturePlan Plan, NearEndConfirmationLease Lease);

    public readonly record struct CommitIntent(bool IsPending, NearEndCapturePlan PendingPlan, long FirstFeedSample, bool RebasedAfterStreamEpochChange, double SpeechDurationMs, SpeechOrigin SpeechOrigin)
    {
        public static CommitIntent Pending(NearEndCapturePlan plan, double speechDurationMs, SpeechOrigin speechOrigin)
            => new(true, plan, 0, false, speechDurationMs, speechOrigin);

        public static CommitIntent Immediate(long firstFeedSample, bool rebased, double speechDurationMs, SpeechOrigin speechOrigin)
            => new(false, default, firstFeedSample, rebased, speechDurationMs, speechOrigin);
    }

    public readonly record struct ActivationIntent(bool CanActivate, long StreamEpoch, long StartSample, long EndSampleExclusive, bool Rebased, bool LocatedVad, double SpeechDurationMs)
    {
        public static ActivationIntent NotReady => default;

        public static ActivationIntent Activate(long streamEpoch, long startSample, long endSampleExclusive, bool rebased, bool locatedVad, double speechDurationMs)
            => new(true, streamEpoch, startSample, endSampleExclusive, rebased, locatedVad, speechDurationMs);
    }

    private long _activeTurnId;
    private PendingCapture? _pending;
    private ITimer? _pendingTimer;
    private SpeechOrigin _speechOrigin;
    private long _feedStreamEpoch;
    private long _nextSample;
    private long _directFeedSamples;
    private int _feedsInFlight;
    private int _endpointObservationsInFlight;
    private bool _drainForced;
    private bool _finalizationClaimed;
    private string _drainReason = "none";
    private long _drainStreamEpoch;
    private long _drainTargetSample;
    private long _drainDeadlineSample;
    private TimeSpan _drainSpeechDuration;
    private double _speechDurationMs;
    private double _silenceMs;
    private string _preRollSource = "none";
    private int _preRollSamples;

    public Status State { get; private set; }

    public long ActiveTurnId => _activeTurnId;

    public bool DirectFeed => State is Status.DirectFeed or Status.Draining;

    public bool Pending => State == Status.Pending;

    public long DirectFeedNextSample => _nextSample;

    public long DirectFeedSamples => _directFeedSamples;

    public int DirectFeedsInFlight => _feedsInFlight;

    public string PreRollSource => _preRollSource;

    public int PreRollSamples => _preRollSamples;

    public SpeechOrigin CurrentSpeechOrigin => _speechOrigin;

    public bool HasPendingCapture => State == Status.Pending && _pending.HasValue && _activeTurnId == _pending.Value.TurnId;

    public long ReadActiveTurnIdVolatile() => Volatile.Read(ref _activeTurnId);

    public ITimer? ReplacePendingTimer(ITimer timer)
    {
        ArgumentNullException.ThrowIfNull(timer);
        ITimer? previous = _pendingTimer;
        _pendingTimer = timer;
        return previous;
    }

    public ITimer? TakePendingTimerForDispose()
    {
        ITimer? timer = _pendingTimer;
        _pendingTimer = null;
        return timer;
    }

    public void Start(long turnId, long streamEpoch, long firstFeedSample, double speechDurationMs, string preRollSource, int preRollSamples, in SpeechOrigin speechOrigin)
    {
        Volatile.Write(ref _activeTurnId, turnId);
        _pending = null;
        _speechOrigin = speechOrigin;
        ResetDrainFields();
        State = Status.DirectFeed;
        _feedStreamEpoch = streamEpoch;
        _nextSample = firstFeedSample;
        _directFeedSamples = 0;
        _speechDurationMs = speechDurationMs;
        _silenceMs = 0;
        _preRollSource = preRollSource;
        _preRollSamples = preRollSamples;
    }

    public void BeginPending(long turnId, in NearEndCapturePlan plan, in NearEndConfirmationLease lease, double speechDurationMs, in SpeechOrigin speechOrigin)
    {
        Volatile.Write(ref _activeTurnId, turnId);
        _pending = new PendingCapture(turnId, plan, lease);
        _speechOrigin = speechOrigin;
        ResetDrainFields();
        State = Status.Pending;
        _feedStreamEpoch = plan.StreamEpoch;
        _nextSample = plan.StartSample;
        _directFeedSamples = 0;
        _speechDurationMs = speechDurationMs;
        _silenceMs = 0;
        _preRollSource = lease.Selection.Source;
        _preRollSamples = lease.Selection.Samples;
    }

    public bool TryGetPending(out PendingCapture pending)
    {
        if (State == Status.Pending && _pending is { } value && _activeTurnId == value.TurnId)
        {
            pending = value;
            return true;
        }

        pending = default;
        return false;
    }

    public bool RebasePending(long streamEpoch, long endSample)
    {
        if (!TryGetPending(out PendingCapture pending))
            return false;
        if (pending.Plan.StreamEpoch == streamEpoch && pending.Plan.StartSample <= endSample)
            return false;

        _pending = pending with
        {
            Plan = pending.Plan with
            {
                StreamEpoch = streamEpoch,
                StartSample = endSample,
                EndpointVadCandidate = false,
                PreferEndpointVadStart = false,
            },
        };
        _feedStreamEpoch = streamEpoch;
        _nextSample = endSample;
        return true;
    }

    /// <summary>
    /// Clears stale endpoint-VAD expectations on a pending capture when a same-epoch discontinuity
    /// or VAD reset discards the active VAD speech segment without emitting <c>OnSpeechEnded</c>.
    /// </summary>
    public void ClearPendingEndpointVad()
    {
        if (!TryGetPending(out PendingCapture pending))
            return;
        if (!pending.Plan.EndpointVadCandidate && !pending.Plan.PreferEndpointVadStart && !pending.Lease.EndpointVadCandidate)
            return;

        _pending = pending with
        {
            Plan = pending.Plan with
            {
                EndpointVadCandidate = false,
                PreferEndpointVadStart = false,
            },
            Lease = pending.Lease with
            {
                EndpointVadCandidate = false,
            },
        };
    }

    public void RebaseDirectFeedOnDiscontinuity(long streamEpoch, long endSample)
    {
        if (State != Status.DirectFeed)
            return;

        if (_feedStreamEpoch != streamEpoch || endSample < _nextSample)
        {
            _feedStreamEpoch = streamEpoch;
            _nextSample = endSample;
        }
        else
        {
            _nextSample = Math.Max(_nextSample, endSample);
        }
    }

    public void ClearSpeechOrigin() => _speechOrigin = default;

    public bool EndpointPredatesSpeech(long streamEpoch, long endpointSample) => _speechOrigin.PredatesSpeech(streamEpoch, endpointSample);

    public bool ActivatePending(long streamEpoch, long firstFeedSample, double speechDurationMs)
    {
        if (State != Status.Pending)
            return false;

        _pending = null;
        State = Status.DirectFeed;
        ResetDrainFields();
        _feedStreamEpoch = streamEpoch;
        _nextSample = firstFeedSample;
        _speechDurationMs = speechDurationMs;
        _silenceMs = 0;
        return true;
    }

    public void Stop()
    {
        Volatile.Write(ref _activeTurnId, 0);
        _pending = null;
        _speechOrigin = default;
        State = Status.Idle;
        _feedStreamEpoch = 0;
        _nextSample = 0;
        _directFeedSamples = 0;
        _speechDurationMs = 0;
        _silenceMs = 0;
        _preRollSource = "none";
        _preRollSamples = 0;
        ResetDrainFields();
    }

    public void ResetFeedWatermark()
    {
        _feedStreamEpoch = 0;
        _nextSample = 0;
    }

    public void SetFeedWatermark(long streamEpoch, long sample)
    {
        _feedStreamEpoch = streamEpoch;
        _nextSample = sample;
    }

    public bool IsActive(long turnId) => _activeTurnId == turnId && State != Status.Idle;

    public void AddSamples(long turnId, int samples)
    {
        if (samples > 0 && _activeTurnId == turnId && State is Status.DirectFeed or Status.Draining)
            _directFeedSamples += samples;
    }

    public FeedDecision ReserveFeed(in MainAudioObservation observation, long currentGeneration, long currentStreamEpoch)
    {
        if (_activeTurnId == 0 || State is Status.Idle or Status.Pending || observation.Generation != currentGeneration || observation.StreamEpoch != currentStreamEpoch)
            return FeedDecision.NotHandled;

        long turnId = _activeTurnId;
        if (observation.HasDiscontinuity)
        {
            if (State == Status.Draining)
            {
                ForceEndDrain("capture-discontinuity");
            }
            else if (observation.StreamEpoch != _feedStreamEpoch || observation.EndSample < _nextSample)
            {
                _feedStreamEpoch = observation.StreamEpoch;
                _nextSample = observation.EndSample;
            }
            else
            {
                _nextSample = Math.Max(_nextSample, observation.EndSample);
            }
            return Claim(handled: true, default);
        }

        if (State == Status.Draining && observation.StreamEpoch != _drainStreamEpoch)
        {
            ForceEndDrain("stream-epoch-changed");
            return Claim(handled: true, default);
        }

        if (observation.StreamEpoch != _feedStreamEpoch)
        {
            _feedStreamEpoch = observation.StreamEpoch;
            _nextSample = observation.StartSample;
        }

        if (observation.EndSample <= _nextSample)
            return Claim(handled: true, default);

        long feedStart = Math.Max(observation.StartSample, _nextSample);
        long feedEnd = State == Status.Draining ? Math.Min(observation.EndSample, _drainTargetSample) : observation.EndSample;

        FeedReservation reservation = default;
        if (feedEnd > feedStart)
        {
            reservation = new FeedReservation(turnId, observation.StreamEpoch, feedStart, feedEnd);
            _feedStreamEpoch = observation.StreamEpoch;
            _nextSample = feedEnd;
            _feedsInFlight++;
        }

        if (State == Status.Draining && _feedStreamEpoch == _drainStreamEpoch && _nextSample >= _drainTargetSample && !_drainForced)
            _drainReason = "aligned";

        return reservation.IsValid ? new FeedDecision(turnId, true, reservation, false, TimeSpan.Zero, default) : Claim(handled: true, reservation);
    }

    public void CompleteFeed(long turnId, in FeedReservation reservation, bool failed)
    {
        _feedsInFlight--;
        if (failed && _activeTurnId == turnId && _feedStreamEpoch == reservation.StreamEpoch && _nextSample == reservation.EndSampleExclusive)
        {
            _nextSample = reservation.StartSample;
            if (State == Status.Draining)
                ForceEndDrain("asr-feed-failed");
        }
    }

    public void BeginEndpointObservation() => _endpointObservationsInFlight++;

    public Finalization CompleteEndpointObservation()
    {
        _endpointObservationsInFlight--;
        return ClaimFinalization(_activeTurnId);
    }

    public Finalization ObserveAudioFrame(long turnId, long streamEpoch, long endSampleExclusive, bool hasDiscontinuity, double frameMs, bool latestSpeechActive, int endSilenceMs, long timeoutSamples)
    {
        if (_activeTurnId != turnId || State is Status.Idle or Status.Pending)
            return Finalization.None;

        if (State == Status.Draining)
        {
            if (hasDiscontinuity || streamEpoch != _drainStreamEpoch)
            {
                ForceEndDrain("capture-discontinuity");
            }
            else
            {
                if (latestSpeechActive && endSampleExclusive > _drainTargetSample)
                    TryResumeFromDrain(streamEpoch);
                if (State == Status.Draining && endSampleExclusive >= _drainDeadlineSample)
                    ForceEndDrain("drain-timeout");
            }

            if (State == Status.Draining)
                return ClaimFinalization(turnId);
        }

        _speechDurationMs += frameMs;
        if (latestSpeechActive)
            _silenceMs = 0;
        else
            _silenceMs += frameMs;

        if (_silenceMs >= endSilenceMs)
        {
            BeginDrain(streamEpoch, endSampleExclusive, hasDiscontinuity, timeoutSamples);
            return ClaimFinalization(turnId);
        }

        return Finalization.None;
    }

    public bool TryResumeFromDrain(long streamEpoch)
    {
        if (State != Status.Draining || _drainForced || _finalizationClaimed || streamEpoch != _drainStreamEpoch)
            return false;

        ClearEndDrain();
        _silenceMs = 0;
        return true;
    }

    public void BeginDrain(long streamEpoch, long endSampleExclusive, bool hasDiscontinuity, long timeoutSamples)
    {
        if (_activeTurnId == 0 || State != Status.DirectFeed)
            return;

        State = Status.Draining;
        _drainForced = false;
        _finalizationClaimed = false;
        _drainReason = "none";
        _drainSpeechDuration = TimeSpan.FromMilliseconds(_speechDurationMs);
        _drainStreamEpoch = streamEpoch;
        _drainTargetSample = endSampleExclusive;
        _drainDeadlineSample = SaturatingAdd(endSampleExclusive, timeoutSamples);

        if (hasDiscontinuity || streamEpoch <= 0 || endSampleExclusive < 0)
            ForceEndDrain("invalid-capture-timeline");
        else if (_feedStreamEpoch == _drainStreamEpoch && _nextSample >= _drainTargetSample)
            _drainReason = "aligned";
    }

    public void ForceEndDrain(string reason)
    {
        if (State != Status.Draining || _finalizationClaimed)
            return;

        _drainForced = true;
        _drainReason = reason;
    }

    public bool TryClaimEndFinalization(out TimeSpan speechDuration, out DrainOutcome outcome)
    {
        speechDuration = TimeSpan.Zero;
        outcome = default;
        if (State != Status.Draining ||
            _finalizationClaimed ||
            _feedsInFlight != 0 ||
            _endpointObservationsInFlight != 0 ||
            (!_drainForced && (_feedStreamEpoch != _drainStreamEpoch || _nextSample < _drainTargetSample)))
        {
            return false;
        }

        _finalizationClaimed = true;
        speechDuration = _drainSpeechDuration;
        long fedThrough = _feedStreamEpoch == _drainStreamEpoch ? Math.Min(_nextSample, _drainTargetSample) : 0;
        outcome = new DrainOutcome(_drainReason, _drainStreamEpoch, _drainTargetSample, fedThrough, Math.Max(0, _drainTargetSample - fedThrough));
        return true;
    }

    public void ClearEndDrain()
    {
        ResetDrainFields();
        if (_activeTurnId == 0)
            State = Status.Idle;
        else if (State != Status.Pending)
            State = Status.DirectFeed;
    }

    public static bool TryBuildPlan(
        in BargeInDecision decision,
        NearEndTimeline timeline,
        long candidateStreamEpoch,
        long candidateMainStartSample,
        BargeInRuntimeOptions options,
        AssistantAudioFormat audioFormat,
        out NearEndCapturePlan plan)
    {
        plan = default;
        int preRollSamples = options.PreRollSamples;
        long maxAgeSamples = options.MaxCandidateAgeSamples;
        long recognitionLimitSamples = options.RecognitionAudioLimitSamples;
        if (timeline.TryGetCandidateStart(in decision, maxAgeSamples, out long vadStreamEpoch, out long vadStartSample, out bool waitForLocation))
        {
            long startSample = ClampStartToRecognitionLimit(Math.Max(0, vadStartSample - preRollSamples), in decision, vadStreamEpoch, recognitionLimitSamples);
            plan = new NearEndCapturePlan(
                vadStreamEpoch,
                startSample,
                "main-vad-timeline",
                !timeline.IsCurrentUnowned,
                PreferEndpointVadStart: false,
                Ready: false);
            return true;
        }

        if (candidateMainStartSample >= 0)
        {
            bool hasTimelineBounds = timeline.TryGetBounds(out long timelineEpoch, out _, out long timelineEnd) && timelineEpoch == candidateStreamEpoch;
            long fallbackEnd = hasTimelineBounds ? timelineEnd : -1;
            long rawStart = Math.Max(0, candidateMainStartSample - preRollSamples);
            long startSample = ClampStartToRecognitionLimit(rawStart, in decision, candidateStreamEpoch, recognitionLimitSamples, fallbackEnd);
            plan = new NearEndCapturePlan(
                candidateStreamEpoch,
                startSample,
                "main-candidate",
                EndpointVadCandidate: false,
                PreferEndpointVadStart: waitForLocation,
                Ready: false);
            return true;
        }

        if (!NearEndDecisionRules.HasUsableTimeline(in decision))
            return false;

        long historyStart = ComputeDecisionHistoryStart(in decision, options, audioFormat, preRollSamples);
        long clampedHistoryStart = ClampStartToRecognitionLimit(historyStart, in decision, decision.StreamEpoch, recognitionLimitSamples);
        plan = new NearEndCapturePlan(
            decision.StreamEpoch,
            clampedHistoryStart,
            "main-timeline",
            EndpointVadCandidate: false,
            PreferEndpointVadStart: waitForLocation,
            Ready: false);
        return true;
    }

    public static bool TryResolvePlanSegment(
        in NearEndCapturePlan plan,
        in BargeInDecision decision,
        NearEndTimeline timeline,
        int maxSamples,
        out ActiveNearEndPreRollSelection selection,
        out AudioSegment segment,
        out long trackGeneration)
    {
        segment = AudioSegment.Empty;
        trackGeneration = 0;
        selection = default;
        if (maxSamples <= 0 || !timeline.TryGetBounds(out long streamEpoch, out long retainedStart, out long endSample) || streamEpoch != plan.StreamEpoch)
        {
            return false;
        }

        long selectedStartSample = Math.Max(plan.StartSample, retainedStart);
        if (selectedStartSample >= endSample)
            return false;

        long length = endSample - selectedStartSample;
        if (length > maxSamples)
            return false;

        int samples = checked((int)length);
        segment = new AudioSegment(streamEpoch, selectedStartSample, endSample);
        trackGeneration = timeline.TrackGeneration;
        selection = new ActiveNearEndPreRollSelection(
            plan.Source,
            samples,
            plan.StreamEpoch,
            decision.StartSample,
            decision.EndSampleExclusive,
            selectedStartSample,
            endSample);
        return true;
    }

    public static CommitIntent PlanCommit(
        in NearEndConfirmationLease lease,
        long committedStreamEpoch,
        long committedTrackGeneration,
        long timelineGeneration,
        long timelineEndSample,
        (long Generation, long StartSample)? locatedVadStart,
        long resumedSpeechEndSample,
        bool endpointUnownedObserved,
        int preRollSamples,
        long recognitionAudioLimitSamples = 0,
        bool initialSegmentDowngraded = false)
    {
        BargeInDecision decision = lease.Decision;
        double speechMs = Math.Max(0, decision.AcceptedDurationMs);
        long originEpoch = decision.StreamEpoch;
        long earliestEndpointSample = decision.LatestFrameAccepted ? decision.EndSampleExclusive : decision.FirstAcceptedStartSample + 1;
        if (resumedSpeechEndSample > 0 && (originEpoch == 0 || originEpoch == committedStreamEpoch))
        {
            originEpoch = committedStreamEpoch;
            earliestEndpointSample = Math.Max(earliestEndpointSample, resumedSpeechEndSample);
        }

        var speechOrigin = new SpeechOrigin(originEpoch, earliestEndpointSample);
        if (!lease.IsReady)
        {
            NearEndCapturePlan pendingPlan = lease.CapturePlan;
            if (pendingPlan.PreferEndpointVadStart && locatedVadStart is { } located && located.Generation == timelineGeneration)
            {
                long candidateStart = Math.Min(pendingPlan.StartSample, Math.Max(0, located.StartSample - preRollSamples));
                long clampedStart = ClampStartToRecognitionLimit(candidateStart, in decision, pendingPlan.StreamEpoch, recognitionAudioLimitSamples);
                pendingPlan = pendingPlan with
                {
                    StartSample = clampedStart,
                    EndpointVadCandidate = !endpointUnownedObserved,
                    PreferEndpointVadStart = false,
                };
            }
            else if (recognitionAudioLimitSamples > 0)
            {
                long clampedStart = ClampStartToRecognitionLimit(pendingPlan.StartSample, in decision, pendingPlan.StreamEpoch, recognitionAudioLimitSamples);
                if (clampedStart != pendingPlan.StartSample)
                {
                    pendingPlan = pendingPlan with
                    {
                        StartSample = clampedStart,
                    };
                }
            }

            return CommitIntent.Pending(pendingPlan, speechMs, speechOrigin);
        }

        bool trackGenerationChanged = lease.InitialTrackGeneration != 0 &&
            committedTrackGeneration != 0 &&
            lease.InitialTrackGeneration != committedTrackGeneration;
        bool rebased = lease.Selection.StreamEpoch != committedStreamEpoch || trackGenerationChanged || initialSegmentDowngraded;
        long firstFeedSample = rebased ? timelineEndSample : lease.Selection.SelectedEndSample;
        return CommitIntent.Immediate(firstFeedSample, rebased, speechMs, speechOrigin);
    }

    public static ActivationIntent PlanActivation(
        in NearEndCapturePlan plan,
        in BargeInDecision decision,
        long streamEpoch,
        long retainedStartSample,
        long endSample,
        NearEndTimeline timeline,
        int preRollSamples,
        long maxCandidateAgeSamples,
        bool allowVadFallback,
        long recognitionAudioLimitSamples = 0)
    {
        bool rebased = streamEpoch != plan.StreamEpoch;
        bool locatedVad = false;
        long startSample;
        if (rebased)
        {
            startSample = endSample;
        }
        else
        {
            long desiredStart = plan.StartSample;
            if (plan.PreferEndpointVadStart)
            {
                locatedVad = timeline.TryGetCandidateStart(in decision, maxCandidateAgeSamples, out _, out long vadStart, out bool waiting);
                if (locatedVad)
                    desiredStart = Math.Min(desiredStart, Math.Max(0, vadStart - preRollSamples));
                else if (waiting && !allowVadFallback)
                    return ActivationIntent.NotReady;
            }

            desiredStart = ClampStartToRecognitionLimit(desiredStart, in decision, plan.StreamEpoch, recognitionAudioLimitSamples);
            startSample = Math.Max(desiredStart, retainedStartSample);
            if (startSample >= endSample)
                return ActivationIntent.NotReady;
        }

        double speechMs = rebased ? 0 : Math.Max(0, decision.AcceptedDurationMs);
        return ActivationIntent.Activate(streamEpoch, startSample, endSample, rebased, locatedVad, speechMs);
    }

    public static ActiveNearEndPreRollSelection CreatePendingSelection(in NearEndCapturePlan plan, in BargeInDecision decision)
        => new(plan.Source, Samples: 0, StreamEpoch: plan.StreamEpoch, DecisionStartSample: decision.StartSample, DecisionEndSample: decision.EndSampleExclusive, SelectedStartSample: plan.StartSample, SelectedEndSample: plan.StartSample);

    public static double ComputeFrameDurationMs(in DuplexAudioFrame frame)
        => frame.SampleRate <= 0 || frame.FrameCount <= 0 ? 20 : Math.Clamp(frame.FrameCount * 1000.0 / frame.SampleRate, 1, 100);

    public static long SaturatingAdd(long left, long right)
        => right > 0 && left > long.MaxValue - right ? long.MaxValue : left + right;

    private static long ComputeDecisionHistoryStart(in BargeInDecision decision, BargeInRuntimeOptions options, AssistantAudioFormat audioFormat, int preRollSamples)
    {
        int candidateMs = Math.Max(options.PlaybackMaxCandidateMs, options.ActiveNearEndWindowMs);
        long candidateSamples = AssistantAudioFormat.SamplesFromMilliseconds(candidateMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels);
        long historySamples = SaturatingAdd(candidateSamples, preRollSamples);
        long historyStart = Math.Max(0, decision.EndSampleExclusive - historySamples);
        if (decision.FirstAcceptedStartSample >= 0 && decision.FirstAcceptedStartSample < decision.EndSampleExclusive)
        {
            long onsetStart = Math.Max(0, decision.FirstAcceptedStartSample - preRollSamples);
            historyStart = Math.Min(historyStart, onsetStart);
        }

        return historyStart;
    }

    private static long ClampStartToRecognitionLimit(
        long startSample,
        in BargeInDecision decision,
        long planStreamEpoch,
        long recognitionAudioLimitSamples,
        long fallbackAnchorEndSample = -1)
    {
        long floor = ComputeRecognitionAudioFloor(in decision, planStreamEpoch, recognitionAudioLimitSamples, fallbackAnchorEndSample);
        return Math.Max(startSample, floor);
    }

    private static long ComputeRecognitionAudioFloor(
        in BargeInDecision decision,
        long planStreamEpoch,
        long recognitionAudioLimitSamples,
        long fallbackAnchorEndSample)
    {
        if (recognitionAudioLimitSamples <= 0)
            return 0;

        long anchorEndSample;
        if (NearEndDecisionRules.HasUsableTimeline(in decision) && decision.StreamEpoch == planStreamEpoch)
            anchorEndSample = decision.EndSampleExclusive;
        else if (fallbackAnchorEndSample > 0)
            anchorEndSample = fallbackAnchorEndSample;
        else
            return 0;

        return Math.Max(0, anchorEndSample - recognitionAudioLimitSamples);
    }

    private Finalization ClaimFinalization(long turnId)
        => TryClaimEndFinalization(out TimeSpan speechDuration, out DrainOutcome outcome)
            ? new Finalization(true, turnId, speechDuration, outcome)
            : Finalization.None;

    private FeedDecision Claim(bool handled, FeedReservation reservation)
        => TryClaimEndFinalization(out TimeSpan speechDuration, out DrainOutcome outcome)
            ? new FeedDecision(_activeTurnId, handled, reservation, true, speechDuration, outcome)
            : new FeedDecision(_activeTurnId, handled, reservation, false, TimeSpan.Zero, default);

    private void ResetDrainFields()
    {
        _drainForced = false;
        _finalizationClaimed = false;
        _drainReason = "none";
        _drainStreamEpoch = 0;
        _drainTargetSample = 0;
        _drainDeadlineSample = 0;
        _drainSpeechDuration = TimeSpan.Zero;
    }
}
