using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.State;

/// <summary>
/// 无锁内部协作者（由 <c>BargeInSessionCoordinator._stateLock</c> 保护）：
/// 管理已确认近端采集状态机（Idle / Pending / DirectFeed / Draining）、直馈水位、待激活计时器槽位、尾刷收尾与采集计划规划（比特级保真）。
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

    public readonly record struct FeedDecision(
        long TurnId,
        bool Handled,
        FeedReservation Reservation,
        bool Finalized,
        TimeSpan SpeechDuration,
        DrainOutcome Outcome)
    {
        public static FeedDecision NotHandled => default;
    }

    public readonly record struct Finalization(bool Claimed, long TurnId, TimeSpan SpeechDuration, DrainOutcome Outcome)
    {
        public static Finalization None => default;
    }

    public readonly record struct PendingCapture(long TurnId, NearEndCapturePlan Plan, NearEndConfirmationLease Lease);

    public readonly record struct CommitIntent(
        bool IsPending,
        NearEndCapturePlan PendingPlan,
        long FirstFeedSample,
        bool RebasedAfterStreamEpochChange,
        double SpeechDurationMs,
        SpeechOrigin SpeechOrigin)
    {
        public static CommitIntent Pending(NearEndCapturePlan plan, double speechDurationMs, SpeechOrigin speechOrigin)
            => new(true, plan, 0, false, speechDurationMs, speechOrigin);

        public static CommitIntent Immediate(long firstFeedSample, bool rebased, double speechDurationMs, SpeechOrigin speechOrigin)
            => new(false, default, firstFeedSample, rebased, speechDurationMs, speechOrigin);
    }

    public readonly record struct ActivationIntent(
        bool CanActivate,
        long StreamEpoch,
        long StartSample,
        long EndSampleExclusive,
        bool Rebased,
        bool LocatedVad,
        double SpeechDurationMs)
    {
        public static ActivationIntent NotReady => default;

        public static ActivationIntent Activate(
            long streamEpoch,
            long startSample,
            long endSampleExclusive,
            bool rebased,
            bool locatedVad,
            double speechDurationMs)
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
    private bool _drainNoVadFallback;
    private bool _finalizationClaimed;
    private string _drainReason = "none";
    private long _drainStreamEpoch;
    private long _drainTargetSample;
    private long _drainDeadlineSample;
    private TimeSpan _drainSpeechDuration;
    private double _speechDurationMs;
    private double _silenceMs;
    private double _postStopNoVadFallbackMs;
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

    public void Start(
        long turnId,
        long streamEpoch,
        long firstFeedSample,
        double speechDurationMs,
        string preRollSource,
        int preRollSamples,
        in SpeechOrigin speechOrigin)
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
        _postStopNoVadFallbackMs = 0;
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
        _postStopNoVadFallbackMs = 0;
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
        _postStopNoVadFallbackMs = 0;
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
        _postStopNoVadFallbackMs = 0;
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
        if (_activeTurnId == 0
            || _finalizationClaimed
            || State is Status.Idle or Status.Pending
            || observation.Generation != currentGeneration
            || observation.StreamEpoch != currentStreamEpoch)
        {
            return FeedDecision.NotHandled;
        }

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

    public Finalization ObserveAudioFrame(
        long turnId,
        long streamEpoch,
        long endSampleExclusive,
        bool hasDiscontinuity,
        double frameMs,
        bool latestSpeechActive,
        int endSilenceMs,
        long timeoutSamples,
        bool postStopWithoutVad = false,
        int postStopNoVadFallbackMaxMs = 0)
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
                if (latestSpeechActive && !_drainNoVadFallback && endSampleExclusive > _drainTargetSample)
                    TryResumeFromDrain(streamEpoch);
                if (State == Status.Draining && endSampleExclusive >= _drainDeadlineSample)
                    ForceEndDrain("drain-timeout");
            }

            if (State == Status.Draining)
                return ClaimFinalization(turnId);
        }

        _speechDurationMs += frameMs;
        if (postStopWithoutVad && postStopNoVadFallbackMaxMs > 0)
        {
            _postStopNoVadFallbackMs += frameMs;
            if (_postStopNoVadFallbackMs >= postStopNoVadFallbackMaxMs)
            {
                BeginDrain(streamEpoch, endSampleExclusive, hasDiscontinuity, timeoutSamples);
                _drainNoVadFallback = State == Status.Draining;
                return ClaimFinalization(turnId);
            }
        }
        else
        {
            _postStopNoVadFallbackMs = 0;
        }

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
        _postStopNoVadFallbackMs = 0;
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
        if (State != Status.Draining
            || _finalizationClaimed
            || _feedsInFlight != 0
            || _endpointObservationsInFlight != 0
            || (!_drainForced && (_feedStreamEpoch != _drainStreamEpoch || _nextSample < _drainTargetSample)))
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
        _drainNoVadFallback = false;
        _finalizationClaimed = false;
        _drainReason = "none";
        _drainStreamEpoch = 0;
        _drainTargetSample = 0;
        _drainDeadlineSample = 0;
        _drainSpeechDuration = TimeSpan.Zero;
    }

    private static long SaturatingAdd(long value, long delta)
    {
        if (delta <= 0)
            return value;
        return value > long.MaxValue - delta ? long.MaxValue : value + delta;
    }
}