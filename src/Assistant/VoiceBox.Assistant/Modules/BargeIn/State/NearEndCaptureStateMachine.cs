using VoiceBox.Assistant.Modules.BargeIn.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.State;

/// <summary>
/// Owns the confirmed capture's direct ASR feed: the turn identity, the monotonic feed watermark,
/// in-flight feed accounting and the bounded end drain. Drain finalization is claimed at most once
/// and only after every reserved feed and endpoint observation completed. All mutation happens under the near-end
/// data-plane lock.
/// </summary>
internal sealed class NearEndCaptureStateMachine
{
    public enum Status
    {
        Idle,
        Pending,
        DirectFeed,
        Draining,
    }

    public readonly record struct FeedDecision(
        long TurnId,
        bool Handled,
        NearEndFeedReservation Reservation,
        bool Finalized,
        TimeSpan SpeechDuration,
        ActiveEndDrainOutcome Outcome)
    {
        public static FeedDecision NotHandled => default;
    }

    public readonly record struct Finalization(bool Claimed, long TurnId, TimeSpan SpeechDuration, ActiveEndDrainOutcome Outcome)
    {
        public static Finalization None => default;
    }

    public readonly record struct PendingCapture(long TurnId, NearEndCapturePlan Plan, NearEndConfirmationLease Lease);

    private long _activeTurnId;
    private PendingCapture? _pending;
    private NearEndSpeechOrigin _speechOrigin;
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

    public bool EndDrainPending => State == Status.Draining;

    public long DirectFeedNextSample => _nextSample;

    public long DirectFeedSamples => _directFeedSamples;

    public int DirectFeedsInFlight => _feedsInFlight;

    public double SpeechDurationMs => _speechDurationMs;

    public string PreRollSource => _preRollSource;

    public int PreRollSamples => _preRollSamples;

    public bool EndDrainForced => _drainForced;

    public bool EndFinalizationClaimed => _finalizationClaimed;

    public string EndDrainReason => _drainReason;

    public long EndDrainStreamEpoch => _drainStreamEpoch;

    public long EndDrainTargetSample => _drainTargetSample;

    public long EndDrainDeadlineSample => _drainDeadlineSample;

    public NearEndSpeechOrigin SpeechOrigin => _speechOrigin;

    public bool HasPendingCapture => State == Status.Pending && _pending.HasValue && _activeTurnId == _pending.Value.TurnId;

    /// <summary>
    /// Lock-free read used by the duplex callback to skip frames before taking the data-plane
    /// lock. It is the only unsynchronized access on this machine.
    /// </summary>
    public long ReadActiveTurnIdVolatile() => Volatile.Read(ref _activeTurnId);

    /// <summary>Starts the capture for a committed turn. In-flight feeds and observations stay counted.</summary>
    public void Start(
        long turnId,
        long firstFeedSample,
        double speechDurationMs,
        string preRollSource,
        int preRollSamples,
        in NearEndSpeechOrigin speechOrigin)
    {
        _activeTurnId = turnId;
        _pending = null;
        _speechOrigin = speechOrigin;
        ResetDrainFields();
        State = Status.DirectFeed;
        _nextSample = firstFeedSample;
        _directFeedSamples = 0;
        _speechDurationMs = speechDurationMs;
        _silenceMs = 0;
        _preRollSource = preRollSource;
        _preRollSamples = preRollSamples;
    }

    /// <summary>
    /// Registers capture ownership together with its pending plan, confirmation lease and speech
    /// origin. No audio is accepted until <see cref="ActivatePending"/> promotes it.
    /// </summary>
    public void BeginPending(
        long turnId,
        in NearEndCapturePlan plan,
        in NearEndConfirmationLease lease,
        double speechDurationMs,
        in NearEndSpeechOrigin speechOrigin)
    {
        _activeTurnId = turnId;
        _pending = new PendingCapture(turnId, plan, lease);
        _speechOrigin = speechOrigin;
        ResetDrainFields();
        State = Status.Pending;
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
            },
        };
        _nextSample = endSample;
        return true;
    }

    public void ClearSpeechOrigin() => _speechOrigin = default;

    public bool EndpointPredatesSpeech(long streamEpoch, long endpointSample)
        => _speechOrigin.PredatesSpeech(streamEpoch, endpointSample);

    /// <summary>
    /// Promotes a pending capture once its first feed position is available. The caller drains the
    /// main timeline from this watermark immediately after the transition.
    /// </summary>
    public bool ActivatePending(long firstFeedSample, double speechDurationMs)
    {
        if (State != Status.Pending)
            return false;

        _pending = null;
        State = Status.DirectFeed;
        ResetDrainFields();
        _nextSample = firstFeedSample;
        _speechDurationMs = speechDurationMs;
        _silenceMs = 0;
        return true;
    }

    public void Stop()
    {
        _activeTurnId = 0;
        _pending = null;
        _speechOrigin = default;
        State = Status.Idle;
        _nextSample = 0;
        _directFeedSamples = 0;
        _speechDurationMs = 0;
        _silenceMs = 0;
        _preRollSource = "none";
        _preRollSamples = 0;
        ResetDrainFields();
    }

    /// <summary>Clears only the feed watermark, as a timeline reset does.</summary>
    public void ResetFeedWatermark() => _nextSample = 0;

    /// <summary>Pins the feed watermark while capture is idle, after a timeline discontinuity.</summary>
    public void SetFeedWatermark(long sample) => _nextSample = sample;

    public bool IsActive(long turnId) => _activeTurnId == turnId && State != Status.Idle;

    public void AddSamples(long turnId, int samples)
    {
        if (samples > 0 && _activeTurnId == turnId && State is Status.DirectFeed or Status.Draining)
            _directFeedSamples += samples;
    }

    /// <summary>
    /// Reserves the still-unfed part of one observation. Returns <see cref="FeedDecision.Handled"/>
    /// false when the observation belongs to another turn or timeline epoch.
    /// </summary>
    public FeedDecision ReserveFeed(in MainAudioObservation observation, long currentGeneration, long currentStreamEpoch)
    {
        if (_activeTurnId == 0 ||
            State is Status.Idle or Status.Pending ||
            observation.Generation != currentGeneration ||
            observation.StreamEpoch != currentStreamEpoch)
        {
            return FeedDecision.NotHandled;
        }

        long turnId = _activeTurnId;
        if (observation.HasDiscontinuity)
        {
            // 处理链报告时间轴断裂时，目标点之前的缺口已无法恢复。当前帧位于缺口之后，
            // 不能假装它与已喂音频连续；等待中的结束排空必须立即以 partial 收尾，非结束态
            // 则从下一帧重新建立直送起点。
            if (State == Status.Draining)
                ForceEndDrain("capture-discontinuity");
            else
                _nextSample = Math.Max(_nextSample, observation.EndSample);

            return Claim(handled: true, default);
        }

        if (observation.EndSample <= _nextSample)
            return Claim(handled: true, default);

        long feedStart = Math.Max(observation.StartSample, _nextSample);
        long feedEnd = observation.EndSample;
        if (State == Status.Draining)
        {
            if (observation.StreamEpoch != _drainStreamEpoch)
            {
                ForceEndDrain("stream-epoch-changed");
                feedEnd = feedStart;
            }
            else
            {
                feedEnd = Math.Min(feedEnd, _drainTargetSample);
            }
        }

        NearEndFeedReservation reservation = default;
        if (feedEnd > feedStart)
        {
            reservation = new NearEndFeedReservation(turnId, feedStart, feedEnd);
            _nextSample = feedEnd;
            _feedsInFlight++;
        }

        if (State == Status.Draining && _nextSample >= _drainTargetSample && !_drainForced)
        {
            _drainReason = "aligned";
        }

        return reservation.IsValid
            ? new FeedDecision(turnId, true, reservation, false, TimeSpan.Zero, default)
            : Claim(handled: true, reservation);
    }

    /// <summary>Releases a reserved feed and rolls the watermark back when the provider rejected it.</summary>
    public void CompleteFeed(long turnId, in NearEndFeedReservation reservation, bool failed)
    {
        _feedsInFlight--;
        if (failed && _activeTurnId == turnId && _nextSample == reservation.EndSampleExclusive)
        {
            _nextSample = reservation.StartSample;
            if (State == Status.Draining)
                ForceEndDrain("asr-feed-failed");
        }
    }

    /// <summary>Defers finalization until VAD and the matching PCM feed have both completed.</summary>
    public void BeginEndpointObservation() => _endpointObservationsInFlight++;

    public Finalization CompleteEndpointObservation()
    {
        _endpointObservationsInFlight--;
        return ClaimFinalization(_activeTurnId);
    }

    /// <summary>Advances duration/silence facts for one direct-feed frame and starts the end drain.</summary>
    public Finalization ObserveAudioFrame(
        long turnId,
        long streamEpoch,
        long endSampleExclusive,
        bool hasDiscontinuity,
        double frameMs,
        bool latestSpeechActive,
        int endSilenceMs,
        long timeoutSamples)
    {
        if (_activeTurnId != turnId || State is Status.Idle or Status.Pending)
            return Finalization.None;

        if (State == Status.Draining)
        {
            if (hasDiscontinuity || streamEpoch != _drainStreamEpoch)
                ForceEndDrain("capture-discontinuity");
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
        // 结束检测必须看最新帧，而不是整个滑窗里是否还残留任意已接受帧。否则用户停说后，
        // 窗口内一个旧语音帧或偶发噪声尖峰就会持续把静音计时归零。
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

    /// <summary>Invalidates a provisional endpoint when newer speech arrives before finalization.</summary>
    public bool TryResumeFromDrain(long streamEpoch)
    {
        if (State != Status.Draining || _drainForced || _finalizationClaimed || streamEpoch != _drainStreamEpoch)
        {
            return false;
        }

        // Preserve the turn, feed watermark and in-flight reservations. New speech wins over
        // the old timeout boundary; the next silence interval establishes a fresh endpoint.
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
        else if (_nextSample >= _drainTargetSample)
            _drainReason = "aligned";
    }

    public void ForceEndDrain(string reason)
    {
        if (State != Status.Draining || _finalizationClaimed)
            return;

        _drainForced = true;
        _drainReason = reason;
    }

    /// <summary>
    /// Claims the single terminal finalization for this drain. It requires that no direct feed or
    /// endpoint observation is in flight and the watermark reached the target unless forced.
    /// </summary>
    public bool TryClaimEndFinalization(out TimeSpan speechDuration, out ActiveEndDrainOutcome outcome)
    {
        speechDuration = TimeSpan.Zero;
        outcome = default;
        if (State != Status.Draining ||
            _finalizationClaimed ||
            _feedsInFlight != 0 ||
            _endpointObservationsInFlight != 0 ||
            (!_drainForced && _nextSample < _drainTargetSample))
        {
            return false;
        }

        _finalizationClaimed = true;
        speechDuration = _drainSpeechDuration;
        long fedThrough = Math.Min(_nextSample, _drainTargetSample);
        outcome = new ActiveEndDrainOutcome(
            _drainReason,
            _drainStreamEpoch,
            _drainTargetSample,
            fedThrough,
            Math.Max(0, _drainTargetSample - fedThrough));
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

    // Stryker disable equality: right==0 never overflows; left==(Max-right) yields MaxValue for both > and >=.
    public static long SaturatingAdd(long left, long right)
        => right > 0 && left > long.MaxValue - right ? long.MaxValue : left + right;
    // Stryker restore equality

    private Finalization ClaimFinalization(long turnId)
        => TryClaimEndFinalization(out TimeSpan speechDuration, out ActiveEndDrainOutcome outcome)
            ? new Finalization(true, turnId, speechDuration, outcome)
            : Finalization.None;

    private FeedDecision Claim(bool handled, NearEndFeedReservation reservation)
        => TryClaimEndFinalization(out TimeSpan speechDuration, out ActiveEndDrainOutcome outcome)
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
