namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.State;

/// <summary>
/// Tracks playback-gain increases and passive latch/rearm state for acoustic path changes
/// detected by <c>RenderAwareDtdEvidencePolicy</c>. Owned exclusively under the detector's
/// <c>_sync</c> lock; performs no locking of its own.
/// </summary>
internal sealed class AcousticPathChangeGuard
{
    private const double SignificantPlaybackGainChangeDb = 6.0;
    private const int AcousticPathChangeRearmFrames = 5;

    private readonly long _guardSamples;

    private bool _hasPlaybackGain;
    private float _highestObservedGain = 1f;
    private long _guardUntilSample;
    private bool _latched;
    private int _clearFrames;
    private long _changeCount;
    private bool _lastObservationAcousticPathChange;
    private bool _lastObservationPathChangeGuarded;
    private string _lastReason = "none";

    public AcousticPathChangeGuard(long guardSamples)
    {
        if (guardSamples < 0)
            throw new ArgumentOutOfRangeException(nameof(guardSamples));
        _guardSamples = guardSamples;
    }

    public long ChangeCount => _changeCount;

    public bool LastObservationAcousticPathChange => _lastObservationAcousticPathChange;

    public bool LastObservationPathChangeGuarded => _lastObservationPathChangeGuarded;

    public string LastReason => _lastReason;

    public bool ObservePlaybackGain(float playbackGain, long currentSample)
    {
        if (!float.IsFinite(playbackGain) || playbackGain < 0)
            return false;

        float current = Math.Clamp(playbackGain, 0f, 1f);
        if (!_hasPlaybackGain)
        {
            _hasPlaybackGain = true;
            _highestObservedGain = current;
            return false;
        }

        // Duck attenuation and subsequent restore back to a previously observed operating gain
        // do not alter the linear echo path h[n] (RenderReference already reflects PlaybackGain)
        // and cannot newly excite speaker saturation beyond the already-observed peak drive.
        // Only guard genuine upward excursions above the highest previously observed gain.
        if (current <= _highestObservedGain)
            return false;

        bool unmutedFromSilence = _highestObservedGain <= 1e-4f && current >= 0.05f;
        double changeAbovePeakDb = _highestObservedGain > 1e-4f ? 20.0 * Math.Log10(current / _highestObservedGain) : 0;
        if (unmutedFromSilence || changeAbovePeakDb >= SignificantPlaybackGainChangeDb)
        {
            _highestObservedGain = current;
            return TryStartGuard(currentSample, "playback-gain-change");
        }

        return false;
    }

    public bool ObservePolicyDecision(bool acousticPathChange, long startSample, out bool pathChangeGuarded)
    {
        bool guardStarted = false;
        if (acousticPathChange)
        {
            _clearFrames = 0;
            if (!_latched)
            {
                _latched = true;
                guardStarted = TryStartGuard(startSample, "coherent-echo-envelope-break");
            }
        }
        else if (_latched && ++_clearFrames >= AcousticPathChangeRearmFrames)
        {
            _latched = false;
            _clearFrames = 0;
        }

        pathChangeGuarded = IsActiveAt(startSample);
        _lastObservationAcousticPathChange = acousticPathChange;
        _lastObservationPathChangeGuarded = pathChangeGuarded;
        return guardStarted;
    }

    public bool IsActiveAt(long samplePosition) => _guardSamples > 0 && samplePosition < _guardUntilSample;

    public long RemainingSamplesAt(long samplePosition) => Math.Max(0, _guardUntilSample - samplePosition);

    public void Reset()
    {
        _hasPlaybackGain = false;
        _highestObservedGain = 1f;
        _guardUntilSample = 0;
        _latched = false;
        _clearFrames = 0;
        _changeCount = 0;
        _lastObservationAcousticPathChange = false;
        _lastObservationPathChangeGuarded = false;
        _lastReason = "none";
    }

    private bool TryStartGuard(long startSample, string reason)
    {
        if (_guardSamples <= 0 || IsActiveAt(startSample))
            return false;

        _guardUntilSample = checked(startSample + _guardSamples);
        _changeCount++;
        _lastReason = reason;
        return true;
    }
}
