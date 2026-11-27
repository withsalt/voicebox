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
    private float _lastPlaybackGain = 1f;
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
            _lastPlaybackGain = current;
            return false;
        }

        float previous = _lastPlaybackGain;
        _lastPlaybackGain = current;
        // Attenuation is the first stage of an acoustic-only interruption. Its render reference
        // already includes the lower gain; keep the near-end evidence that caused the duck.
        // Restoring/increasing gain can expose a stronger echo and still needs the guard below.
        if (current <= previous)
            return false;

        bool crossedSilenceBoundary = (previous <= 1e-4f || current <= 1e-4f) && Math.Abs(current - previous) >= 0.05f;
        double changeDb = previous > 1e-4f && current > 1e-4f ? Math.Abs(20.0 * Math.Log10(current / previous)) : 0;
        if (crossedSilenceBoundary || changeDb >= SignificantPlaybackGainChangeDb)
            return TryStartGuard(currentSample, "playback-gain-change");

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
        _lastPlaybackGain = 1f;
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
