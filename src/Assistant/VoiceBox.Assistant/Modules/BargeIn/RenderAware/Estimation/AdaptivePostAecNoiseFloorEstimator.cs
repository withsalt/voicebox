namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;

/// <summary>
/// Lightweight streaming minimum-statistics noise-floor tracker for post-AEC capture RMS.
/// Tracks downward rapidly during silence/pauses and upward slowly only on non-near-end frames
/// so speech energy never inflates the floor.
/// </summary>
internal sealed class AdaptivePostAecNoiseFloorEstimator
{
    private const double FastDownAlpha = 0.25;
    private const double SlowUpAlpha = 0.02;
    private const double MinimumFloorRms = 1e-5;
    private const double SnrFactor = 1.45; // +3.2 dB above tracked post-AEC noise floor

    private bool _initialized;
    private double _noiseFloorRms;

    public bool IsInitialized => _initialized;

    public double NoiseFloorRms => _initialized ? _noiseFloorRms : 0;

    public double RequiredPostAecRms => _initialized ? _noiseFloorRms * SnrFactor : 0;

    public void Observe(double postAecRms, bool nearEndLikely)
    {
        if (!double.IsFinite(postAecRms) || postAecRms < 0)
            return;

        double clamped = Math.Max(postAecRms, MinimumFloorRms);
        if (!_initialized)
        {
            if (nearEndLikely)
                return;
            _noiseFloorRms = clamped;
            _initialized = true;
            return;
        }

        if (clamped < _noiseFloorRms)
        {
            _noiseFloorRms += (clamped - _noiseFloorRms) * FastDownAlpha;
        }
        else if (!nearEndLikely)
        {
            _noiseFloorRms += (clamped - _noiseFloorRms) * SlowUpAlpha;
        }
    }

    public void Reset()
    {
        _initialized = false;
        _noiseFloorRms = 0;
    }
}
