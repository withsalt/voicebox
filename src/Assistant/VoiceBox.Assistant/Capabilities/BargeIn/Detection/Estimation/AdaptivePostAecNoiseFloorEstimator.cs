namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Estimation;

/// <summary>
/// 轻量流式 post-AEC 底噪跟踪器：静音段快速下降，非近端帧慢速上浮，避免人声抬高底噪基准。
/// </summary>
internal sealed class AdaptivePostAecNoiseFloorEstimator
{
    private const double FastDownAlpha = 0.25;
    private const double SlowUpAlpha = 0.02;
    private const double MinimumFloorRms = 1e-5;
    private const double SnrFactor = 1.45;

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
            _noiseFloorRms += (clamped - _noiseFloorRms) * FastDownAlpha;
        else if (!nearEndLikely)
            _noiseFloorRms += (clamped - _noiseFloorRms) * SlowUpAlpha;
    }

    public void Reset()
    {
        _initialized = false;
        _noiseFloorRms = 0;
    }
}
