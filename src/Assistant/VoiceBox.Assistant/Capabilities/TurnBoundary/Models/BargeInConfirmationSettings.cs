namespace VoiceBox.Assistant.Capabilities.TurnBoundary.Models;

/// <summary>单次监听或 Thinking 阶段打断候选的时长与能量确认门槛。</summary>
internal readonly record struct BargeInConfirmationSettings
{
    public BargeInConfirmationSettings(int minDurationMs, float minRms)
    {
        if (minDurationMs < 0)
            throw new ArgumentOutOfRangeException(nameof(minDurationMs), "Minimum duration must be >= 0.");
        if (!float.IsFinite(minRms) || minRms < 0)
            throw new ArgumentOutOfRangeException(nameof(minRms), "Minimum RMS must be finite and >= 0.");

        MinDurationMs = minDurationMs;
        MinRms = minRms;
    }

    public int MinDurationMs { get; }

    public float MinRms { get; }
}
