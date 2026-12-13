using VoiceBox.Assistant.Modules.BargeIn.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Policies;

/// <summary>Tracks unweighted speech duration and render correlation over one decision window.</summary>
internal struct SustainedSpeechScore
{
    private const double MinMeanWeight = 0.40;
    private const double MaxMeanCorrelation = 0.15;

    private bool _incomplete;
    private double _weightMargin;
    private double _inputCorrelationMargin;
    private double _outputCorrelationMargin;

    public double DurationMs { get; private set; }

    public void Accept(in NearEndFrameDecision frame)
    {
        if (!frame.RenderActive ||
            !double.IsFinite(frame.PostAecRms) ||
            frame.PostAecRms < 0 ||
            !double.IsFinite(frame.RenderCorrelation) ||
            !double.IsFinite(frame.PostAecRenderCorrelation) ||
            !double.IsFinite(frame.FrameEvidenceWeight) ||
            frame.FrameEvidenceWeight <= 0)
        {
            _incomplete = true;
            return;
        }

        // Every DTD hop has the same duration. Summing margins compares each mean
        // with its threshold without division or cancellation between opposite signs.
        DurationMs += frame.DurationMs;
        _weightMargin += frame.FrameEvidenceWeight - MinMeanWeight;
        _inputCorrelationMargin += MaxMeanCorrelation - Math.Abs(frame.RenderCorrelation);
        _outputCorrelationMargin += MaxMeanCorrelation - Math.Abs(frame.PostAecRenderCorrelation);
    }

    public void Reject(double penaltyMs) => DurationMs = Math.Max(0, DurationMs - penaltyMs);

    public readonly bool Qualifies(double requiredDurationMs)
        => !_incomplete &&
           DurationMs >= requiredDurationMs &&
           _weightMargin >= 0 &&
           _inputCorrelationMargin > 0 &&
           _outputCorrelationMargin > 0;
}
