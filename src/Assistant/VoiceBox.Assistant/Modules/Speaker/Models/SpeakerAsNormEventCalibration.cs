namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Frozen event-level early/late Z-score thresholds and evaluation metrics for AS-Norm calibration.</summary>
internal readonly record struct SpeakerAsNormEventCalibration(
    float EarlyThreshold,
    float LateThreshold,
    double TargetDevFar,
    double EarlyFarShare,
    double EvaluatedFrr,
    double EvaluatedFar,
    double TargetEarlyAcceptRate,
    int TargetTrials,
    int ImpostorTrials);
