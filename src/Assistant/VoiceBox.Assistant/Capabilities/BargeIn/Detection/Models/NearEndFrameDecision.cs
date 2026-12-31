namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

internal readonly record struct NearEndFrameDecision(
    double DurationMs,
    bool Accepted,
    bool EchoLike,
    bool RenderActive,
    double CaptureRms,
    double RequiredRms,
    double RejectDecay,
    string Reason,
    long StreamEpoch = 0,
    long StartSample = 0,
    long EndSampleExclusive = 0,
    bool HasDiscontinuity = false,
    double PostAecResidualRatio = double.NaN,
    double RenderCorrelation = double.NaN,
    double PostAecRenderCorrelation = double.NaN,
    double PostAecRms = double.NaN,
    double FrameEvidenceWeight = 1.0,
    bool HasSpeakerConditioning = false,
    float TargetProbability = 0f,
    float SmoothedTargetProbability = 0f);
