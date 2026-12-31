namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

internal readonly record struct RenderAwareDtdCausalEvidence(
    double ModelSupport,
    double EchoSupport,
    double PreservedSupport,
    double Score,
    bool TrustedEcho,
    bool AcousticPathChange);
