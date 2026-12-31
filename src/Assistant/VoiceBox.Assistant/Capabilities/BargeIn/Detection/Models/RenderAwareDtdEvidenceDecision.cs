namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

internal readonly record struct RenderAwareDtdEvidenceDecision(
    bool Accepted,
    bool EchoLike,
    bool PreservedNearEnd,
    bool TrustedEcho,
    bool AcousticPathChange,
    string Reason,
    double EvidenceWeight = 1.0);
