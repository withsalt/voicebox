namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal sealed record SpeakerEnrollmentOutcome(
    string OwnerId,
    string? RegistryDirectory,
    bool Succeeded,
    bool StrictPassed,
    bool UsedFallback,
    string? DiagnosticReason,
    int CleanRetained,
    int DoubleTalkRetained,
    int WakeupRetained);
