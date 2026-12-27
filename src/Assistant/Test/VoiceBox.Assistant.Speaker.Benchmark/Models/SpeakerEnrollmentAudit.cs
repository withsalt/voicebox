namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerEnrollmentAudit(
    string Protocol,
    float MinSegmentAgreement,
    int MinCleanSegmentsRetained,
    int TotalOwners,
    int StrictPassedOwners,
    int FallbackUsedOwners,
    int FailedOwners,
    IReadOnlyList<string> FallbackOwnerIds,
    IReadOnlyList<string> FailedOwnerIds);
