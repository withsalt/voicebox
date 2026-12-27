namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerThresholdSweepReport(
    string SchemaVersion,
    string RunLabel,
    DateTimeOffset GeneratedAtUtc,
    string GitBranch,
    string GitCommit,
    string DatasetName,
    string DatasetManifestSha256,
    string Suite,
    SpeakerAuthMetadata BaseAlgorithm,
    SpeakerEnrollmentAudit EnrollmentAudit,
    IReadOnlyList<SpeakerThresholdSweepPoint> Points);
