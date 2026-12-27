namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerBenchmarkReport(
    string SchemaVersion,
    string RunLabel,
    DateTimeOffset GeneratedAtUtc,
    string GitBranch,
    string GitCommit,
    bool GitWorktreeDirty,
    string MachineName,
    string DotNetVersion,
    string DatasetName,
    string DatasetManifestSha256,
    string Suite,
    int CallbackSamples,
    SpeakerAuthMetadata Algorithm,
    int EnrolledOwnerCount,
    double TotalWallSeconds,
    SpeakerSliceMetrics Overall,
    IReadOnlyList<SpeakerSliceMetrics> ScenarioSlices,
    IReadOnlyList<SpeakerSliceMetrics> DetailedSlices,
    IReadOnlyList<SpeakerTrialResult> Trials,
    SpeakerEnrollmentAudit? EnrollmentAudit = null,
    SpeakerSliceMetrics? OverallHumanImpostor = null);
