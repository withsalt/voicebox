namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerComparisonReport(
    string SchemaVersion,
    DateTimeOffset GeneratedAtUtc,
    string DatasetName,
    string DatasetManifestSha256,
    string Suite,
    bool StrictlyComparable,
    IReadOnlyList<string> ComparabilityNotes,
    IReadOnlyList<SpeakerComparisonRunHeader> Runs,
    IReadOnlyList<SpeakerComparisonSliceRow> SliceRows,
    IReadOnlyList<SpeakerComparisonTrialDiff> NotableTrialDiffs,
    IReadOnlyList<string>? ConfigurationDiffs = null);
