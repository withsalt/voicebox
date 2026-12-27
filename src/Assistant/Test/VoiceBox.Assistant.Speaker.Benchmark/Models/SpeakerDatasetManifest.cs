namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerDatasetManifest(
    string SchemaVersion,
    string DatasetName,
    DateTimeOffset CreatedAtUtc,
    int Seed,
    string GeneratorGitCommit,
    int SampleRate,
    string MaterializationMode,
    IReadOnlyList<SpeakerOwnerEntry> Owners,
    IReadOnlyList<SpeakerTrialCase> Trials,
    IReadOnlyDictionary<string, string> AssetSha256,
    IReadOnlyDictionary<string, string>? AssetPcmSha256 = null,
    IReadOnlyDictionary<string, string>? SourceProvenance = null);
