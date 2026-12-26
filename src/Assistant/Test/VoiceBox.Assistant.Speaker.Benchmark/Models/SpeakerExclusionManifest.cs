namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerExclusionManifest(
    string SchemaVersion,
    string DatasetName,
    DateTimeOffset CreatedAtUtc,
    IReadOnlyDictionary<string, IReadOnlyList<string>> ExcludedSpeakersByCorpus,
    IReadOnlyList<string> ExcludedRamcSessions,
    IReadOnlyList<string> ExcludedButRooms,
    IReadOnlyList<string> ExcludedAliMeetingSessions,
    IReadOnlyList<string> ExcludedNoiseRelativePaths,
    IReadOnlyList<string> ExcludedRirRelativePaths,
    IReadOnlyList<string> ExcludedFarEndRelativePaths,
    IReadOnlyList<string> ExcludedAecChallengeRelativePaths);
