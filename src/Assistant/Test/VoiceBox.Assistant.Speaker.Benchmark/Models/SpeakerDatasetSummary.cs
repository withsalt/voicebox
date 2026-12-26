namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerDatasetSummary(
    string DatasetName,
    DateTimeOffset CreatedAtUtc,
    int TotalOwners,
    int TotalFullTrials,
    int TotalSmokeTrials,
    double PureEchoTotalHours,
    IReadOnlyDictionary<string, int> OwnersByCorpus,
    IReadOnlyDictionary<string, int> TrialsByScenario,
    IReadOnlyDictionary<string, int> TrialsBySubScenario,
    IReadOnlyDictionary<string, int> PositiveByScenario,
    IReadOnlyDictionary<string, int> NegativeByScenario,
    IReadOnlyList<string> IncludedExternalCorpora,
    bool ZeroOverlapVerified);
