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
    bool ZeroOverlapVerified,
    int DevOwners = 0,
    int TestOwners = 0,
    int TotalDevTrials = 0,
    int TotalTestTrials = 0,
    int DuplicatePcmBlockedCount = 0);
