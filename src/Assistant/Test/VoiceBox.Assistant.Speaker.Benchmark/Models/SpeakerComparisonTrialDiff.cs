namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerComparisonTrialDiff(
    string TrialId,
    string Scenario,
    string SubScenario,
    bool IsTargetOwner,
    string NegativeKind,
    IReadOnlyDictionary<string, string> VerdictsByRun,
    IReadOnlyDictionary<string, float> ScoresByRun);
