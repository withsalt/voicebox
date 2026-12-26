namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerAudioAsset(
    string AssetId,
    string RelativePath,
    string Corpus,
    string SpeakerId,
    string Gender,
    double DurationSeconds,
    string SourceRelativePath,
    string Sha256,
    string? Genre = null,
    string? Device = null,
    string? Distance = null,
    string? Dialect = null,
    string? NoiseTag = null,
    string? SessionId = null,
    int? KeywordId = null);
