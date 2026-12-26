namespace VoiceBox.Assistant.Speaker.Benchmark.Dataset;

internal sealed record ScannedUtterance(
    string UtteranceId,
    string SourcePath,
    double StartSeconds,
    double EndSeconds,
    double DurationSeconds,
    int ChannelIndex = -1,
    string? Genre = null,
    string? Device = null,
    string? Distance = null,
    string? Dialect = null,
    string? NoiseType = null,
    string? NoiseVolume = null,
    int? KeywordId = null,
    string? SessionId = null,
    bool IsOverlap = false,
    string? OverlapPartnerSpeakerId = null);
