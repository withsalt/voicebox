namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerOwnerEntry(
    string OwnerId,
    string Corpus,
    string RawSpeakerId,
    string Gender,
    string OwnerGroup,
    bool IsRealRecordedNoExtraRir,
    string? BaseRoomId,
    string? BaseNearRirPath,
    string? BaseEchoRirPath,
    string? BaseAmbientNoisePath,
    string? CalibrationTtsPath,
    IReadOnlyList<string> CleanEnrollPaths,
    IReadOnlyList<string> DoubleTalkEnrollPaths,
    IReadOnlyList<string> WakeupEnrollPaths,
    string? SessionId = null,
    string? PrimaryEnrollDevice = null,
    string? PrimaryEnrollDistance = null,
    string? PrimaryEnrollDialect = null,
    string CanonicalSpeakerKey = "",
    string Split = "test");
