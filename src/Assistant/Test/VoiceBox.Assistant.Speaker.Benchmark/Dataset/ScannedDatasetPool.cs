namespace VoiceBox.Assistant.Speaker.Benchmark.Dataset;

internal sealed record ScannedDatasetPool(
    IReadOnlyDictionary<string, ScannedSpeaker> Speakers,
    IReadOnlyList<string> ButTestRirs,
    IReadOnlyList<string> ButTestRooms,
    IReadOnlyList<string> DnsTestRirs,
    IReadOnlyList<string> DnsTestNoises,
    IReadOnlyList<string> MusanTestNoises,
    IReadOnlyList<string> MusanTestMusic,
    IReadOnlyList<string> WenetTestFarEnd,
    IReadOnlyList<ScannedRealEchoPair> AecRealEchoPairs,
    IReadOnlyList<string> ExcludedRamcSessions,
    IReadOnlyList<string> ExcludedAliMeetingSessions,
    IReadOnlyList<ScannedMeetingOverlapSegment> AliMeetingMultiOverlap);
