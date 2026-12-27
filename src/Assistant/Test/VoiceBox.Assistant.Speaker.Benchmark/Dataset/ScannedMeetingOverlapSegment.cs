namespace VoiceBox.Assistant.Speaker.Benchmark.Dataset;

internal sealed record ScannedMeetingOverlapSegment(
    string SegmentId,
    string SessionId,
    string FarWavPath,
    double StartSeconds,
    double EndSeconds,
    IReadOnlyList<string> ParticipatingSpeakerKeys);
