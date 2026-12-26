namespace VoiceBox.Assistant.Speaker.Benchmark.Dataset;

internal sealed record ScannedSpeaker(
    string SpeakerKey,
    string Corpus,
    string RawSpeakerId,
    string Gender,
    IReadOnlyList<ScannedUtterance> NormalUtterances,
    IReadOnlyList<ScannedUtterance> ShortUtterances,
    IReadOnlyList<string> PartnerSpeakerKeys,
    IReadOnlyList<string> Sessions);
