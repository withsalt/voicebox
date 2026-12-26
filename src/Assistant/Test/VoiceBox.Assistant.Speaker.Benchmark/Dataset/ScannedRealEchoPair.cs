namespace VoiceBox.Assistant.Speaker.Benchmark.Dataset;

internal sealed record ScannedRealEchoPair(
    string PairId,
    string CorpusSubSet,
    string MicPath,
    string RenderPath,
    double DurationSeconds);
