namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerComparisonSliceRow(
    string SliceName,
    int PositiveTrials,
    int NegativeTrials,
    IReadOnlyList<SpeakerComparisonSliceCell> Cells);
