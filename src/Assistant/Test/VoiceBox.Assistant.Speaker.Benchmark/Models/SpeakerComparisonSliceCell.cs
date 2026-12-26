namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed record SpeakerComparisonSliceCell(
    string RunLabel,
    double Tpr,
    double Frr,
    double Far,
    double? Eer,
    double? FrrAtFar05,
    double? FrrAtFar10,
    double? TtvP50Ms,
    double? TtvP95Ms,
    double? FalseAcceptsPerHour,
    double MeanInferencesPerTrial,
    double MeanInferenceMs,
    double SpeakerRtf);
