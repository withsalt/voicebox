using VoiceBox.Core.Onnx;

namespace VoiceBox.Assistant.Speaker.Benchmark.Models;

internal sealed class SpeakerBenchmarkOptions
{
    public const int TargetSampleRate = 16000;
    public const int DefaultCallbackSamples = 256;

    public SpeakerBenchmarkMode Mode { get; set; } = SpeakerBenchmarkMode.Evaluate;
    public string DatasetRoot { get; set; } = @"E:\ML\Audio\benchmark\VoiceBox-Speaker-Evaluation-v1";
    public string Suite { get; set; } = "full";
    public string SpeakerProvider { get; set; } = "wespeaker";
    public string? SpeakerModelDir { get; set; }
    public string? CohortPath { get; set; }
    public OnnxExecutionProvider ExecutionProvider { get; set; } = OnnxExecutionProvider.Cpu;
    public int CallbackSamples { get; set; } = DefaultCallbackSamples;
    public float? ThresholdOverride { get; set; }
    public float? HighConfidenceThresholdOverride { get; set; }
    public int? WindowMsOverride { get; set; }
    public int? HopMsOverride { get; set; }
    public int? MinimumSpeechMsOverride { get; set; }
    public int MaxTrials { get; set; }
    public HashSet<string> ScenarioFilter { get; } = new(StringComparer.OrdinalIgnoreCase);
    public string? OutputJsonPath { get; set; }
    public string? OutputCsvPath { get; set; }
    public string? OutputMarkdownPath { get; set; }
    public string? RunLabel { get; set; }
    public bool Verbose { get; set; }
    public bool EnableSpeakerConditionedDtd { get; set; } = true;
    public bool EnableLinearAecForSpeaker { get; set; } = true;

    // Dataset preparation inputs.
    public string SpeakerDatasetsRoot { get; set; } = @"E:\Projects\voicebox_speaker\datasets";
    public string KwsDatasetsRoot { get; set; } = @"E:\Projects\kws-train\datasets";
    public string? CustomRealRoot { get; set; }
    public string PreparedOutputDir { get; set; } = @"E:\ML\Audio\benchmark\VoiceBox-Speaker-Evaluation-v1";
    public string MaterializationMode { get; set; } = "hardlink";
    public string FfmpegPath { get; set; } = "ffmpeg";
    public int PrepareSeed { get; set; } = 20261226;

    // Cross-run comparison inputs.
    public List<string> CompareReportPaths { get; } = [];
    public string? CompareOutputJsonPath { get; set; }
    public string? CompareOutputCsvPath { get; set; }
    public string? CompareOutputMarkdownPath { get; set; }
}
