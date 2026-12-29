using System.Globalization;
using VoiceBox.Assistant.Speaker.Benchmark.Dataset;
using VoiceBox.Assistant.Speaker.Benchmark.Evaluation;
using VoiceBox.Assistant.Speaker.Benchmark.Harness;
using VoiceBox.Assistant.Speaker.Benchmark.Models;
using VoiceBox.Core.Onnx;

namespace VoiceBox.Assistant.Speaker.Benchmark;

internal static class Program
{
    public static async Task<int> Main(string[] args)
    {
        if (args.Any(static a => a is "-h" or "--help" or "/?"))
        {
            PrintUsage();
            return 0;
        }

        SpeakerBenchmarkOptions options;
        try
        {
            options = ParseArgs(args);
        }
        catch (ArgumentException ex)
        {
            Console.Error.WriteLine($"Argument error: {ex.Message}");
            Console.Error.WriteLine("Run with --help for usage.");
            return 2;
        }

        using var cts = new CancellationTokenSource();
        Console.CancelKeyPress += (_, e) =>
        {
            e.Cancel = true;
            cts.Cancel();
        };

        try
        {
            switch (options.Mode)
            {
                case SpeakerBenchmarkMode.SelfTest:
                    return await SpeakerBenchmarkSelfTests.RunAllAsync(options, cts.Token).ConfigureAwait(false);

                case SpeakerBenchmarkMode.PrepareDataset:
                {
                    (_, string commit, _) = SpeakerAuthMetadataInspector.GetGitInfo(Environment.CurrentDirectory);
                    PreparedSpeakerDatasetBuilder.Build(options, commit);
                    return 0;
                }

                case SpeakerBenchmarkMode.Compare:
                {
                    SpeakerComparisonReport comparison = SpeakerRunComparator.Compare(options.CompareReportPaths);
                    SpeakerRunComparator.WriteComparison(comparison, options);
                    return 0;
                }

                case SpeakerBenchmarkMode.SweepThresholds:
                {
                    SpeakerThresholdSweepReport sweep = await SpeakerBenchmarkEvaluator.RunThresholdSweepAsync(options, cts.Token).ConfigureAwait(false);
                    SpeakerReportWriter.WriteSweepAll(sweep, options);
                    return 0;
                }

                case SpeakerBenchmarkMode.Evaluate:
                default:
                {
                    SpeakerBenchmarkReport report = await SpeakerBenchmarkEvaluator.RunAsync(options, cts.Token).ConfigureAwait(false);
                    SpeakerReportWriter.WriteAll(report, options);
                    return report.Overall.ErrorCount > 0 ? 1 : 0;
                }
            }
        }
        catch (OperationCanceledException)
        {
            Console.Error.WriteLine("Benchmark cancelled.");
            return 130;
        }
        catch (Exception ex)
        {
            Console.Error.WriteLine($"Benchmark failed: {ex}");
            return 1;
        }
    }

    private static SpeakerBenchmarkOptions ParseArgs(string[] args)
    {
        var options = new SpeakerBenchmarkOptions
        {
            FfmpegPath = ResolveDefaultFfmpeg(),
        };

        for (int i = 0; i < args.Length; i++)
        {
            string arg = args[i];
            switch (arg.ToLowerInvariant())
            {
                case "--prepare-dataset":
                    options.Mode = SpeakerBenchmarkMode.PrepareDataset;
                    break;
                case "--self-test":
                    options.Mode = SpeakerBenchmarkMode.SelfTest;
                    break;
                case "--mode":
                    options.Mode = ParseMode(RequireValue(args, ref i, arg));
                    break;
                case "--eval-level":
                    options.EvalLevel = ParseEvalLevel(RequireValue(args, ref i, arg));
                    break;
                case "--dataset":
                    options.DatasetRoot = RequireValue(args, ref i, arg);
                    break;
                case "--prepared-output":
                    options.PreparedOutputDir = RequireValue(args, ref i, arg);
                    break;
                case "--speaker-datasets-root":
                    options.SpeakerDatasetsRoot = RequireValue(args, ref i, arg);
                    break;
                case "--kws-datasets-root":
                    options.KwsDatasetsRoot = RequireValue(args, ref i, arg);
                    break;
                case "--custom-real":
                    options.CustomRealRoot = RequireValue(args, ref i, arg);
                    break;
                case "--materialization":
                    options.MaterializationMode = RequireValue(args, ref i, arg);
                    break;
                case "--ffmpeg":
                    options.FfmpegPath = RequireValue(args, ref i, arg);
                    break;
                case "--seed":
                    options.PrepareSeed = ParseInt(RequireValue(args, ref i, arg), arg);
                    break;
                case "--suite":
                    options.Suite = RequireValue(args, ref i, arg).Trim().ToLowerInvariant();
                    break;
                case "--provider":
                    options.SpeakerProvider = RequireValue(args, ref i, arg).Trim().ToLowerInvariant();
                    break;
                case "--model-dir":
                    options.SpeakerModelDir = RequireValue(args, ref i, arg);
                    break;
                case "--cohort":
                    options.CohortPath = RequireValue(args, ref i, arg);
                    break;
                case "--kws-model-dir":
                    options.KwsModelDir = RequireValue(args, ref i, arg);
                    break;
                case "--execution-provider":
                    options.ExecutionProvider = ParseExecutionProvider(RequireValue(args, ref i, arg));
                    break;
                case "--callback-samples":
                    options.CallbackSamples = ParsePositiveInt(RequireValue(args, ref i, arg), arg);
                    break;
                case "--threshold":
                    options.ThresholdOverride = ParseFloat(RequireValue(args, ref i, arg), arg);
                    break;
                case "--wakeup-threshold":
                    options.WakeupThresholdOverride = ParseFloat(RequireValue(args, ref i, arg), arg);
                    break;
                case "--bargein-threshold":
                    options.BargeInThresholdOverride = ParseFloat(RequireValue(args, ref i, arg), arg);
                    break;
                case "--singletalk-threshold":
                    options.SingleTalkThresholdOverride = ParseFloat(RequireValue(args, ref i, arg), arg);
                    break;
                case "--high-threshold":
                    options.HighConfidenceThresholdOverride = ParseFloat(RequireValue(args, ref i, arg), arg);
                    break;
                case "--window-ms":
                    options.WindowMsOverride = ParsePositiveInt(RequireValue(args, ref i, arg), arg);
                    break;
                case "--hop-ms":
                    options.HopMsOverride = ParsePositiveInt(RequireValue(args, ref i, arg), arg);
                    break;
                case "--min-speech-ms":
                    options.MinimumSpeechMsOverride = ParsePositiveInt(RequireValue(args, ref i, arg), arg);
                    break;
                case "--inference-timeout-ms":
                    options.InferenceTimeoutMs = ParsePositiveInt(RequireValue(args, ref i, arg), arg);
                    break;
                case "--disable-speaker-dtd":
                    options.EnableSpeakerConditionedDtd = false;
                    break;
                case "--disable-linear-aec":
                    options.EnableLinearAecForSpeaker = false;
                    break;
                case "--strict-enroll-no-fallback":
                    options.StrictProductionEnrollment = true;
                    options.AllowEnrollmentFallback = false;
                    break;
                case "--lenient-enroll":
                    options.StrictProductionEnrollment = false;
                    break;
                case "--skip-asset-hash-check":
                    options.VerifyAssetHashes = false;
                    break;
                case "--disable-prior":
                    options.DisableRecentOwnerPrior = true;
                    break;
                case "--disable-session-adapt":
                    options.DisableSessionOwnerAdaptation = true;
                    break;
                case "--sweep-thresholds":
                    options.Mode = SpeakerBenchmarkMode.SweepThresholds;
                    foreach (string s in RequireValue(args, ref i, arg).Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                        options.SweepThresholds.Add(ParseFloat(s, arg));
                    break;
                case "--sweep-range":
                    options.Mode = SpeakerBenchmarkMode.SweepThresholds;
                    ParseSweepRange(RequireValue(args, ref i, arg), options.SweepThresholds);
                    break;
                case "--sweep-output":
                    options.SweepOutputJsonPath = RequireValue(args, ref i, arg);
                    break;
                case "--sweep-csv":
                    options.SweepOutputCsvPath = RequireValue(args, ref i, arg);
                    break;
                case "--sweep-md":
                    options.SweepOutputMarkdownPath = RequireValue(args, ref i, arg);
                    break;
                case "--scenarios":
                    foreach (string s in RequireValue(args, ref i, arg).Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries))
                        options.ScenarioFilter.Add(s);
                    break;
                case "--max-trials":
                    options.MaxTrials = ParsePositiveInt(RequireValue(args, ref i, arg), arg);
                    break;
                case "--output":
                    options.OutputJsonPath = RequireValue(args, ref i, arg);
                    break;
                case "--csv":
                    options.OutputCsvPath = RequireValue(args, ref i, arg);
                    break;
                case "--md":
                    options.OutputMarkdownPath = RequireValue(args, ref i, arg);
                    break;
                case "--label":
                    options.RunLabel = RequireValue(args, ref i, arg);
                    break;
                case "--compare-reports":
                    options.Mode = SpeakerBenchmarkMode.Compare;
                    while (i + 1 < args.Length && !args[i + 1].StartsWith("--", StringComparison.Ordinal))
                        options.CompareReportPaths.Add(args[++i]);
                    if (options.CompareReportPaths.Count < 2)
                        throw new ArgumentException("--compare-reports requires at least two report JSON paths.");
                    break;
                case "--compare-output":
                    options.CompareOutputJsonPath = RequireValue(args, ref i, arg);
                    break;
                case "--compare-csv":
                    options.CompareOutputCsvPath = RequireValue(args, ref i, arg);
                    break;
                case "--compare-md":
                    options.CompareOutputMarkdownPath = RequireValue(args, ref i, arg);
                    break;
                case "--verbose":
                    options.Verbose = true;
                    break;
                default:
                    throw new ArgumentException($"Unknown option '{arg}'.");
            }
        }

        if (options.Mode == SpeakerBenchmarkMode.PrepareDataset && !args.Any(static a => a.Equals("--prepared-output", StringComparison.OrdinalIgnoreCase)))
            options.PreparedOutputDir = options.DatasetRoot;

        if (options.Mode == SpeakerBenchmarkMode.SweepThresholds)
        {
            options.SweepOutputJsonPath ??= options.OutputJsonPath;
            options.SweepOutputCsvPath ??= options.OutputCsvPath;
            options.SweepOutputMarkdownPath ??= options.OutputMarkdownPath;
        }

        return options;
    }

    private static string ResolveDefaultFfmpeg()
    {
        const string localRuntimeFfmpeg = @"E:\.runtimes\ffmpeg-8.0.1\bin\ffmpeg.exe";
        return File.Exists(localRuntimeFfmpeg) ? localRuntimeFfmpeg : "ffmpeg";
    }

    private static SpeakerBenchmarkMode ParseMode(string value)
        => value.Trim().ToLowerInvariant() switch
        {
            "evaluate" or "eval" => SpeakerBenchmarkMode.Evaluate,
            "prepare" or "prepare-dataset" => SpeakerBenchmarkMode.PrepareDataset,
            "compare" or "compare-reports" => SpeakerBenchmarkMode.Compare,
            "self-test" or "selftest" => SpeakerBenchmarkMode.SelfTest,
            "sweep" or "sweep-thresholds" => SpeakerBenchmarkMode.SweepThresholds,
            _ => throw new ArgumentException($"Invalid --mode '{value}'."),
        };

    private static SpeakerEvaluationLevel ParseEvalLevel(string value)
        => value.Trim().ToLowerInvariant() switch
        {
            "component" or "l1" => SpeakerEvaluationLevel.Component,
            "e2e" or "end-to-end" or "endtoend" or "l2" => SpeakerEvaluationLevel.EndToEnd,
            _ => throw new ArgumentException($"Invalid --eval-level '{value}'. Use 'component' (L1) or 'e2e' (L2)."),
        };

    private static void ParseSweepRange(string spec, List<float> destination)
    {
        string[] parts = spec.Split(':', StringSplitOptions.TrimEntries);
        if (parts.Length != 3)
            throw new ArgumentException($"Invalid --sweep-range '{spec}'. Expected 'min:max:step' (e.g. '1.5:4.5:0.5').");

        float start = ParseFloat(parts[0], "--sweep-range");
        float end = ParseFloat(parts[1], "--sweep-range");
        float step = ParseFloat(parts[2], "--sweep-range");
        if (step <= 0f || end < start)
            throw new ArgumentException($"Invalid --sweep-range '{spec}': require step > 0 and max >= min.");

        for (int idx = 0; idx < 256; idx++)
        {
            float val = start + idx * step;
            if (val > end + step * 1e-3f)
                break;
            destination.Add(MathF.Round(val, 4));
        }
    }

    private static OnnxExecutionProvider ParseExecutionProvider(string value)
        => value.Trim().ToLowerInvariant() switch
        {
            "cpu" => OnnxExecutionProvider.Cpu,
            "cuda" or "gpu" => OnnxExecutionProvider.Cuda,
            _ => throw new ArgumentException($"Unsupported --execution-provider '{value}'. Use 'cpu' or 'cuda'."),
        };

    private static string RequireValue(string[] args, ref int index, string flag)
    {
        if (index + 1 >= args.Length)
            throw new ArgumentException($"Option '{flag}' requires a value.");
        return args[++index];
    }

    private static int ParseInt(string value, string flag)
        => int.TryParse(value, NumberStyles.Integer, CultureInfo.InvariantCulture, out int result)
            ? result
            : throw new ArgumentException($"Invalid integer '{value}' for '{flag}'.");

    private static int ParsePositiveInt(string value, string flag)
    {
        int parsed = ParseInt(value, flag);
        return parsed > 0 ? parsed : throw new ArgumentException($"Option '{flag}' must be positive.");
    }

    private static float ParseFloat(string value, string flag)
        => float.TryParse(value, NumberStyles.Float, CultureInfo.InvariantCulture, out float result) && float.IsFinite(result)
            ? result
            : throw new ArgumentException($"Invalid float '{value}' for '{flag}'.");

    private static void PrintUsage()
    {
        Console.WriteLine(
            """
            VoiceBox.Assistant.Speaker.Benchmark — Production-faithful speaker verification evaluation harness

            Modes:
              --self-test                                  Run deterministic synthesizer, metric & order-invariance checks
              --prepare-dataset                            Materialize frozen v2 dataset + source_map & eval_exclusion_manifest
              --mode evaluate (default)                    Evaluate current branch's SpeakerVerifier on frozen dataset
              --mode sweep --sweep-thresholds <v1,v2,...>  True policy-replayed threshold sweep (no offline score proxy)
              --compare-reports <r1.json> <r2.json> [...]  Compare 2+ benchmark JSON reports side-by-side

            Key Options:
              --eval-level <component|e2e>                 L1 component (default) or L2 real VoiceAssistant (FireRedVAD + KWS + DTD)
              --dataset <dir>                              Frozen dataset root (default: E:\ML\Audio\benchmark\VoiceBox-Speaker-Evaluation-v2)
              --suite <full|test|dev|smoke>                Evaluation suite (default: full; use dev for tuning, test for locked eval)
              --provider <streaming>                       Speaker provider (default: streaming)
              --execution-provider <cpu|cuda>              ONNX Runtime EP (default: cpu)
              --model-dir <dir>                            Optional custom ONNX model directory
              --cohort <path>                              Optional external AS-Norm cohort.bin
              --kws-model-dir <dir>                        Optional SherpaOnnx KWS model dir (used by --eval-level e2e)
              --threshold <float>                          Optional threshold override (default: branch shipping default)
              --high-threshold <float>                     Optional high-confidence threshold override
              --inference-timeout-ms <int>                 L2 VoiceAssistant InferenceTimeoutMs (default: 150)
              --strict-enroll-no-fallback                  Fail enrollment instead of falling back when production gate rejects
              --lenient-enroll                             Bypass production enrollment quality gate (legacy diagnostic mode)
              --skip-asset-hash-check                      Skip pre-run asset SHA-256 verification
              --disable-prior / --disable-session-adapt    Ablate RecentOwnerPrior / SessionOwnerAdaptation
              --sweep-thresholds <a,b,...> / --sweep-range <min:max:step>  Candidate thresholds for --mode sweep
              --sweep-output/--sweep-csv/--sweep-md        Output paths for --mode sweep
              --scenarios <s1,s2,...>                      Filter scenarios / sub-scenarios (e.g. S4,WakeupSameWord)
              --max-trials <n>                             Cap number of trials evaluated
              --output <path> / --csv <path> / --md <path> Write evaluation report JSON, per-trial CSV, and Markdown summary
              --label <name>                               Custom run label shown in reports & comparisons
              --compare-output/--compare-csv/--compare-md  Output paths for --compare-reports
              --speaker-datasets-root <dir>                Source speaker corpora root (default: D:\Temp\voicebox_speaker\datasets)
              --kws-datasets-root <dir>                    Source KWS/noise/RIR corpora root (default: E:\Projects\kws-train\datasets)
              --custom-real <dir>                          Optional S9 real home recordings root (prepare mode)
              --verbose                                    Print per-trial outcomes during evaluation
            """);
    }
}
