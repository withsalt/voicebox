using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using VoiceBox.Assistant.Speaker.Benchmark.Harness;
using VoiceBox.Assistant.Speaker.Benchmark.Models;
using VoiceBox.Core;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Speaker.CampPlus;
using VoiceBox.Speaker.WeSpeaker;

namespace VoiceBox.Assistant.Speaker.Benchmark.Evaluation;

internal static class SpeakerBenchmarkEvaluator
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        PropertyNameCaseInsensitive = true,
    };

    public static async Task<SpeakerBenchmarkReport> RunAsync(SpeakerBenchmarkOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        string datasetRoot = Path.GetFullPath(options.DatasetRoot);
        string manifestPath = Path.Combine(datasetRoot, "manifest.json");
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException($"Frozen benchmark manifest not found at '{manifestPath}'. Run with --prepare-dataset first.", manifestPath);

        var totalSw = Stopwatch.StartNew();
        string manifestSha = SpeakerAuthMetadataInspector.ComputeFileSha256(manifestPath);
        SpeakerDatasetManifest manifest = JsonSerializer.Deserialize<SpeakerDatasetManifest>(await File.ReadAllTextAsync(manifestPath, cancellationToken).ConfigureAwait(false), JsonOptions)
            ?? throw new InvalidDataException($"Failed to parse dataset manifest '{manifestPath}'.");

        List<SpeakerTrialCase> selectedTrials = SelectTrials(manifest.Trials, options);
        if (selectedTrials.Count == 0)
            throw new InvalidOperationException($"No trials matched suite='{options.Suite}', scenarios='{string.Join(',', options.ScenarioFilter)}'.");

        Dictionary<string, SpeakerOwnerEntry> ownerMap = manifest.Owners.ToDictionary(static o => o.OwnerId, StringComparer.Ordinal);
        List<IGrouping<string, SpeakerTrialCase>> trialsByOwner = selectedTrials
            .GroupBy(static t => t.OwnerId, StringComparer.Ordinal)
            .OrderBy(static g => g.Key, StringComparer.Ordinal)
            .ToList();

        Console.WriteLine(
            $"[Evaluate] Dataset='{manifest.DatasetName}' (sha256={manifestSha[..12]}), suite='{options.Suite}', " +
            $"provider='{options.SpeakerProvider}', ep='{options.ExecutionProvider}', owners={trialsByOwner.Count}, trials={selectedTrials.Count}.");

        using AudioServiceManager serviceManager = BuildSpeakerServiceManager(options);
        using var trialContext = new BenchmarkTrialContext();
        ISpeakerService speaker = serviceManager.GetSpeakerServiceInstance();
        string tempProfileDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-bench-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempProfileDir);

        var results = new List<SpeakerTrialResult>(selectedTrials.Count);
        SpeakerAuthMetadata? capturedMetadata = null;
        bool anySpeakerCondActive = false;
        int completed = 0;

        try
        {
            foreach (IGrouping<string, SpeakerTrialCase> ownerGroup in trialsByOwner)
            {
                cancellationToken.ThrowIfCancellationRequested();
                if (!ownerMap.TryGetValue(ownerGroup.Key, out SpeakerOwnerEntry? owner))
                    throw new InvalidOperationException($"Owner '{ownerGroup.Key}' missing from manifest.");

                string profilePath = Path.Combine(tempProfileDir, $"{owner.OwnerId}.json");
                await SpeakerProfileEnrollmentRunner.EnrollOwnerAsync(speaker, datasetRoot, owner, profilePath, trialContext, cancellationToken).ConfigureAwait(false);

                foreach (SpeakerTrialCase trial in ownerGroup)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    SpeakerTrialResult trialResult;
                    try
                    {
                        (SpeakerTrialResult res, SpeakerAuthMetadata meta) = await VoiceBoxSpeakerVerifierRunner
                            .RunTrialAsync(speaker, options, datasetRoot, owner, profilePath, trial, trialContext, cancellationToken)
                            .ConfigureAwait(false);
                        trialResult = res;
                        capturedMetadata ??= meta;
                        if (meta.SpeakerConditionedDtdEnabled)
                            anySpeakerCondActive = true;
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException)
                    {
                        trialResult = CreateErrorResult(trial, ex.Message);
                    }

                    results.Add(trialResult);
                    completed++;
                    if (options.Verbose)
                    {
                        Console.WriteLine(
                            $"  [{completed}/{selectedTrials.Count}] {trial.TrialId} ({trial.Scenario}/{trial.SubScenario}) " +
                            $"target={trial.IsTargetOwner} -> {trialResult.Status} ({trialResult.Reason}) " +
                            $"score={trialResult.FinalScore:F3}/th={trialResult.Threshold:F3} ttv={trialResult.TimeToVerifyMs?.ToString("F0") ?? "-"}ms");
                    }
                    else if (completed % 100 == 0 || completed == selectedTrials.Count)
                    {
                        Console.WriteLine($"[Evaluate] Progress: {completed}/{selectedTrials.Count} ({completed * 100.0 / selectedTrials.Count:F1}%), elapsed={totalSw.Elapsed.TotalSeconds:F1}s");
                    }
                }
            }
        }
        finally
        {
            try { Directory.Delete(tempProfileDir, recursive: true); }
            catch { }
        }

        totalSw.Stop();
        (string branch, string commit, bool dirty) = SpeakerAuthMetadataInspector.GetGitInfo(Environment.CurrentDirectory);
        string runLabel = !string.IsNullOrWhiteSpace(options.RunLabel)
            ? options.RunLabel
            : $"{branch}_{options.SpeakerProvider}_{(SpeakerAuthMetadataInspector.IsAsNormBranch ? "asnorm" : "legacy")}";

        SpeakerAuthMetadata finalMetadata = capturedMetadata is not null
            ? capturedMetadata with { SpeakerConditionedDtdEnabled = anySpeakerCondActive }
            : new SpeakerAuthMetadata(
            AlgorithmFamily: SpeakerAuthMetadataInspector.IsAsNormBranch ? "as-norm" : "legacy-cosine",
            ScoreScale: SpeakerAuthMetadataInspector.IsAsNormBranch ? "z-score" : "cosine",
            SpeakerProvider: options.SpeakerProvider.ToLowerInvariant(),
            ModelId: speaker.ModelId ?? speaker.GetType().Name,
            ModelDigest: speaker.ModelDigest ?? "unknown",
            EmbeddingSize: speaker.EmbeddingSize,
            SampleRate: speaker.SampleRate,
            WindowSamples: speaker.StreamingWindowSamples,
            HopSamples: speaker.StreamingHopSamples,
            EffectiveThreshold: options.ThresholdOverride ?? speaker.Threshold,
            EffectiveHighConfidenceThreshold: options.HighConfidenceThresholdOverride ?? (options.ThresholdOverride ?? speaker.Threshold),
            IndeterminateScoreMargin: 0,
            CohortPath: options.CohortPath ?? speaker.CohortPath,
            CohortSha256: null,
            ExecutionProvider: options.ExecutionProvider.ToString(),
            SpeakerConditionedDtdEnabled: options.EnableSpeakerConditionedDtd,
            LinearAecForSpeakerEnabled: options.EnableLinearAecForSpeaker);

        // Preserve canonical manifest trial order in report.
        Dictionary<string, int> orderIndex = selectedTrials.Select((t, i) => (t.TrialId, i)).ToDictionary(static x => x.TrialId, static x => x.i, StringComparer.Ordinal);
        results.Sort((a, b) => orderIndex[a.TrialId].CompareTo(orderIndex[b.TrialId]));

        SpeakerSliceMetrics overall = SpeakerMetricsCalculator.Compute("Overall", results);
        IReadOnlyList<SpeakerSliceMetrics> scenarioSlices = SpeakerMetricsCalculator.BuildScenarioSlices(results);
        IReadOnlyList<SpeakerSliceMetrics> detailedSlices = SpeakerMetricsCalculator.BuildDetailedSlices(results);

        return new SpeakerBenchmarkReport(
            SchemaVersion: "1.0",
            RunLabel: runLabel,
            GeneratedAtUtc: DateTimeOffset.UtcNow,
            GitBranch: branch,
            GitCommit: commit,
            GitWorktreeDirty: dirty,
            MachineName: Environment.MachineName,
            DotNetVersion: RuntimeInformation.FrameworkDescription,
            DatasetName: manifest.DatasetName,
            DatasetManifestSha256: manifestSha,
            Suite: options.Suite,
            CallbackSamples: options.CallbackSamples,
            Algorithm: finalMetadata,
            EnrolledOwnerCount: trialsByOwner.Count,
            TotalWallSeconds: totalSw.Elapsed.TotalSeconds,
            Overall: overall,
            ScenarioSlices: scenarioSlices,
            DetailedSlices: detailedSlices,
            Trials: results);
    }

    public static AudioServiceManager BuildSpeakerServiceManager(SpeakerBenchmarkOptions options)
    {
        var manager = new AudioServiceManager();
        string provider = options.SpeakerProvider.Trim().ToLowerInvariant();
        if (provider is "wespeaker" or "ws")
        {
            manager.AddWeSpeakerService(o =>
            {
                o.SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;
                o.ChannelCount = 1;
                o.SampleFormat = SampleFormat.Float32;
                o.ExecutionProvider = options.ExecutionProvider;
                o.WindowMs = options.WindowMsOverride ?? 500;
                o.HopMs = options.HopMsOverride ?? 200;
                o.MinWindowRms = 0f;
                if (!string.IsNullOrWhiteSpace(options.SpeakerModelDir))
                    o.ModelDir = options.SpeakerModelDir;
            });
        }
        else if (provider is "campplus" or "cam++" or "cp")
        {
            manager.AddCampPlusSpeakerService(o =>
            {
                o.SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;
                o.ChannelCount = 1;
                o.SampleFormat = SampleFormat.Float32;
                o.ExecutionProvider = options.ExecutionProvider;
                o.WindowMs = options.WindowMsOverride ?? 500;
                o.HopMs = options.HopMsOverride ?? 100;
                o.MinWindowRms = 0f;
                if (!string.IsNullOrWhiteSpace(options.SpeakerModelDir))
                    o.ModelDir = options.SpeakerModelDir;
            });
        }
        else
        {
            throw new ArgumentException($"Unsupported speaker provider '{options.SpeakerProvider}'. Use 'wespeaker' or 'campplus'.");
        }

        return (AudioServiceManager)manager.Build();
    }

    private static List<SpeakerTrialCase> SelectTrials(IReadOnlyList<SpeakerTrialCase> allTrials, SpeakerBenchmarkOptions options)
    {
        IEnumerable<SpeakerTrialCase> query = allTrials;
        if (!string.Equals(options.Suite, "full", StringComparison.OrdinalIgnoreCase))
        {
            query = query.Where(t => t.SuiteTags.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
                .Any(tag => string.Equals(tag, options.Suite, StringComparison.OrdinalIgnoreCase)));
        }

        if (options.ScenarioFilter.Count > 0)
        {
            query = query.Where(t => options.ScenarioFilter.Any(f =>
                t.Scenario.ToString().Contains(f, StringComparison.OrdinalIgnoreCase)
                || t.SubScenario.Contains(f, StringComparison.OrdinalIgnoreCase)
                || t.TrialId.StartsWith(f, StringComparison.OrdinalIgnoreCase)));
        }

        List<SpeakerTrialCase> filtered = query.ToList();
        if (options.MaxTrials > 0 && filtered.Count > options.MaxTrials)
            filtered = filtered.Take(options.MaxTrials).ToList();
        return filtered;
    }

    private static SpeakerTrialResult CreateErrorResult(SpeakerTrialCase trial, string error)
        => new(
            TrialId: trial.TrialId,
            Scenario: trial.Scenario.ToString(),
            SubScenario: trial.SubScenario,
            Purpose: trial.Purpose,
            OwnerId: trial.OwnerId,
            ClusterId: trial.ClusterId,
            IsTargetOwner: trial.IsTargetOwner,
            NegativeKind: trial.NegativeKind,
            TrialCorpus: trial.TrialCorpus,
            StrongUpstreamEvidence: trial.StrongUpstreamEvidence,
            Status: "Error",
            Reason: "BenchmarkException",
            Accepted: false,
            FinalScore: float.NaN,
            EarlyScore: float.NaN,
            Threshold: float.NaN,
            RawCosineScore: float.NaN,
            CompetitorScore: float.NaN,
            OrthogonalOwnerScore: float.NaN,
            LogLikelihoodRatio: 0f,
            ObservedWindows: 0,
            MatchedWindows: 0,
            RejectedWindows: 0,
            AmbiguousWindows: 0,
            HighConfidenceMatch: false,
            UsedRecentOwnerPrior: false,
            UsedStrongUpstreamEvidence: false,
            OracleSpeechOnsetMs: 0,
            ActiveSpeechDurationMs: 0,
            ExposedAudioSeconds: 0,
            TimeToVerifyMs: null,
            TimeToVerifyEndToEndMs: null,
            TimeToRejectMs: null,
            DtdTriggeredInterrupt: false,
            InferencesCompleted: 0,
            AverageInferenceMs: 0,
            MaxInferenceMs: 0,
            TotalWallMs: 0,
            Error: error,
            Tag: trial.Tag);
}
