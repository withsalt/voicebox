using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;
using VoiceBox.Assistant.Speaker.Benchmark.Dataset;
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
        (string datasetRoot, string manifestSha, SpeakerDatasetManifest manifest, List<SpeakerTrialCase> selectedTrials, Dictionary<string, SpeakerOwnerEntry> ownerMap) =
            await LoadAndValidateManifestAsync(options, cancellationToken).ConfigureAwait(false);

        var totalSw = Stopwatch.StartNew();
        List<IGrouping<string, SpeakerTrialCase>> trialsByOwner = selectedTrials
            .GroupBy(static t => t.OwnerId, StringComparer.Ordinal)
            .OrderBy(static g => g.Key, StringComparer.Ordinal)
            .ToList();

        Console.WriteLine(
            $"[Evaluate] Dataset='{manifest.DatasetName}' (sha256={manifestSha[..12]}), level='{options.EvalLevel}', suite='{options.Suite}', " +
            $"provider='{options.SpeakerProvider}', ep='{options.ExecutionProvider}', owners={trialsByOwner.Count}, trials={selectedTrials.Count}.");

        using AudioServiceManager serviceManager = BuildSpeakerServiceManager(options);
        using var trialContext = new BenchmarkTrialContext();
        ISpeakerService speaker = serviceManager.GetSpeakerServiceInstance();
        string tempProfileDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-bench-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempProfileDir);

        try
        {
            (Dictionary<string, SpeakerEnrollmentOutcome> enrollments, SpeakerEnrollmentAudit audit) =
                await EnrollAllOwnersAsync(speaker, datasetRoot, trialsByOwner.Select(g => ownerMap[g.Key]).ToList(), tempProfileDir, options, trialContext, cancellationToken).ConfigureAwait(false);

            (List<SpeakerTrialResult> results, SpeakerAuthMetadata finalMetadata) =
                await ExecuteTrialsAsync(speaker, options, datasetRoot, selectedTrials, trialsByOwner, ownerMap, enrollments, trialContext, totalSw, cancellationToken).ConfigureAwait(false);

            totalSw.Stop();
            return BuildReport(options, manifest, manifestSha, finalMetadata, audit, results, totalSw.Elapsed.TotalSeconds);
        }
        finally
        {
            try { Directory.Delete(tempProfileDir, recursive: true); }
            catch { }
        }
    }

    public static async Task<SpeakerThresholdSweepReport> RunThresholdSweepAsync(SpeakerBenchmarkOptions options, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (options.SweepThresholds.Count == 0)
            throw new ArgumentException("At least one candidate threshold is required for --sweep-thresholds.");

        (string datasetRoot, string manifestSha, SpeakerDatasetManifest manifest, List<SpeakerTrialCase> selectedTrials, Dictionary<string, SpeakerOwnerEntry> ownerMap) =
            await LoadAndValidateManifestAsync(options, cancellationToken).ConfigureAwait(false);

        List<IGrouping<string, SpeakerTrialCase>> trialsByOwner = selectedTrials
            .GroupBy(static t => t.OwnerId, StringComparer.Ordinal)
            .OrderBy(static g => g.Key, StringComparer.Ordinal)
            .ToList();

        Console.WriteLine(
            $"[Sweep] Policy-verified threshold sweep on '{manifest.DatasetName}' ({options.Suite}, level={options.EvalLevel}, " +
            $"provider={options.SpeakerProvider}, trials={selectedTrials.Count}, thresholds=[{string.Join(", ", options.SweepThresholds.Select(static t => t.ToString("F3")))}]).");

        using AudioServiceManager serviceManager = BuildSpeakerServiceManager(options);
        using var trialContext = new BenchmarkTrialContext();
        ISpeakerService speaker = serviceManager.GetSpeakerServiceInstance();
        string tempProfileDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-sweep-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempProfileDir);

        try
        {
            // Enroll every owner ONCE, then replay the full SpeakerVerifier policy at each candidate threshold!
            (Dictionary<string, SpeakerEnrollmentOutcome> enrollments, SpeakerEnrollmentAudit audit) =
                await EnrollAllOwnersAsync(speaker, datasetRoot, trialsByOwner.Select(g => ownerMap[g.Key]).ToList(), tempProfileDir, options, trialContext, cancellationToken).ConfigureAwait(false);

            var points = new List<SpeakerThresholdSweepPoint>(options.SweepThresholds.Count);
            SpeakerAuthMetadata? baseMeta = null;
            float? origThreshold = options.ThresholdOverride;
            float? origHighThreshold = options.HighConfidenceThresholdOverride;

            try
            {
                foreach (float th in options.SweepThresholds)
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    options.ThresholdOverride = th;
                    options.HighConfidenceThresholdOverride = null; // Let branch default margin apply cleanly (+0.80 AS-Norm / +0.15 legacy)
                    var pointSw = Stopwatch.StartNew();
                    (List<SpeakerTrialResult> results, SpeakerAuthMetadata meta) =
                        await ExecuteTrialsAsync(speaker, options, datasetRoot, selectedTrials, trialsByOwner, ownerMap, enrollments, trialContext, pointSw, cancellationToken).ConfigureAwait(false);
                    pointSw.Stop();
                    baseMeta ??= meta;

                    SpeakerSliceMetrics overall = SpeakerMetricsCalculator.Compute("Overall", results);
                    SpeakerSliceMetrics humanImpostor = SpeakerMetricsCalculator.Compute(
                        "OverallHumanImpostor",
                        results.Where(static r => r.Scenario != nameof(SpeakerScenarioCategory.BargeInPureEcho)).ToList());
                    IReadOnlyList<SpeakerSliceMetrics> scenarios = SpeakerMetricsCalculator.BuildScenarioSlices(results);
                    points.Add(new SpeakerThresholdSweepPoint(meta.EffectiveThreshold, meta.EffectiveHighConfidenceThreshold, pointSw.Elapsed.TotalSeconds, overall, humanImpostor, scenarios));

                    Console.WriteLine(
                        $"[Sweep] th={meta.EffectiveThreshold:F3} (high={meta.EffectiveHighConfidenceThreshold:F3}) -> " +
                        $"TPR={overall.Tpr * 100:F2}%, HumanFAR={humanImpostor.Far * 100:F2}%, Unavail={overall.UnavailableCount}, Insuff={overall.InsufficientEvidenceCount} ({pointSw.Elapsed.TotalSeconds:F1}s)");
                }
            }
            finally
            {
                options.ThresholdOverride = origThreshold;
                options.HighConfidenceThresholdOverride = origHighThreshold;
            }

            (string branch, string commit, _) = SpeakerAuthMetadataInspector.GetGitInfo(Environment.CurrentDirectory);
            string runLabel = !string.IsNullOrWhiteSpace(options.RunLabel)
                ? options.RunLabel
                : $"{branch}_{options.SpeakerProvider}_{options.Suite}_sweep";

            return new SpeakerThresholdSweepReport(
                SchemaVersion: "2.0",
                RunLabel: runLabel,
                GeneratedAtUtc: DateTimeOffset.UtcNow,
                GitBranch: branch,
                GitCommit: commit,
                DatasetName: manifest.DatasetName,
                DatasetManifestSha256: manifestSha,
                Suite: options.Suite,
                BaseAlgorithm: baseMeta!,
                EnrollmentAudit: audit,
                Points: points);
        }
        finally
        {
            try { Directory.Delete(tempProfileDir, recursive: true); }
            catch { }
        }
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

    private static async Task<(string DatasetRoot, string ManifestSha, SpeakerDatasetManifest Manifest, List<SpeakerTrialCase> SelectedTrials, Dictionary<string, SpeakerOwnerEntry> OwnerMap)> LoadAndValidateManifestAsync(
        SpeakerBenchmarkOptions options,
        CancellationToken cancellationToken)
    {
        string datasetRoot = Path.GetFullPath(options.DatasetRoot);
        string manifestPath = Path.Combine(datasetRoot, "manifest.json");
        if (!File.Exists(manifestPath))
            throw new FileNotFoundException($"Frozen benchmark manifest not found at '{manifestPath}'. Run with --prepare-dataset first.", manifestPath);

        string manifestSha = SpeakerAuthMetadataInspector.ComputeFileSha256(manifestPath);
        SpeakerDatasetManifest manifest = JsonSerializer.Deserialize<SpeakerDatasetManifest>(await File.ReadAllTextAsync(manifestPath, cancellationToken).ConfigureAwait(false), JsonOptions)
            ?? throw new InvalidDataException($"Failed to parse dataset manifest '{manifestPath}'.");

        List<SpeakerTrialCase> selectedTrials = SelectTrials(manifest.Trials, options);
        if (selectedTrials.Count == 0)
            throw new InvalidOperationException($"No trials matched suite='{options.Suite}', scenarios='{string.Join(',', options.ScenarioFilter)}'.");

        Dictionary<string, SpeakerOwnerEntry> ownerMap = manifest.Owners.ToDictionary(static o => o.OwnerId, StringComparer.Ordinal);
        if (options.VerifyAssetHashes)
            VerifyReferencedAssets(datasetRoot, manifest, selectedTrials, ownerMap);

        return (datasetRoot, manifestSha, manifest, selectedTrials, ownerMap);
    }

    private static void VerifyReferencedAssets(
        string datasetRoot,
        SpeakerDatasetManifest manifest,
        List<SpeakerTrialCase> selectedTrials,
        Dictionary<string, SpeakerOwnerEntry> ownerMap)
    {
        var referenced = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        void Add(string? rel)
        {
            if (!string.IsNullOrWhiteSpace(rel))
                referenced.Add(rel);
        }

        var usedOwnerIds = selectedTrials.Select(static t => t.OwnerId).ToHashSet(StringComparer.Ordinal);
        foreach (string ownerId in usedOwnerIds)
        {
            if (!ownerMap.TryGetValue(ownerId, out SpeakerOwnerEntry? o))
                throw new InvalidDataException($"Manifest missing owner '{ownerId}'.");
            Add(o.BaseNearRirPath);
            Add(o.BaseEchoRirPath);
            Add(o.BaseAmbientNoisePath);
            Add(o.CalibrationTtsPath);
            foreach (string p in o.CleanEnrollPaths) Add(p);
            foreach (string p in o.DoubleTalkEnrollPaths) Add(p);
            foreach (string p in o.WakeupEnrollPaths) Add(p);
        }
        foreach (SpeakerTrialCase t in selectedTrials)
        {
            Add(t.NearAudioPath);
            Add(t.WarmupOwnerAudioPath);
            Add(t.FarEndAudioPath);
            Add(t.RealEchoMicPath);
            Add(t.RealEchoRenderPath);
            Add(t.NearRirPath);
            Add(t.EchoRirPath);
            Add(t.PathChangeEchoRirPath);
            Add(t.NoiseAudioPath);
        }

        Parallel.ForEach(referenced, rel =>
        {
            string full = Path.Combine(datasetRoot, rel);
            if (!File.Exists(full))
                throw new FileNotFoundException($"Missing referenced benchmark asset: '{full}'.", full);
            if (manifest.AssetSha256.TryGetValue(rel, out string? expectedSha))
            {
                string actualSha = DeterministicHash.ComputeFileSha256(full);
                if (!string.Equals(actualSha, expectedSha, StringComparison.OrdinalIgnoreCase))
                    throw new InvalidDataException($"Asset hash mismatch for '{rel}': expected {expectedSha}, got {actualSha}.");
            }
        });
    }

    private static async Task<(Dictionary<string, SpeakerEnrollmentOutcome> Outcomes, SpeakerEnrollmentAudit Audit)> EnrollAllOwnersAsync(
        ISpeakerService speaker,
        string datasetRoot,
        List<SpeakerOwnerEntry> owners,
        string tempProfileDir,
        SpeakerBenchmarkOptions options,
        BenchmarkTrialContext trialContext,
        CancellationToken cancellationToken)
    {
        var outcomes = new Dictionary<string, SpeakerEnrollmentOutcome>(StringComparer.Ordinal);
        var fallbackIds = new List<string>();
        var failedIds = new List<string>();
        int strictPassed = 0;

        foreach (SpeakerOwnerEntry owner in owners)
        {
            cancellationToken.ThrowIfCancellationRequested();
            string profilePath = Path.Combine(tempProfileDir, $"{owner.OwnerId}.json");
            SpeakerEnrollmentOutcome outcome = await SpeakerProfileEnrollmentRunner
                .EnrollOwnerAsync(speaker, datasetRoot, owner, profilePath, options, trialContext, cancellationToken)
                .ConfigureAwait(false);
            outcomes[owner.OwnerId] = outcome;
            if (!outcome.Succeeded)
                failedIds.Add($"{owner.OwnerId}({outcome.DiagnosticReason})");
            else if (outcome.StrictPassed)
                strictPassed++;
            else
                fallbackIds.Add($"{owner.OwnerId}({outcome.DiagnosticReason})");
        }

        string protocol = options.StrictProductionEnrollment
            ? (options.AllowEnrollmentFallback ? "production-strict-with-fallback" : "production-strict")
            : "lenient-legacy";
        var audit = new SpeakerEnrollmentAudit(
            Protocol: protocol,
            MinSegmentAgreement: options.StrictProductionEnrollment ? 0.40f : 0.25f,
            MinCleanSegmentsRetained: options.StrictProductionEnrollment ? 4 : 2,
            TotalOwners: owners.Count,
            StrictPassedOwners: strictPassed,
            FallbackUsedOwners: fallbackIds.Count,
            FailedOwners: failedIds.Count,
            FallbackOwnerIds: fallbackIds,
            FailedOwnerIds: failedIds);

        Console.WriteLine(
            $"[Enroll] protocol={audit.Protocol}, total={audit.TotalOwners}, strictPassed={audit.StrictPassedOwners}, " +
            $"fallbackUsed={audit.FallbackUsedOwners}, failed={audit.FailedOwners}.");
        return (outcomes, audit);
    }

    private static async Task<(List<SpeakerTrialResult> Results, SpeakerAuthMetadata Metadata)> ExecuteTrialsAsync(
        ISpeakerService speaker,
        SpeakerBenchmarkOptions options,
        string datasetRoot,
        List<SpeakerTrialCase> selectedTrials,
        List<IGrouping<string, SpeakerTrialCase>> trialsByOwner,
        Dictionary<string, SpeakerOwnerEntry> ownerMap,
        Dictionary<string, SpeakerEnrollmentOutcome> enrollments,
        BenchmarkTrialContext trialContext,
        Stopwatch elapsedSw,
        CancellationToken cancellationToken)
    {
        var results = new List<SpeakerTrialResult>(selectedTrials.Count);
        SpeakerAuthMetadata? capturedMetadata = null;
        bool anySpeakerCondActive = false;
        bool anyRealKws = false;
        int completed = 0;

        foreach (IGrouping<string, SpeakerTrialCase> ownerGroup in trialsByOwner)
        {
            cancellationToken.ThrowIfCancellationRequested();
            SpeakerOwnerEntry owner = ownerMap[ownerGroup.Key];
            SpeakerEnrollmentOutcome enroll = enrollments[owner.OwnerId];

            foreach (SpeakerTrialCase trial in ownerGroup)
            {
                cancellationToken.ThrowIfCancellationRequested();
                SpeakerTrialResult trialResult;
                if (!enroll.Succeeded || string.IsNullOrWhiteSpace(enroll.ProfilePath))
                {
                    trialResult = CreateEnrollmentFailedResult(trial, enroll.DiagnosticReason ?? "EnrollmentFailed");
                }
                else
                {
                    try
                    {
                        (SpeakerTrialResult res, SpeakerAuthMetadata meta) = options.EvalLevel == SpeakerEvaluationLevel.EndToEnd
                            ? await VoiceBoxAssistantEndToEndRunner.RunTrialAsync(speaker, options, datasetRoot, owner, enroll.ProfilePath, trial, trialContext, cancellationToken).ConfigureAwait(false)
                            : await VoiceBoxSpeakerVerifierRunner.RunTrialAsync(speaker, options, datasetRoot, owner, enroll.ProfilePath, trial, trialContext, cancellationToken).ConfigureAwait(false);
                        trialResult = res;
                        capturedMetadata ??= meta;
                        if (meta.SpeakerConditionedDtdEnabled)
                            anySpeakerCondActive = true;
                        if (meta.RealKwsEnabled)
                            anyRealKws = true;
                    }
                    catch (Exception ex) when (ex is not OperationCanceledException)
                    {
                        trialResult = CreateErrorResult(trial, ex.Message);
                    }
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
                    Console.WriteLine($"[Evaluate] Progress: {completed}/{selectedTrials.Count} ({completed * 100.0 / selectedTrials.Count:F1}%), elapsed={elapsedSw.Elapsed.TotalSeconds:F1}s");
                }
            }
        }

        Dictionary<string, int> orderIndex = selectedTrials.Select((t, i) => (t.TrialId, i)).ToDictionary(static x => x.TrialId, static x => x.i, StringComparer.Ordinal);
        results.Sort((a, b) => orderIndex[a.TrialId].CompareTo(orderIndex[b.TrialId]));

        SpeakerAuthMetadata finalMetadata = capturedMetadata is not null
            ? capturedMetadata with { SpeakerConditionedDtdEnabled = anySpeakerCondActive, RealKwsEnabled = anyRealKws }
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
                SpeakerConditionedDtdEnabled: anySpeakerCondActive,
                LinearAecForSpeakerEnabled: options.EnableLinearAecForSpeaker,
                EvalLevel: options.EvalLevel.ToString());

        return (results, finalMetadata);
    }

    private static SpeakerBenchmarkReport BuildReport(
        SpeakerBenchmarkOptions options,
        SpeakerDatasetManifest manifest,
        string manifestSha,
        SpeakerAuthMetadata metadata,
        SpeakerEnrollmentAudit audit,
        List<SpeakerTrialResult> results,
        double totalWallSeconds)
    {
        (string branch, string commit, bool dirty) = SpeakerAuthMetadataInspector.GetGitInfo(Environment.CurrentDirectory);
        string runLabel = !string.IsNullOrWhiteSpace(options.RunLabel)
            ? options.RunLabel
            : $"{branch}_{options.SpeakerProvider}_{options.EvalLevel.ToString().ToLowerInvariant()}_{(SpeakerAuthMetadataInspector.IsAsNormBranch ? "asnorm" : "legacy")}";

        SpeakerSliceMetrics overall = SpeakerMetricsCalculator.Compute("Overall", results);
        SpeakerSliceMetrics overallHumanImpostor = SpeakerMetricsCalculator.Compute(
            "OverallHumanImpostor",
            results.Where(static r => r.Scenario != nameof(SpeakerScenarioCategory.BargeInPureEcho)).ToList());
        IReadOnlyList<SpeakerSliceMetrics> scenarioSlices = SpeakerMetricsCalculator.BuildScenarioSlices(results);
        IReadOnlyList<SpeakerSliceMetrics> detailedSlices = SpeakerMetricsCalculator.BuildDetailedSlices(results);

        return new SpeakerBenchmarkReport(
            SchemaVersion: "2.0",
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
            Algorithm: metadata,
            EnrolledOwnerCount: audit.TotalOwners,
            TotalWallSeconds: totalWallSeconds,
            Overall: overall,
            ScenarioSlices: scenarioSlices,
            DetailedSlices: detailedSlices,
            Trials: results,
            EnrollmentAudit: audit,
            OverallHumanImpostor: overallHumanImpostor);
    }

    private static List<SpeakerTrialCase> SelectTrials(IReadOnlyList<SpeakerTrialCase> allTrials, SpeakerBenchmarkOptions options)
    {
        IEnumerable<SpeakerTrialCase> query = allTrials;
        if (!string.Equals(options.Suite, "full", StringComparison.OrdinalIgnoreCase))
        {
            query = query.Where(t =>
                string.Equals(t.Split, options.Suite, StringComparison.OrdinalIgnoreCase)
                || t.SuiteTags.Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries)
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

    private static SpeakerTrialResult CreateEnrollmentFailedResult(SpeakerTrialCase trial, string reason)
        => CreateErrorResult(trial, error: null) with { Status = "Unavailable", Reason = $"EnrollmentFailed:{reason}" };

    private static SpeakerTrialResult CreateErrorResult(SpeakerTrialCase trial, string? error)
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
            Tag: trial.Tag,
            Split: trial.Split,
            SourceDurationMs: trial.SourceDurationSeconds * 1000.0,
            PairedGroupId: trial.PairedGroupId);
}
