using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Evaluation;

internal static class SpeakerRunComparator
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        PropertyNameCaseInsensitive = true,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    public static SpeakerComparisonReport Compare(IReadOnlyList<string> reportPaths)
    {
        if (reportPaths.Count < 2)
            throw new ArgumentException("At least two report JSON paths are required for comparison.", nameof(reportPaths));

        var loaded = new List<(string Path, SpeakerBenchmarkReport Report)>(reportPaths.Count);
        foreach (string path in reportPaths)
        {
            string full = Path.GetFullPath(path);
            if (!File.Exists(full))
                throw new FileNotFoundException($"Report file not found: '{full}'.", full);
            SpeakerBenchmarkReport report = JsonSerializer.Deserialize<SpeakerBenchmarkReport>(File.ReadAllText(full), JsonOptions)
                ?? throw new InvalidDataException($"Unable to deserialize report '{full}'.");
            loaded.Add((full, report));
        }

        SpeakerBenchmarkReport baseline = loaded[0].Report;
        var notes = new List<string>();
        var configDiffs = new List<string>();
        bool strictlyComparable = true;

        var baselineTrialIds = baseline.Trials.Select(static t => t.TrialId).ToHashSet(StringComparer.Ordinal);
        for (int i = 1; i < loaded.Count; i++)
        {
            SpeakerBenchmarkReport cur = loaded[i].Report;
            if (!string.Equals(cur.DatasetManifestSha256, baseline.DatasetManifestSha256, StringComparison.OrdinalIgnoreCase))
            {
                strictlyComparable = false;
                notes.Add($"Manifest SHA mismatch: '{cur.RunLabel}' ({cur.DatasetManifestSha256[..Math.Min(12, cur.DatasetManifestSha256.Length)]}) != baseline '{baseline.RunLabel}'.");
            }
            if (!string.Equals(cur.Suite, baseline.Suite, StringComparison.OrdinalIgnoreCase))
            {
                strictlyComparable = false;
                notes.Add($"Suite mismatch: '{cur.RunLabel}' ({cur.Suite}) != baseline '{baseline.RunLabel}' ({baseline.Suite}).");
            }
            var curIds = cur.Trials.Select(static t => t.TrialId).ToHashSet(StringComparer.Ordinal);
            if (!curIds.SetEquals(baselineTrialIds))
            {
                strictlyComparable = false;
                notes.Add($"Trial ID sets differ between '{cur.RunLabel}' ({curIds.Count}) and '{baseline.RunLabel}' ({baselineTrialIds.Count}).");
            }
            if (!string.Equals(cur.Algorithm.EvalLevel, baseline.Algorithm.EvalLevel, StringComparison.OrdinalIgnoreCase))
            {
                strictlyComparable = false;
                notes.Add($"EvalLevel mismatch: '{cur.RunLabel}' ({cur.Algorithm.EvalLevel}) != baseline '{baseline.RunLabel}' ({baseline.Algorithm.EvalLevel}).");
            }

            // Record explicit configuration differences even when dataset & trial IDs match!
            CheckDiff(configDiffs, cur.RunLabel, baseline.RunLabel, "EnrollmentProtocol", cur.Algorithm.EnrollmentProtocol, baseline.Algorithm.EnrollmentProtocol);
            CheckDiff(configDiffs, cur.RunLabel, baseline.RunLabel, "SpeakerProvider", cur.Algorithm.SpeakerProvider, baseline.Algorithm.SpeakerProvider);
            CheckDiff(configDiffs, cur.RunLabel, baseline.RunLabel, "Window/Hop", $"{cur.Algorithm.WindowSamples}/{cur.Algorithm.HopSamples}", $"{baseline.Algorithm.WindowSamples}/{baseline.Algorithm.HopSamples}");
            CheckDiff(configDiffs, cur.RunLabel, baseline.RunLabel, "SpeakerCondDTD", cur.Algorithm.SpeakerConditionedDtdEnabled.ToString(), baseline.Algorithm.SpeakerConditionedDtdEnabled.ToString());
            CheckDiff(configDiffs, cur.RunLabel, baseline.RunLabel, "LinearAecForSpeaker", cur.Algorithm.LinearAecForSpeakerEnabled.ToString(), baseline.Algorithm.LinearAecForSpeakerEnabled.ToString());
            CheckDiff(configDiffs, cur.RunLabel, baseline.RunLabel, "InferenceTimeoutMs", cur.Algorithm.InferenceTimeoutMs.ToString(CultureInfo.InvariantCulture), baseline.Algorithm.InferenceTimeoutMs.ToString(CultureInfo.InvariantCulture));
            CheckDiff(configDiffs, cur.RunLabel, baseline.RunLabel, "ExecutionProvider", cur.Algorithm.ExecutionProvider, baseline.Algorithm.ExecutionProvider);
        }

        var usedLabels = new Dictionary<string, int>(StringComparer.Ordinal);
        var headers = new List<SpeakerComparisonRunHeader>(loaded.Count);
        var effectiveLabels = new List<string>(loaded.Count);
        foreach ((string path, SpeakerBenchmarkReport r) in loaded)
        {
            string label = r.RunLabel;
            if (usedLabels.TryGetValue(label, out int count))
            {
                usedLabels[label] = count + 1;
                label = $"{label}#{count + 1}";
            }
            else
            {
                usedLabels[label] = 1;
            }
            effectiveLabels.Add(label);
            headers.Add(new SpeakerComparisonRunHeader(
                Label: label,
                ReportPath: path,
                GitBranch: r.GitBranch,
                GitCommit: r.GitCommit,
                AlgorithmFamily: r.Algorithm.AlgorithmFamily,
                ScoreScale: r.Algorithm.ScoreScale,
                SpeakerProvider: r.Algorithm.SpeakerProvider,
                ModelId: r.Algorithm.ModelId,
                EffectiveThreshold: r.Algorithm.EffectiveThreshold,
                EffectiveHighConfidenceThreshold: r.Algorithm.EffectiveHighConfidenceThreshold,
                EvalLevel: r.Algorithm.EvalLevel,
                EnrollmentProtocol: r.Algorithm.EnrollmentProtocol,
                WindowSamples: r.Algorithm.WindowSamples,
                HopSamples: r.Algorithm.HopSamples,
                SpeakerConditionedDtdEnabled: r.Algorithm.SpeakerConditionedDtdEnabled,
                LinearAecForSpeakerEnabled: r.Algorithm.LinearAecForSpeakerEnabled,
                InferenceTimeoutMs: r.Algorithm.InferenceTimeoutMs));
        }

        var sliceOrder = new List<string> { "Overall", "OverallHumanImpostor" };
        var sliceSeen = new HashSet<string>(sliceOrder, StringComparer.Ordinal);
        foreach (SpeakerBenchmarkReport r in loaded.Select(static x => x.Report))
        {
            foreach (SpeakerSliceMetrics s in r.ScenarioSlices)
            {
                if (sliceSeen.Add(s.SliceName))
                    sliceOrder.Add(s.SliceName);
            }
        }
        foreach (SpeakerBenchmarkReport r in loaded.Select(static x => x.Report))
        {
            foreach (SpeakerSliceMetrics s in r.DetailedSlices.Where(static d => d.SliceName.StartsWith("CrossCut:", StringComparison.Ordinal)))
            {
                if (sliceSeen.Add(s.SliceName))
                    sliceOrder.Add(s.SliceName);
            }
        }

        var sliceMaps = loaded.Select(static x => BuildSliceLookup(x.Report)).ToList();
        var rows = new List<SpeakerComparisonSliceRow>(sliceOrder.Count);
        foreach (string sliceName in sliceOrder)
        {
            var cells = new List<SpeakerComparisonSliceCell>(loaded.Count);
            int pos = 0;
            int neg = 0;
            for (int i = 0; i < loaded.Count; i++)
            {
                if (!sliceMaps[i].TryGetValue(sliceName, out SpeakerSliceMetrics? m))
                    continue;
                if (i == 0)
                {
                    pos = m.PositiveTrials;
                    neg = m.NegativeTrials;
                }
                cells.Add(new SpeakerComparisonSliceCell(
                    RunLabel: effectiveLabels[i],
                    Tpr: m.Tpr,
                    Frr: m.Frr,
                    Far: m.Far,
                    Eer: m.Eer,
                    FrrAtFar05: m.FrrAtFar05,
                    FrrAtFar10: m.FrrAtFar10,
                    TtvP50Ms: m.TtvP50Ms,
                    TtvP95Ms: m.TtvP95Ms,
                    FalseAcceptsPerHour: m.EventFalseAcceptsPerHour ?? m.FalseAcceptsPerHour,
                    MeanInferencesPerTrial: m.MeanInferencesPerTrial,
                    MeanInferenceMs: m.MeanInferenceMs,
                    SpeakerRtf: m.SpeakerRtf));
            }
            if (cells.Count > 0)
                rows.Add(new SpeakerComparisonSliceRow(sliceName, pos, neg, cells));
        }

        var trialMaps = loaded.Select(static x => x.Report.Trials.ToDictionary(static t => t.TrialId, StringComparer.Ordinal)).ToList();
        var diffs = new List<SpeakerComparisonTrialDiff>();
        foreach (SpeakerTrialResult baseTrial in baseline.Trials)
        {
            var verdicts = new Dictionary<string, string>(StringComparer.Ordinal);
            var scores = new Dictionary<string, float>(StringComparer.Ordinal);
            bool anyAccepted = false;
            bool anyRejected = false;
            for (int i = 0; i < loaded.Count; i++)
            {
                if (!trialMaps[i].TryGetValue(baseTrial.TrialId, out SpeakerTrialResult? tr))
                    continue;
                verdicts[effectiveLabels[i]] = $"{tr.Status}({tr.Reason})";
                scores[effectiveLabels[i]] = tr.FinalScore;
                if (tr.Accepted) anyAccepted = true;
                else anyRejected = true;
            }
            if (anyAccepted && anyRejected)
            {
                diffs.Add(new SpeakerComparisonTrialDiff(
                    baseTrial.TrialId,
                    baseTrial.Scenario,
                    baseTrial.SubScenario,
                    baseTrial.IsTargetOwner,
                    baseTrial.NegativeKind,
                    verdicts,
                    scores));
            }
        }

        List<SpeakerComparisonTrialDiff> topDiffs = diffs
            .OrderBy(static d => d.IsTargetOwner ? 1 : 0)
            .ThenBy(static d => d.Scenario, StringComparer.Ordinal)
            .ThenBy(static d => d.TrialId, StringComparer.Ordinal)
            .Take(60)
            .ToList();

        return new SpeakerComparisonReport(
            SchemaVersion: "2.0",
            GeneratedAtUtc: DateTimeOffset.UtcNow,
            DatasetName: baseline.DatasetName,
            DatasetManifestSha256: baseline.DatasetManifestSha256,
            Suite: baseline.Suite,
            StrictlyComparable: strictlyComparable,
            ComparabilityNotes: notes,
            Runs: headers,
            SliceRows: rows,
            NotableTrialDiffs: topDiffs,
            ConfigurationDiffs: configDiffs);
    }

    public static void WriteComparison(SpeakerComparisonReport comparison, SpeakerBenchmarkOptions options)
    {
        PrintConsoleComparison(comparison);

        if (!string.IsNullOrWhiteSpace(options.CompareOutputJsonPath))
        {
            EnsureParent(options.CompareOutputJsonPath);
            File.WriteAllText(options.CompareOutputJsonPath, JsonSerializer.Serialize(comparison, JsonOptions), Encoding.UTF8);
        }
        if (!string.IsNullOrWhiteSpace(options.CompareOutputCsvPath))
            WriteComparisonCsv(comparison, options.CompareOutputCsvPath);
        if (!string.IsNullOrWhiteSpace(options.CompareOutputMarkdownPath))
            WriteComparisonMarkdown(comparison, options.CompareOutputMarkdownPath);
    }

    private static void CheckDiff(List<string> diffs, string curLabel, string baseLabel, string field, string curVal, string baseVal)
    {
        if (!string.Equals(curVal, baseVal, StringComparison.OrdinalIgnoreCase))
            diffs.Add($"{field}: `{curLabel}`={curVal} vs `{baseLabel}`={baseVal}");
    }

    private static void WriteComparisonCsv(SpeakerComparisonReport comparison, string path)
    {
        EnsureParent(path);
        var sb = new StringBuilder(4096);
        sb.AppendLine("Slice,Pos,Neg,RunLabel,TPR,FRR,FAR,ScoreEER,ScoreFRR_at_FAR05,ScoreFRR_at_FAR10,TTV_P50_ms,TTV_P95_ms,EvFA_per_hour,InfPerTrial,InfMs,RTF");
        foreach (SpeakerComparisonSliceRow row in comparison.SliceRows)
        {
            foreach (SpeakerComparisonSliceCell c in row.Cells)
            {
                sb.Append(row.SliceName).Append(',')
                  .Append(row.PositiveTrials).Append(',')
                  .Append(row.NegativeTrials).Append(',')
                  .Append(c.RunLabel).Append(',')
                  .Append(c.Tpr.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                  .Append(c.Frr.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                  .Append(c.Far.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                  .Append(Opt(c.Eer, "F6")).Append(',')
                  .Append(Opt(c.FrrAtFar05, "F6")).Append(',')
                  .Append(Opt(c.FrrAtFar10, "F6")).Append(',')
                  .Append(Opt(c.TtvP50Ms, "F1")).Append(',')
                  .Append(Opt(c.TtvP95Ms, "F1")).Append(',')
                  .Append(Opt(c.FalseAcceptsPerHour, "F4")).Append(',')
                  .Append(c.MeanInferencesPerTrial.ToString("F3", CultureInfo.InvariantCulture)).Append(',')
                  .Append(c.MeanInferenceMs.ToString("F2", CultureInfo.InvariantCulture)).Append(',')
                  .AppendLine(c.SpeakerRtf.ToString("F4", CultureInfo.InvariantCulture));
            }
        }
        File.WriteAllText(path, sb.ToString(), Encoding.UTF8);
    }

    private static void WriteComparisonMarkdown(SpeakerComparisonReport comparison, string path)
    {
        EnsureParent(path);
        var sb = new StringBuilder(8192);
        sb.AppendLine("# VoiceBox Speaker Verification Cross-Branch / Cross-Model Comparison");
        sb.AppendLine();
        sb.AppendLine($"- **Dataset**: `{comparison.DatasetName}` (`{comparison.Suite}`, manifest SHA `{comparison.DatasetManifestSha256[..Math.Min(12, comparison.DatasetManifestSha256.Length)]}`)");
        sb.AppendLine($"- **Strictly Comparable**: `{(comparison.StrictlyComparable ? "YES" : "NO — see warnings")}`");
        foreach (string note in comparison.ComparabilityNotes)
            sb.AppendLine($"- **Warning**: {note}");
        sb.AppendLine();

        sb.AppendLine("## Compared Runs");
        sb.AppendLine();
        sb.AppendLine("| Label | Level | Branch | Commit | Algorithm | Provider | Win/Hop | Enroll | SpkDTD / LinAEC | Threshold / High |");
        sb.AppendLine("| --- | --- | --- | --- | --- | --- | --- | --- | --- | ---: |");
        foreach (SpeakerComparisonRunHeader h in comparison.Runs)
        {
            sb.AppendLine(
                $"| `{h.Label}` | `{h.EvalLevel}` | `{h.GitBranch}` | `{h.GitCommit}` | `{h.AlgorithmFamily}` | `{h.SpeakerProvider}` | " +
                $"{h.WindowSamples}/{h.HopSamples} | `{h.EnrollmentProtocol}` | {h.SpeakerConditionedDtdEnabled}/{h.LinearAecForSpeakerEnabled} | `{h.EffectiveThreshold:F3}` / `{h.EffectiveHighConfidenceThreshold:F3}` |");
        }
        sb.AppendLine();

        if (comparison.ConfigurationDiffs is { Count: > 0 })
        {
            sb.AppendLine("## Configuration Differences Across Compared Runs");
            sb.AppendLine();
            foreach (string diff in comparison.ConfigurationDiffs)
                sb.AppendLine($"- {diff}");
            sb.AppendLine();
        }

        sb.AppendLine("## Scenario Comparison (TPR / FAR / Score-EER / TTV P50 / EvFA/h)");
        sb.AppendLine();
        sb.Append("| Slice (Pos/Neg) |");
        foreach (SpeakerComparisonRunHeader h in comparison.Runs)
            sb.Append($" `{h.Label}` |");
        sb.AppendLine();
        sb.Append("| --- |");
        foreach (SpeakerComparisonRunHeader _ in comparison.Runs)
            sb.Append(" --- |");
        sb.AppendLine();

        foreach (SpeakerComparisonSliceRow row in comparison.SliceRows)
        {
            sb.Append($"| `{row.SliceName}` ({row.PositiveTrials}/{row.NegativeTrials}) |");
            var cellMap = row.Cells.ToDictionary(static c => c.RunLabel, StringComparer.Ordinal);
            foreach (SpeakerComparisonRunHeader h in comparison.Runs)
            {
                if (!cellMap.TryGetValue(h.Label, out SpeakerComparisonSliceCell? c))
                {
                    sb.Append(" - |");
                    continue;
                }
                string summary = row.PositiveTrials == 0
                    ? $"FAR={Pct(c.Far)}, EvFA/h={Opt(c.FalseAcceptsPerHour, "F2")}"
                    : $"TPR={Pct(c.Tpr)}, FAR={Pct(c.Far)}, ScEER={OptPct(c.Eer)}, TTV50={Opt(c.TtvP50Ms, "F0")}ms";
                sb.Append($" {summary} |");
            }
            sb.AppendLine();
        }
        sb.AppendLine();

        if (comparison.NotableTrialDiffs.Count > 0)
        {
            sb.AppendLine($"## Notable Verdict Flips (showing {comparison.NotableTrialDiffs.Count})");
            sb.AppendLine();
            sb.Append("| Trial | Scenario / Sub | Target |");
            foreach (SpeakerComparisonRunHeader h in comparison.Runs)
                sb.Append($" `{h.Label}` |");
            sb.AppendLine();
            sb.Append("| --- | --- | --- |");
            foreach (SpeakerComparisonRunHeader _ in comparison.Runs)
                sb.Append(" --- |");
            sb.AppendLine();

            foreach (SpeakerComparisonTrialDiff d in comparison.NotableTrialDiffs)
            {
                sb.Append($"| `{d.TrialId}` | `{d.Scenario}/{d.SubScenario}` | {(d.IsTargetOwner ? "Owner" : d.NegativeKind)} |");
                foreach (SpeakerComparisonRunHeader h in comparison.Runs)
                {
                    string v = d.VerdictsByRun.TryGetValue(h.Label, out string? ver) ? ver : "-";
                    string sc = d.ScoresByRun.TryGetValue(h.Label, out float score) && float.IsFinite(score) ? $" [{score:F2}]" : "";
                    sb.Append($" {v}{sc} |");
                }
                sb.AppendLine();
            }
        }

        File.WriteAllText(path, sb.ToString(), Encoding.UTF8);
    }

    private static void PrintConsoleComparison(SpeakerComparisonReport comparison)
    {
        Console.WriteLine();
        Console.WriteLine($"=== Cross-Run Comparison ({comparison.DatasetName} / {comparison.Suite}, strictlyComparable={comparison.StrictlyComparable}) ===");
        foreach (string note in comparison.ComparabilityNotes)
            Console.WriteLine($"  WARNING: {note}");
        Console.WriteLine($"{"Slice",-28} {"Run",-34} {"TPR",7} {"FAR",7} {"ScEER",7} {"TTV50",7} {"EvFA/h",7}");
        Console.WriteLine(new string('-', 102));
        foreach (SpeakerComparisonSliceRow row in comparison.SliceRows)
        {
            if (row.SliceName.StartsWith("CrossCut:", StringComparison.Ordinal))
                continue;
            foreach (SpeakerComparisonSliceCell c in row.Cells)
            {
                Console.WriteLine(
                    $"{row.SliceName,-28} {c.RunLabel,-34} {(row.PositiveTrials > 0 ? Pct(c.Tpr) : "-"),7} {(row.NegativeTrials > 0 ? Pct(c.Far) : "-"),7} " +
                    $"{OptPct(c.Eer),7} {Opt(c.TtvP50Ms, "F0"),7} {Opt(c.FalseAcceptsPerHour, "F2"),7}");
            }
        }
        Console.WriteLine();
    }

    private static Dictionary<string, SpeakerSliceMetrics> BuildSliceLookup(SpeakerBenchmarkReport report)
    {
        var map = new Dictionary<string, SpeakerSliceMetrics>(StringComparer.Ordinal)
        {
            [report.Overall.SliceName] = report.Overall,
        };
        if (report.OverallHumanImpostor is not null)
            map[report.OverallHumanImpostor.SliceName] = report.OverallHumanImpostor;
        foreach (SpeakerSliceMetrics s in report.ScenarioSlices)
            map[s.SliceName] = s;
        foreach (SpeakerSliceMetrics d in report.DetailedSlices)
            map[d.SliceName] = d;
        return map;
    }

    private static string Pct(double v) => (v * 100.0).ToString("F2", CultureInfo.InvariantCulture) + "%";

    private static string OptPct(double? v) => v.HasValue ? Pct(v.Value) : "-";

    private static string Opt(double? v, string fmt) => v.HasValue && double.IsFinite(v.Value) ? v.Value.ToString(fmt, CultureInfo.InvariantCulture) : "-";

    private static void EnsureParent(string path)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
    }
}
