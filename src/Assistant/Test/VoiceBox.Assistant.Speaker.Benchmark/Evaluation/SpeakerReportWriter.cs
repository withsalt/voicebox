using System.Globalization;
using System.Text;
using System.Text.Json;
using System.Text.Json.Serialization;
using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Evaluation;

internal static class SpeakerReportWriter
{
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        NumberHandling = JsonNumberHandling.AllowNamedFloatingPointLiterals,
    };

    public static void WriteAll(SpeakerBenchmarkReport report, SpeakerBenchmarkOptions options)
    {
        PrintConsoleSummary(report);

        if (!string.IsNullOrWhiteSpace(options.OutputJsonPath))
            WriteJson(report, options.OutputJsonPath);
        if (!string.IsNullOrWhiteSpace(options.OutputCsvPath))
            WriteTrialsCsv(report.Trials, options.OutputCsvPath);
        if (!string.IsNullOrWhiteSpace(options.OutputMarkdownPath))
            WriteMarkdown(report, options.OutputMarkdownPath);
    }

    public static void WriteJson(SpeakerBenchmarkReport report, string path)
    {
        EnsureParentDirectory(path);
        File.WriteAllText(path, JsonSerializer.Serialize(report, JsonOptions), Encoding.UTF8);
    }

    public static void WriteTrialsCsv(IReadOnlyList<SpeakerTrialResult> trials, string path)
    {
        EnsureParentDirectory(path);
        var sb = new StringBuilder(trials.Count * 160);
        sb.AppendLine(
            "TrialId,Scenario,SubScenario,Purpose,OwnerId,ClusterId,IsTargetOwner,NegativeKind,TrialCorpus,StrongUpstream," +
            "Status,Reason,Accepted,FinalScore,EarlyScore,Threshold,RawCosine,CompetitorScore,OrthoScore,LLR," +
            "ObservedWin,MatchedWin,RejectedWin,AmbiguousWin,HighConf,UsedPrior,UsedStrongKws," +
            "OnsetMs,ActiveSpeechMs,ExposedSec,TtvMs,TtvE2eMs,TtrMs,DtdInterrupt,Inferences,AvgInfMs,MaxInfMs,WallMs,Error,Tag");

        foreach (SpeakerTrialResult t in trials)
        {
            sb.Append(Csv(t.TrialId)).Append(',')
              .Append(Csv(t.Scenario)).Append(',')
              .Append(Csv(t.SubScenario)).Append(',')
              .Append(Csv(t.Purpose)).Append(',')
              .Append(Csv(t.OwnerId)).Append(',')
              .Append(Csv(t.ClusterId)).Append(',')
              .Append(t.IsTargetOwner ? "1" : "0").Append(',')
              .Append(Csv(t.NegativeKind)).Append(',')
              .Append(Csv(t.TrialCorpus)).Append(',')
              .Append(t.StrongUpstreamEvidence ? "1" : "0").Append(',')
              .Append(Csv(t.Status)).Append(',')
              .Append(Csv(t.Reason)).Append(',')
              .Append(t.Accepted ? "1" : "0").Append(',')
              .Append(FmtNum(t.FinalScore)).Append(',')
              .Append(FmtNum(t.EarlyScore)).Append(',')
              .Append(FmtNum(t.Threshold)).Append(',')
              .Append(FmtNum(t.RawCosineScore)).Append(',')
              .Append(FmtNum(t.CompetitorScore)).Append(',')
              .Append(FmtNum(t.OrthogonalOwnerScore)).Append(',')
              .Append(FmtNum(t.LogLikelihoodRatio)).Append(',')
              .Append(t.ObservedWindows).Append(',')
              .Append(t.MatchedWindows).Append(',')
              .Append(t.RejectedWindows).Append(',')
              .Append(t.AmbiguousWindows).Append(',')
              .Append(t.HighConfidenceMatch ? "1" : "0").Append(',')
              .Append(t.UsedRecentOwnerPrior ? "1" : "0").Append(',')
              .Append(t.UsedStrongUpstreamEvidence ? "1" : "0").Append(',')
              .Append(FmtNum(t.OracleSpeechOnsetMs, "F1")).Append(',')
              .Append(FmtNum(t.ActiveSpeechDurationMs, "F1")).Append(',')
              .Append(FmtNum(t.ExposedAudioSeconds, "F3")).Append(',')
              .Append(FmtOpt(t.TimeToVerifyMs, "F1")).Append(',')
              .Append(FmtOpt(t.TimeToVerifyEndToEndMs, "F1")).Append(',')
              .Append(FmtOpt(t.TimeToRejectMs, "F1")).Append(',')
              .Append(t.DtdTriggeredInterrupt ? "1" : "0").Append(',')
              .Append(t.InferencesCompleted).Append(',')
              .Append(FmtNum(t.AverageInferenceMs, "F2")).Append(',')
              .Append(FmtNum(t.MaxInferenceMs, "F2")).Append(',')
              .Append(FmtNum(t.TotalWallMs, "F1")).Append(',')
              .Append(Csv(t.Error)).Append(',')
              .AppendLine(Csv(t.Tag));
        }

        File.WriteAllText(path, sb.ToString(), Encoding.UTF8);
    }

    public static void WriteMarkdown(SpeakerBenchmarkReport report, string path)
    {
        EnsureParentDirectory(path);
        var sb = new StringBuilder(8192);
        SpeakerAuthMetadata a = report.Algorithm;
        sb.AppendLine($"# Speaker Verification Benchmark Report — `{report.RunLabel}`");
        sb.AppendLine();
        sb.AppendLine("## Run Metadata");
        sb.AppendLine();
        sb.AppendLine("| Field | Value |");
        sb.AppendLine("| --- | --- |");
        sb.AppendLine($"| Dataset | `{report.DatasetName}` (`{report.Suite}`, manifest SHA `{report.DatasetManifestSha256[..12]}`) |");
        sb.AppendLine($"| Git | `{report.GitBranch}` @ `{report.GitCommit}` (dirty={report.GitWorktreeDirty}) |");
        sb.AppendLine($"| Algorithm / Scale | `{a.AlgorithmFamily}` (`{a.ScoreScale}`) |");
        sb.AppendLine($"| Provider / Model | `{a.SpeakerProvider}` / `{a.ModelId}` ({a.EmbeddingSize}d, {a.WindowSamples}/{a.HopSamples} samples) |");
        sb.AppendLine($"| Thresholds | normal=`{a.EffectiveThreshold:F3}`, high=`{a.EffectiveHighConfidenceThreshold:F3}`, margin=`{a.IndeterminateScoreMargin:F3}` |");
        sb.AppendLine($"| Execution / DTD | EP=`{a.ExecutionProvider}`, SpeakerCondDTD={a.SpeakerConditionedDtdEnabled}, LinearAecForSpeaker={a.LinearAecForSpeakerEnabled} |");
        sb.AppendLine($"| Cohort | `{a.CohortPath ?? "none"}` ({(a.CohortSha256 is { Length: >= 12 } s ? s[..12] : "n/a")}) |");
        sb.AppendLine($"| Scale / Runtime | owners={report.EnrolledOwnerCount}, trials={report.Overall.TotalTrials}, wall={report.TotalWallSeconds:F1}s |");
        sb.AppendLine();

        sb.AppendLine("## Scenario Summary");
        sb.AppendLine();
        AppendSliceTable(sb, [report.Overall, .. report.ScenarioSlices]);

        sb.AppendLine();
        sb.AppendLine("## Detailed Sub-Scenarios & Diagnostic Cross-Cuts");
        sb.AppendLine();
        AppendSliceTable(sb, report.DetailedSlices);

        File.WriteAllText(path, sb.ToString(), Encoding.UTF8);
    }

    public static void PrintConsoleSummary(SpeakerBenchmarkReport report)
    {
        SpeakerAuthMetadata a = report.Algorithm;
        Console.WriteLine();
        Console.WriteLine($"=== Speaker Benchmark Summary: {report.RunLabel} ({a.AlgorithmFamily} / {a.SpeakerProvider} / th={a.EffectiveThreshold:F3}) ===");
        Console.WriteLine(
            $"{"Scenario",-28} {"Pos/Neg",9} {"TPR",7} {"FAR",7} {"EER",7} {"FRR@1%",7} {"minDCF",7} {"TTV50",7} {"TTV95",7} {"FA/h",7} {"InfMs",6}");
        Console.WriteLine(new string('-', 114));

        foreach (SpeakerSliceMetrics m in new[] { report.Overall }.Concat(report.ScenarioSlices))
        {
            Console.WriteLine(
                $"{m.SliceName,-28} {$"{m.PositiveTrials}/{m.NegativeTrials}",9} {FmtPct(m.Tpr),7} {FmtPct(m.Far),7} " +
                $"{FmtOptPct(m.Eer),7} {FmtOptPct(m.FrrAtFar10),7} {FmtOpt(m.MinDcf, "F3"),7} {FmtOpt(m.TtvP50Ms, "F0"),7} " +
                $"{FmtOpt(m.TtvP95Ms, "F0"),7} {FmtOpt(m.FalseAcceptsPerHour, "F2"),7} {m.MeanInferenceMs,6:F1}");
        }
        Console.WriteLine();
    }

    private static void AppendSliceTable(StringBuilder sb, IReadOnlyList<SpeakerSliceMetrics> slices)
    {
        sb.AppendLine("| Slice | Pos/Neg | TPR (95% CI) | FAR (95% CI) | EER | Early EER | FRR@FAR=1% | minDCF (optTh) | TTV P50/P95 ms | <=600ms | FA/h (95% upper) | Joint DTD+Spk FAR | Inf/trial | Inf ms | RTF |");
        sb.AppendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        foreach (SpeakerSliceMetrics m in slices)
        {
            string tprCell = m.PositiveTrials > 0 ? $"{FmtPct(m.Tpr)} ({FmtPct(m.TprWilsonLow)}–{FmtPct(m.TprWilsonHigh)})" : "-";
            string farCell = m.NegativeTrials > 0 ? $"{FmtPct(m.Far)} ({FmtPct(m.FarWilsonLow)}–{FmtPct(m.FarWilsonHigh)})" : "-";
            string dcfCell = m.MinDcf.HasValue ? $"{m.MinDcf.Value:F3} ({m.OptimalThresholdAtMinDcf:F2})" : "-";
            string ttvCell = m.PositiveTrials > 0 ? $"{FmtOpt(m.TtvP50Ms, "F0")}/{FmtOpt(m.TtvP95Ms, "F0")}" : "-";
            string faHourCell = m.FalseAcceptsPerHour.HasValue ? $"{m.FalseAcceptsPerHour.Value:F2} (≤{m.FalseAcceptsPerHourPoisson95Upper:F2})" : "-";
            sb.AppendLine(
                $"| `{m.SliceName}` | {m.PositiveTrials}/{m.NegativeTrials} | {tprCell} | {farCell} | {FmtOptPct(m.Eer)} | {FmtOptPct(m.EarlyEer)} | " +
                $"{FmtOptPct(m.FrrAtFar10)} | {dcfCell} | {ttvCell} | {(m.PositiveTrials > 0 ? FmtPct(m.EarlyAccept600MsRate) : "-")} | {faHourCell} | " +
                $"{FmtOptPct(m.JointDtdSpeakerFar)} | {m.MeanInferencesPerTrial:F2} | {m.MeanInferenceMs:F1} | {m.SpeakerRtf:F3} |");
        }
    }

    private static string FmtPct(double v) => (v * 100.0).ToString("F2", CultureInfo.InvariantCulture) + "%";

    private static string FmtOptPct(double? v) => v.HasValue ? FmtPct(v.Value) : "-";

    private static string FmtNum(double v, string fmt = "F4") => double.IsFinite(v) ? v.ToString(fmt, CultureInfo.InvariantCulture) : string.Empty;

    private static string FmtOpt(double? v, string fmt) => v.HasValue && double.IsFinite(v.Value) ? v.Value.ToString(fmt, CultureInfo.InvariantCulture) : "-";

    private static string Csv(string? value)
    {
        if (string.IsNullOrEmpty(value))
            return string.Empty;
        if (!value.Contains(',') && !value.Contains('"') && !value.Contains('\n') && !value.Contains('\r'))
            return value;
        return $"\"{value.Replace("\"", "\"\"")}\"";
    }

    private static void EnsureParentDirectory(string path)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
    }
}
