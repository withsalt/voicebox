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

    public static void WriteSweepAll(SpeakerThresholdSweepReport report, SpeakerBenchmarkOptions options)
    {
        PrintSweepSummary(report);
        if (!string.IsNullOrWhiteSpace(options.SweepOutputJsonPath))
        {
            EnsureParentDirectory(options.SweepOutputJsonPath);
            File.WriteAllText(options.SweepOutputJsonPath, JsonSerializer.Serialize(report, JsonOptions), Encoding.UTF8);
        }
        if (!string.IsNullOrWhiteSpace(options.SweepOutputCsvPath))
            WriteSweepCsv(report, options.SweepOutputCsvPath);
        if (!string.IsNullOrWhiteSpace(options.SweepOutputMarkdownPath))
            WriteSweepMarkdown(report, options.SweepOutputMarkdownPath);
    }

    public static void WriteJson(SpeakerBenchmarkReport report, string path)
    {
        EnsureParentDirectory(path);
        File.WriteAllText(path, JsonSerializer.Serialize(report, JsonOptions), Encoding.UTF8);
    }

    public static void WriteTrialsCsv(IReadOnlyList<SpeakerTrialResult> trials, string path)
    {
        EnsureParentDirectory(path);
        var sb = new StringBuilder(trials.Count * 192);
        sb.AppendLine(
            "TrialId,Split,Scenario,SubScenario,Purpose,OwnerId,ClusterId,PairedGroupId,IsTargetOwner,NegativeKind,TrialCorpus,StrongUpstream," +
            "Status,Reason,Accepted,GatedAccepted,UpstreamDetected,WarmupTurn1Matched,FalseAcceptEvents,FinalScore,EarlyScore,Threshold,RawCosine,CompetitorScore,OrthoScore,LLR," +
            "ObservedWin,MatchedWin,RejectedWin,AmbiguousWin,HighConf,UsedPrior,UsedStrongKws," +
            "SourceDurMs,OnsetMs,ActiveSpeechMs,ExposedSec,TtvMs,TtvE2eMs,TtrMs,DtdInterrupt,Inferences,AvgInfMs,MaxInfMs,WallMs,Error,Tag");

        foreach (SpeakerTrialResult t in trials)
        {
            sb.Append(Csv(t.TrialId)).Append(',')
              .Append(Csv(t.Split)).Append(',')
              .Append(Csv(t.Scenario)).Append(',')
              .Append(Csv(t.SubScenario)).Append(',')
              .Append(Csv(t.Purpose)).Append(',')
              .Append(Csv(t.OwnerId)).Append(',')
              .Append(Csv(t.ClusterId)).Append(',')
              .Append(Csv(t.PairedGroupId)).Append(',')
              .Append(t.IsTargetOwner ? "1" : "0").Append(',')
              .Append(Csv(t.NegativeKind)).Append(',')
              .Append(Csv(t.TrialCorpus)).Append(',')
              .Append(t.StrongUpstreamEvidence ? "1" : "0").Append(',')
              .Append(Csv(t.Status)).Append(',')
              .Append(Csv(t.Reason)).Append(',')
              .Append(t.Accepted ? "1" : "0").Append(',')
              .Append(t.GatedAccepted ? "1" : "0").Append(',')
              .Append(t.UpstreamDetected.HasValue ? (t.UpstreamDetected.Value ? "1" : "0") : "").Append(',')
              .Append(t.WarmupTurn1Matched.HasValue ? (t.WarmupTurn1Matched.Value ? "1" : "0") : "").Append(',')
              .Append(t.FalseAcceptEventCount).Append(',')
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
              .Append(FmtNum(t.SourceDurationMs, "F1")).Append(',')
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
        var sb = new StringBuilder(12288);
        SpeakerAuthMetadata a = report.Algorithm;
        sb.AppendLine($"# Speaker Verification Benchmark Report — `{report.RunLabel}`");
        sb.AppendLine();
        sb.AppendLine("## Run Metadata");
        sb.AppendLine();
        sb.AppendLine("| Field | Value |");
        sb.AppendLine("| --- | --- |");
        sb.AppendLine($"| Dataset | `{report.DatasetName}` (`{report.Suite}`, manifest SHA `{report.DatasetManifestSha256[..12]}`) |");
        sb.AppendLine($"| Evaluation Level | `{a.EvalLevel}` (RealVAD={a.RealVadEnabled}, RealKWS={a.RealKwsEnabled}, Timeout={a.InferenceTimeoutMs}ms) |");
        sb.AppendLine($"| Git | `{report.GitBranch}` @ `{report.GitCommit}` (dirty={report.GitWorktreeDirty}) |");
        sb.AppendLine($"| Algorithm / Scale | `{a.AlgorithmFamily}` (`{a.ScoreScale}`) |");
        sb.AppendLine($"| Provider / Model | `{a.SpeakerProvider}` / `{a.ModelId}` ({a.EmbeddingDimension}d, {a.WindowSamples}/{a.HopSamples} samples) |");
        sb.AppendLine($"| Thresholds | normal=`{a.EffectiveThreshold:F3}`, high=`{a.EffectiveHighConfidenceThreshold:F3}`, margin=`{a.IndeterminateScoreMargin:F3}` |");
        sb.AppendLine($"| Policy Switches | Prior={a.RecentOwnerPriorEnabled}, SessionAdapt={a.SessionOwnerAdaptationEnabled}, SpkDTD={a.SpeakerConditionedDtdEnabled}, LinearAEC={a.LinearAecForSpeakerEnabled} |");
        sb.AppendLine($"| Cohort | `{a.CohortPath ?? "none"}` ({(a.CohortSha256 is { Length: >= 12 } s ? s[..12] : "n/a")}) |");
        if (report.EnrollmentAudit is { } ea)
            sb.AppendLine($"| Enrollment Audit | `{ea.Protocol}` (minAgree={ea.MinSegmentAgreement:F2}, minClean={ea.MinCleanSegmentsRetained}): strict={ea.StrictPassedOwners}/{ea.TotalOwners}, fallback={ea.FallbackUsedOwners}, failed={ea.FailedOwners} |");
        sb.AppendLine($"| Scale / Runtime | owners={report.EnrolledOwnerCount}, trials={report.Overall.TotalTrials}, errors={report.Overall.ErrorCount}, wall={report.TotalWallSeconds:F1}s |");
        sb.AppendLine();
        sb.AppendLine("> **Metric Note**: `Score-EER`, `Score-FRR@1%`, and `minDCF` are **conditional score-ranking diagnostics** computed strictly over valid-scored trials (`ObservedWindows > 0`, excluding `Unavailable`/`Error`); use `--mode sweep` for exact policy-verified threshold operating points.");
        sb.AppendLine();

        sb.AppendLine("## Scenario Summary");
        sb.AppendLine();
        var topSlices = new List<SpeakerSliceMetrics> { report.Overall };
        if (report.OverallHumanImpostor is not null)
            topSlices.Add(report.OverallHumanImpostor);
        topSlices.AddRange(report.ScenarioSlices);
        AppendSliceTable(sb, topSlices);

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
        Console.WriteLine($"=== Speaker Benchmark Summary: {report.RunLabel} ({a.EvalLevel} / {a.AlgorithmFamily} / {a.SpeakerProvider} / th={a.EffectiveThreshold:F3}) ===");
        Console.WriteLine(
            $"{"Scenario",-28} {"Pos/Neg",9} {"TPR",7} {"FAR",7} {"GatedT",7} {"MacroT",7} {"Unav",5} {"Insuf",5} {"Cov%",6} {"ScEER",7} {"TTV50",7} {"EvFA/h",7}");
        Console.WriteLine(new string('-', 120));

        IEnumerable<SpeakerSliceMetrics> rows = report.OverallHumanImpostor is not null
            ? new[] { report.Overall, report.OverallHumanImpostor }.Concat(report.ScenarioSlices)
            : new[] { report.Overall }.Concat(report.ScenarioSlices);

        foreach (SpeakerSliceMetrics m in rows)
        {
            Console.WriteLine(
                $"{m.SliceName,-28} {$"{m.PositiveTrials}/{m.NegativeTrials}",9} {FmtPct(m.Tpr),7} {FmtPct(m.Far),7} " +
                $"{FmtOptPct(m.GatedTpr),7} {FmtOptPct(m.MacroOwnerTpr),7} {m.UnavailableCount,5} {m.InsufficientEvidenceCount,5} " +
                $"{FmtPct(m.ValidScoreCoverage),6} {FmtOptPct(m.Eer),7} {FmtOpt(m.TtvP50Ms, "F0"),7} {FmtOpt(m.EventFalseAcceptsPerHour, "F2"),7}");
        }
        Console.WriteLine();
    }

    private static void PrintSweepSummary(SpeakerThresholdSweepReport report)
    {
        Console.WriteLine();
        Console.WriteLine($"=== Policy-Verified Threshold Sweep: {report.RunLabel} ({report.Suite}, {report.BaseAlgorithm.AlgorithmFamily}/{report.BaseAlgorithm.SpeakerProvider}) ===");
        Console.WriteLine($"{"Threshold",10} {"HighTh",8} {"TPR",8} {"MacroTPR",9} {"HumanFAR",9} {"EchoEvFA/h",11} {"Unavail",8} {"Insuff",7} {"TTV50ms",8}");
        Console.WriteLine(new string('-', 86));
        foreach (SpeakerThresholdSweepPoint p in report.Points)
        {
            SpeakerSliceMetrics? echo = p.ScenarioSlices.FirstOrDefault(static s => s.SliceName == nameof(SpeakerScenarioCategory.BargeInPureEcho));
            Console.WriteLine(
                $"{p.Threshold,10:F3} {p.HighConfidenceThreshold,8:F3} {FmtPct(p.Overall.Tpr),8} {FmtOptPct(p.Overall.MacroOwnerTpr),9} " +
                $"{FmtPct(p.OverallHumanImpostor.Far),9} {FmtOpt(echo?.EventFalseAcceptsPerHour, "F2"),11} {p.Overall.UnavailableCount,8} " +
                $"{p.Overall.InsufficientEvidenceCount,7} {FmtOpt(p.Overall.TtvP50Ms, "F0"),8}");
        }
        Console.WriteLine();
    }

    private static void WriteSweepCsv(SpeakerThresholdSweepReport report, string path)
    {
        EnsureParentDirectory(path);
        var sb = new StringBuilder(2048);
        sb.AppendLine("Threshold,HighThreshold,Slice,Pos,Neg,TPR,FRR,FAR,GatedTPR,MacroOwnerTPR,MacroOwnerFAR,Unavailable,Insufficient,EventFA_per_hour,TTV_P50_ms,WallSec");
        foreach (SpeakerThresholdSweepPoint p in report.Points)
        {
            foreach (SpeakerSliceMetrics s in new[] { p.Overall, p.OverallHumanImpostor }.Concat(p.ScenarioSlices))
            {
                sb.Append(p.Threshold.ToString("F4", CultureInfo.InvariantCulture)).Append(',')
                  .Append(p.HighConfidenceThreshold.ToString("F4", CultureInfo.InvariantCulture)).Append(',')
                  .Append(s.SliceName).Append(',')
                  .Append(s.PositiveTrials).Append(',')
                  .Append(s.NegativeTrials).Append(',')
                  .Append(s.Tpr.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                  .Append(s.Frr.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                  .Append(s.Far.ToString("F6", CultureInfo.InvariantCulture)).Append(',')
                  .Append(FmtOpt(s.GatedTpr, "F6")).Append(',')
                  .Append(FmtOpt(s.MacroOwnerTpr, "F6")).Append(',')
                  .Append(FmtOpt(s.MacroOwnerFar, "F6")).Append(',')
                  .Append(s.UnavailableCount).Append(',')
                  .Append(s.InsufficientEvidenceCount).Append(',')
                  .Append(FmtOpt(s.EventFalseAcceptsPerHour, "F4")).Append(',')
                  .Append(FmtOpt(s.TtvP50Ms, "F1")).Append(',')
                  .AppendLine(p.WallSeconds.ToString("F2", CultureInfo.InvariantCulture));
            }
        }
        File.WriteAllText(path, sb.ToString(), Encoding.UTF8);
    }

    private static void WriteSweepMarkdown(SpeakerThresholdSweepReport report, string path)
    {
        EnsureParentDirectory(path);
        var sb = new StringBuilder(4096);
        sb.AppendLine($"# Policy-Verified Threshold Sweep — `{report.RunLabel}`");
        sb.AppendLine();
        sb.AppendLine($"- **Dataset**: `{report.DatasetName}` (`{report.Suite}`, manifest SHA `{report.DatasetManifestSha256[..12]}`)");
        sb.AppendLine($"- **Algorithm / Provider**: `{report.BaseAlgorithm.AlgorithmFamily}` / `{report.BaseAlgorithm.SpeakerProvider}` (`{report.BaseAlgorithm.EvalLevel}`)");
        sb.AppendLine($"- **Enrollment Audit**: `{report.EnrollmentAudit.Protocol}` (strict={report.EnrollmentAudit.StrictPassedOwners}/{report.EnrollmentAudit.TotalOwners}, fallback={report.EnrollmentAudit.FallbackUsedOwners}, failed={report.EnrollmentAudit.FailedOwners})");
        sb.AppendLine();
        sb.AppendLine("| Threshold | High Th | Overall TPR | Macro TPR | Human FAR | PureEcho EvFA/h (≤95% up) | S1 TPR/FAR | S2 TPR/FAR | S4 Gated TPR/FAR | S6 TPR/FAR | Unavail | Insuff | TTV P50 ms |");
        sb.AppendLine("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        foreach (SpeakerThresholdSweepPoint p in report.Points)
        {
            SpeakerSliceMetrics? s1 = p.ScenarioSlices.FirstOrDefault(static s => s.SliceName == nameof(SpeakerScenarioCategory.SingleTalkCore));
            SpeakerSliceMetrics? s2 = p.ScenarioSlices.FirstOrDefault(static s => s.SliceName == nameof(SpeakerScenarioCategory.SingleTalkShort));
            SpeakerSliceMetrics? s4 = p.ScenarioSlices.FirstOrDefault(static s => s.SliceName == nameof(SpeakerScenarioCategory.BargeInDoubleTalk));
            SpeakerSliceMetrics? s5 = p.ScenarioSlices.FirstOrDefault(static s => s.SliceName == nameof(SpeakerScenarioCategory.BargeInPureEcho));
            SpeakerSliceMetrics? s6 = p.ScenarioSlices.FirstOrDefault(static s => s.SliceName == nameof(SpeakerScenarioCategory.WakeupSameWord));
            string echoCell = s5?.EventFalseAcceptsPerHour is not null ? $"{s5.EventFalseAcceptsPerHour.Value:F2} (≤{s5.EventFalseAcceptsPerHourPoisson95Upper:F2})" : "-";
            sb.AppendLine(
                $"| `{p.Threshold:F3}` | `{p.HighConfidenceThreshold:F3}` | {FmtPct(p.Overall.Tpr)} | {FmtOptPct(p.Overall.MacroOwnerTpr)} | {FmtPct(p.OverallHumanImpostor.Far)} | {echoCell} | " +
                $"{(s1 is not null ? $"{FmtPct(s1.Tpr)}/{FmtPct(s1.Far)}" : "-")} | {(s2 is not null ? $"{FmtPct(s2.Tpr)}/{FmtPct(s2.Far)}" : "-")} | " +
                $"{(s4 is not null ? $"{FmtOptPct(s4.GatedTpr)}/{FmtOptPct(s4.GatedFar)}" : "-")} | {(s6 is not null ? $"{FmtPct(s6.Tpr)}/{FmtPct(s6.Far)}" : "-")} | " +
                $"{p.Overall.UnavailableCount} | {p.Overall.InsufficientEvidenceCount} | {FmtOpt(p.Overall.TtvP50Ms, "F0")} |");
        }
        File.WriteAllText(path, sb.ToString(), Encoding.UTF8);
    }

    private static void AppendSliceTable(StringBuilder sb, IReadOnlyList<SpeakerSliceMetrics> slices)
    {
        sb.AppendLine("| Slice | Pos/Neg | TPR (Cluster 95% CI) | FAR (Cluster 95% CI) | Gated TPR/FAR | Macro TPR/FAR | Unavail / Insuff | ValidCov | Score-EER | Score-FRR@1% | TTV P50/P95 ms | EvFA/h (≤95% up) | Inf/trial | Inf ms |");
        sb.AppendLine("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |");
        foreach (SpeakerSliceMetrics m in slices)
        {
            string tprCi = m.TprClusterBootstrapLow.HasValue ? $"{FmtPct(m.TprClusterBootstrapLow.Value)}–{FmtPct(m.TprClusterBootstrapHigh!.Value)}" : $"{FmtPct(m.TprWilsonLow)}–{FmtPct(m.TprWilsonHigh)}";
            string farCi = m.FarClusterBootstrapLow.HasValue ? $"{FmtPct(m.FarClusterBootstrapLow.Value)}–{FmtPct(m.FarClusterBootstrapHigh!.Value)}" : $"{FmtPct(m.FarWilsonLow)}–{FmtPct(m.FarWilsonHigh)}";
            string tprCell = m.PositiveTrials > 0 ? $"{FmtPct(m.Tpr)} ({tprCi})" : "-";
            string farCell = m.NegativeTrials > 0 ? $"{FmtPct(m.Far)} ({farCi})" : "-";
            string gatedCell = $"{FmtOptPct(m.GatedTpr)}/{FmtOptPct(m.GatedFar)}";
            string macroCell = $"{FmtOptPct(m.MacroOwnerTpr)}/{FmtOptPct(m.MacroOwnerFar)}";
            string ttvCell = m.PositiveTrials > 0 ? $"{FmtOpt(m.TtvP50Ms, "F0")}/{FmtOpt(m.TtvP95Ms, "F0")}" : "-";
            string faHourCell = m.EventFalseAcceptsPerHour.HasValue ? $"{m.EventFalseAcceptsPerHour.Value:F2} (≤{m.EventFalseAcceptsPerHourPoisson95Upper:F2})" : "-";
            sb.AppendLine(
                $"| `{m.SliceName}` | {m.PositiveTrials}/{m.NegativeTrials} | {tprCell} | {farCell} | {gatedCell} | {macroCell} | " +
                $"{m.UnavailableCount}/{m.InsufficientEvidenceCount} | {FmtPct(m.ValidScoreCoverage)} | {FmtOptPct(m.Eer)} | {FmtOptPct(m.FrrAtFar10)} | " +
                $"{ttvCell} | {faHourCell} | {m.MeanInferencesPerTrial:F2} | {m.MeanInferenceMs:F1} |");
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
