using System.Diagnostics;
using System.Security.Cryptography;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Speaker.Benchmark.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal static class SpeakerAuthMetadataInspector
{
    public static float ReadRawCosineScore(in SpeakerVerificationResult result) => result.RawCosineScore;

    public static SpeakerAuthMetadata Inspect(
        IStreamingSpeakerService speaker,
        SpeakerDecisionPolicy policy,
        SpeakerBenchmarkOptions options,
        bool speakerConditionedDtdActive,
        bool realVadEnabled = false,
        bool realKwsEnabled = false)
    {
        string algorithmFamily = "as-norm";
        string scoreScale = "z-score";
        string? cohortPath = !string.IsNullOrWhiteSpace(options.CohortPath) ? options.CohortPath : speaker.CohortPath;
        string? cohortSha256 = !string.IsNullOrWhiteSpace(cohortPath) && File.Exists(cohortPath) ? ComputeFileSha256(cohortPath) : null;
        string enrollProto = options.StrictProductionEnrollment
            ? (options.AllowEnrollmentFallback ? "production-strict-with-fallback" : "production-strict")
            : "lenient-legacy";

        return new SpeakerAuthMetadata(
            AlgorithmFamily: algorithmFamily,
            ScoreScale: scoreScale,
            SpeakerProvider: options.SpeakerProvider.ToLowerInvariant(),
            ModelId: speaker.ModelId ?? speaker.GetType().Name,
            ModelDigest: speaker.ModelDigest ?? "unknown",
            EmbeddingDimension: speaker.EmbeddingDimension,
            SampleRate: speaker.SampleRate,
            WindowSamples: speaker.StreamingWindowSamples,
            HopSamples: speaker.StreamingHopSamples,
            EffectiveThreshold: policy.Confirmation.Threshold,
            EffectiveHighConfidenceThreshold: policy.Confirmation.HighConfidenceThreshold,
            IndeterminateScoreMargin: policy.Confirmation.IndeterminateScoreMargin,
            CohortPath: cohortPath,
            CohortSha256: cohortSha256,
            ExecutionProvider: options.ExecutionProvider.ToString(),
            SpeakerConditionedDtdEnabled: speakerConditionedDtdActive,
            LinearAecForSpeakerEnabled: options.EnableLinearAecForSpeaker,
            EvalLevel: options.EvalLevel.ToString(),
            EnrollmentProtocol: enrollProto,
            InferenceTimeoutMs: options.EvalLevel == SpeakerEvaluationLevel.EndToEnd ? options.InferenceTimeoutMs : 20_000,
            RealVadEnabled: realVadEnabled,
            RealKwsEnabled: realKwsEnabled,
            RecentOwnerPriorEnabled: !options.DisableRecentOwnerPrior,
            SessionOwnerAdaptationEnabled: !options.DisableSessionOwnerAdaptation);
    }

    public static string ComputeFileSha256(string path)
    {
        using FileStream stream = File.OpenRead(path);
        byte[] hash = SHA256.HashData(stream);
        return Convert.ToHexString(hash).ToLowerInvariant();
    }

    public static (string Branch, string Commit, bool Dirty) GetGitInfo(string workingDirectory)
    {
        string branch = RunGit(workingDirectory, "rev-parse --abbrev-ref HEAD") ?? "unknown";
        string commit = RunGit(workingDirectory, "rev-parse --short=12 HEAD") ?? "unknown";
        string status = RunGit(workingDirectory, "status --porcelain") ?? string.Empty;
        return (branch, commit, !string.IsNullOrWhiteSpace(status));
    }

    private static string? RunGit(string workingDirectory, string arguments)
    {
        try
        {
            var psi = new ProcessStartInfo
            {
                FileName = "git",
                Arguments = arguments,
                WorkingDirectory = workingDirectory,
                RedirectStandardOutput = true,
                RedirectStandardError = true,
                UseShellExecute = false,
                CreateNoWindow = true,
            };
            using Process? process = Process.Start(psi);
            if (process is null)
                return null;
            string stdout = process.StandardOutput.ReadToEnd();
            if (!process.WaitForExit(3000) || process.ExitCode != 0)
                return null;
            return stdout.Trim();
        }
        catch
        {
            return null;
        }
    }
}
