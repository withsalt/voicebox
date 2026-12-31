using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Dataset;
using VoiceBox.Assistant.Speaker.Benchmark.Harness;
using VoiceBox.Assistant.Speaker.Benchmark.Models;
using VoiceBox.Core;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Speaker.Benchmark.Evaluation;

internal static class SpeakerBenchmarkSelfTests
{
    private const int SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;

    public static async Task<int> RunAllAsync(SpeakerBenchmarkOptions options, CancellationToken cancellationToken = default)
    {
        Console.WriteLine("[SelfTest] Running speaker benchmark v2 self-tests...");
        TestDeterministicHash();
        TestAcousticSynthesizerLevelsAndPureEchoDuration();
        TestMetricsCalculatorAndConditionalRoc();
        await TestEndToEndVerifierAndOrderInvarianceAsync(options, cancellationToken).ConfigureAwait(false);
        Console.WriteLine("[SelfTest] All speaker benchmark self-tests PASSED.");
        return 0;
    }

    private static void TestDeterministicHash()
    {
        int b1 = DeterministicHash.StableBucket("test_item_alpha", 20);
        int b2 = DeterministicHash.StableBucket("test_item_alpha", 20);
        if (b1 != b2 || b1 is < 0 or >= 20)
            throw new InvalidOperationException($"DeterministicHash instability: {b1} vs {b2}.");

        var buckets = new int[20];
        for (int i = 0; i < 2000; i++)
            buckets[DeterministicHash.StableBucket($"item_{i}", 20)]++;
        if (buckets.Min() < 40 || buckets.Max() > 160)
            throw new InvalidOperationException($"DeterministicHash distribution skewed: min={buckets.Min()}, max={buckets.Max()}.");
        Console.WriteLine("  [PASS] DeterministicHash stability & bucket distribution");
    }

    private static void TestAcousticSynthesizerLevelsAndPureEchoDuration()
    {
        float[] speech = GenerateHarmonicVoice(SampleRate * 2, f0Hz: 135.0, seed: 1);
        float[] noise = GenerateWhiteNoise(SampleRate * 3, seed: 2);
        float[] farEnd = GenerateHarmonicVoice(SampleRate * 4, f0Hz: 210.0, seed: 3);

        var trial = new SpeakerTrialCase(
            "SELF-1", "smoke", SpeakerScenarioCategory.NoisyReverb, "self_snr10", "SingleTalk",
            "owner1", "cluster1", true, "none", "self:owner1", "M", "self",
            null, null, null, null, null, null, null, null, null, "white",
            false, false, false, SignalToNoiseRatioDb: 10.0, SignalToEchoRatioDb: 99.0,
            EchoDelayMs: 0, ClockDriftPpm: 0, NearEndOnsetMs: 200, WarmupDurationMs: 0,
            StrongUpstreamEvidence: false, SourceDurationSeconds: 2.0);

        SynthesizedSpeakerScene scene = AcousticSceneSynthesizer.Synthesize(trial, speech, null, null, null, null, null, null, null, noise);
        double nearActive = OracleSpeechActivity.ActiveSpeechLevel(scene.NearTrack, SampleRate);
        if (Math.Abs(nearActive - AcousticSceneSynthesizer.NearEndActiveSpeechLevel) > 0.01)
            throw new InvalidOperationException($"Near-end active level anchor drifted: {nearActive:F4}.");

        double noiseRms = OracleSpeechActivity.ComputeRms(scene.Microphone.AsSpan(0, SampleRate * 150 / 1000));
        double measuredSnrDb = 20.0 * Math.Log10(nearActive / Math.Max(1e-9, noiseRms));
        if (Math.Abs(measuredSnrDb - 10.0) > 1.8)
            throw new InvalidOperationException($"Measured SNR {measuredSnrDb:F2} dB diverged from target 10.0 dB.");

        // Verify pure-echo honors SourceDurationSeconds (18.0s -> 16.0s post-warmup exposure, NOT truncated to 3.0s!).
        var echoTrial = trial with
        {
            Scenario = SpeakerScenarioCategory.BargeInPureEcho,
            Purpose = "BargeInCommand",
            IsTargetOwner = false,
            SignalToEchoRatioDb = 0.0,
            SignalToNoiseRatioDb = 99.0,
            EchoDelayMs = 30,
            NearEndOnsetMs = 0,
            WarmupDurationMs = 2000,
            SourceDurationSeconds = 18.0,
        };
        SynthesizedSpeakerScene echoScene = AcousticSceneSynthesizer.Synthesize(echoTrial, null, null, farEnd, null, null, null, null, null, null);
        double actualExposureSec = (echoScene.CandidateEndSampleExclusive - echoScene.CandidateStartSample) / (double)SampleRate;
        if (Math.Abs(actualExposureSec - 16.0) > 0.1)
            throw new InvalidOperationException($"Pure-echo exposure mismatch: expected 16.0s, got {actualExposureSec:F2}s.");

        Console.WriteLine($"  [PASS] AcousticSceneSynthesizer SNR ({measuredSnrDb:F2} dB) & pure-echo exposure ({actualExposureSec:F1}s)");
    }

    private static void TestMetricsCalculatorAndConditionalRoc()
    {
        var results = new List<SpeakerTrialResult>
        {
            MakeSyntheticResult("T1", isTarget: true, accepted: true, score: 4.0f, ttvMs: 380, obs: 2),
            MakeSyntheticResult("T2", isTarget: true, accepted: true, score: 3.5f, ttvMs: 550, obs: 2),
            // Zero-window Unavailable(AudioExpired) with 0.0 score MUST NOT pollute conditional EER!
            MakeSyntheticResult("T3", isTarget: true, accepted: false, score: 0.0f, ttvMs: null, obs: 0, status: "Unavailable"),
            MakeSyntheticResult("T4", isTarget: false, accepted: false, score: 0.5f, ttvMs: null, obs: 2, exposedSec: 1800),
            MakeSyntheticResult("T5", isTarget: false, accepted: false, score: 1.0f, ttvMs: null, obs: 2, exposedSec: 1800),
        };
        SpeakerSliceMetrics m = SpeakerMetricsCalculator.Compute("Unit", results);
        if (Math.Abs(m.Tpr - 2.0 / 3.0) > 1e-6 || Math.Abs(m.Far - 0.0) > 1e-6)
            throw new InvalidOperationException($"Unexpected all-attempt TPR/FAR: {m.Tpr} / {m.Far}");
        if (m.ValidScoredTrials != 4 || Math.Abs(m.ValidScoreCoverage - 0.8) > 1e-6)
            throw new InvalidOperationException($"Expected ValidScoredTrials=4 (80%), got {m.ValidScoredTrials} ({m.ValidScoreCoverage:P1}).");
        if (m.Eer is null || m.Eer.Value > 0.001)
            throw new InvalidOperationException($"Expected conditional EER=0 after excluding Unavailable 0-window trial, got {m.Eer}.");
        if (m.TtvP50Ms is null || Math.Abs(m.TtvP50Ms.Value - 550) > 1e-6)
            throw new InvalidOperationException($"Expected right-censored TTV P50=550, got {m.TtvP50Ms}.");
        if (m.TtvP95Ms is not null || m.TtvCensoredCount != 1)
            throw new InvalidOperationException($"Expected right-censored TTV P95=null with 1 censored, got {m.TtvP95Ms} / {m.TtvCensoredCount}.");
        if (m.EventFalseAcceptsPerHourPoisson95Upper is null || Math.Abs(m.EventFalseAcceptsPerHourPoisson95Upper.Value - 2.995732) > 0.01)
            throw new InvalidOperationException($"Expected Poisson 95% upper bound ~2.996 FA/h for 0/1h, got {m.EventFalseAcceptsPerHourPoisson95Upper}.");

        Console.WriteLine("  [PASS] SpeakerMetricsCalculator conditional ROC exclusion, right-censored TTV & Poisson upper bound");
    }

    private static async Task TestEndToEndVerifierAndOrderInvarianceAsync(SpeakerBenchmarkOptions options, CancellationToken cancellationToken)
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-selftest-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string e1 = "enroll1.wav";
            string e2 = "enroll2.wav";
            string e3 = "enroll3.wav";
            string e4 = "enroll4.wav";
            string pos = "pos.wav";
            string farA = "farA.wav";
            string farB = "farB.wav";

            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, e1), GenerateHarmonicVoice(SampleRate * 2, 130.0, 11), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, e2), GenerateHarmonicVoice(SampleRate * 2, 132.0, 12), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, e3), GenerateHarmonicVoice(SampleRate * 2, 129.0, 13), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, e4), GenerateHarmonicVoice(SampleRate * 2, 131.0, 17), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, pos), GenerateHarmonicVoice(SampleRate * 2, 131.0, 14), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, farA), GenerateHarmonicVoice(SampleRate * 5, 210.0, 15), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, farB), GenerateHarmonicVoice(SampleRate * 5, 260.0, 16), SampleRate);

            var owner = new SpeakerOwnerEntry(
                "self_owner", "self", "self_owner", "M", "general",
                IsRealRecordedNoExtraRir: true,
                BaseRoomId: "self", BaseNearRirPath: null, BaseEchoRirPath: null, BaseAmbientNoisePath: null, CalibrationTtsPath: farA,
                CleanEnrollPaths: [e1, e2, e3, e4], DoubleTalkEnrollPaths: [e1, e2], WakeupEnrollPaths: [],
                CanonicalSpeakerKey: "self:self_owner", Split: "dev");

            using AudioServiceManager manager = SpeakerBenchmarkEvaluator.BuildSpeakerServiceManager(options);
            using var sharedCtx = new BenchmarkTrialContext();
            IStreamingSpeakerService speaker = SpeakerBenchmarkEvaluator.ResolveStreamingSpeakerService(manager);
            string registryDir = Path.Combine(tempDir, "speaker-registry");
            SpeakerEnrollmentOutcome enroll = await SpeakerProfileEnrollmentRunner
                .EnrollOwnerAsync(speaker, tempDir, owner, registryDir, options, sharedCtx, cancellationToken)
                .ConfigureAwait(false);
            if (!enroll.Succeeded || string.IsNullOrWhiteSpace(enroll.RegistryDirectory))
                throw new InvalidOperationException($"Self-test enrollment failed: {enroll.DiagnosticReason}.");

            var dtTrialA = new SpeakerTrialCase(
                "SELF-DTA", "smoke", SpeakerScenarioCategory.BargeInDoubleTalk, "dt_ser_p6db_normal", "BargeInCommand",
                owner.OwnerId, "c1", true, "none", owner.CanonicalSpeakerKey, "M", "self",
                pos, null, farA, null, null, null, null, null, null, "none",
                false, false, false, 99.0, 6.0, 22, 0, 2200, 1800, false, 2.0);
            var dtTrialB = new SpeakerTrialCase(
                "SELF-DTB", "smoke", SpeakerScenarioCategory.BargeInDoubleTalk, "dt_ser_0db_normal", "BargeInCommand",
                owner.OwnerId, "c2", true, "none", owner.CanonicalSpeakerKey, "M", "self",
                pos, null, farB, null, null, null, null, null, null, "none",
                false, false, true, 99.0, 0.0, 58, 50, 2200, 1800, false, 2.0);

            // Order-invariance test: run B alone, then run A followed by B — scores & inferences MUST be bit-for-bit identical!
            (SpeakerTrialResult bAlone, SpeakerAuthMetadata meta) = await VoiceBoxSpeakerVerifierRunner
                .RunTrialAsync(speaker, options, tempDir, owner, enroll.RegistryDirectory, dtTrialB, sharedCtx, cancellationToken)
                .ConfigureAwait(false);
            _ = await VoiceBoxSpeakerVerifierRunner
                .RunTrialAsync(speaker, options, tempDir, owner, enroll.RegistryDirectory, dtTrialA, sharedCtx, cancellationToken)
                .ConfigureAwait(false);
            (SpeakerTrialResult bAfterA, _) = await VoiceBoxSpeakerVerifierRunner
                .RunTrialAsync(speaker, options, tempDir, owner, enroll.RegistryDirectory, dtTrialB, sharedCtx, cancellationToken)
                .ConfigureAwait(false);

            if (!string.IsNullOrWhiteSpace(bAlone.Error) || !string.IsNullOrWhiteSpace(bAfterA.Error))
                throw new InvalidOperationException($"Order-invariance mini run failed: '{bAlone.Error}' / '{bAfterA.Error}'.");
            if (bAlone.Status != bAfterA.Status || Math.Abs(bAlone.FinalScore - bAfterA.FinalScore) > 1e-5f || bAlone.InferencesCompleted != bAfterA.InferencesCompleted)
            {
                throw new InvalidOperationException(
                    $"Cross-trial order-invariance violation! Alone: {bAlone.Status}/{bAlone.FinalScore:F6}/inf={bAlone.InferencesCompleted} vs " +
                    $"AfterA: {bAfterA.Status}/{bAfterA.FinalScore:F6}/inf={bAfterA.InferencesCompleted}.");
            }

            Console.WriteLine(
                $"  [PASS] Order-invariance & L1 Verifier+APM+DTD isolation ({meta.AlgorithmFamily}/{meta.SpeakerProvider}, " +
                $"alone={bAlone.FinalScore:F4} == afterA={bAfterA.FinalScore:F4}, inf={bAlone.InferencesCompleted}, strictEnroll={enroll.StrictPassed})");
        }
        finally
        {
            try { Directory.Delete(tempDir, recursive: true); }
            catch { }
        }
    }

    private static float[] GenerateHarmonicVoice(int samples, double f0Hz, int seed)
    {
        var rng = new Random(seed);
        var buf = new float[samples];
        double phase = 0;
        for (int i = 0; i < samples; i++)
        {
            double t = i / (double)SampleRate;
            double f = f0Hz * (1.0 + 0.06 * Math.Sin(2.0 * Math.PI * 3.1 * t));
            phase += 2.0 * Math.PI * f / SampleRate;
            double env = 0.65 + 0.35 * Math.Sin(2.0 * Math.PI * 4.5 * t);
            double s = 0.50 * Math.Sin(phase) + 0.30 * Math.Sin(2 * phase) + 0.15 * Math.Sin(3 * phase) + 0.08 * Math.Sin(5 * phase);
            s += 0.01 * (rng.NextDouble() * 2.0 - 1.0);
            buf[i] = (float)(0.12 * env * s);
        }
        return buf;
    }

    private static float[] GenerateWhiteNoise(int samples, int seed)
    {
        var rng = new Random(seed);
        var buf = new float[samples];
        for (int i = 0; i < samples; i++)
            buf[i] = (float)(0.05 * (rng.NextDouble() * 2.0 - 1.0));
        return buf;
    }

    private static SpeakerTrialResult MakeSyntheticResult(string id, bool isTarget, bool accepted, float score, double? ttvMs, int obs, double exposedSec = 2.0, string? status = null)
        => new(
            id, "SingleTalkCore", "unit", "SingleTalk", "o1", id, isTarget, isTarget ? "none" : "random_impostor", "unit", false,
            status ?? (accepted ? "Match" : "Mismatch"), accepted ? "MajorityMatch" : "MajorityMismatch", accepted,
            score, score, 2.5f, 0.5f, float.NaN, float.NaN, 0f, obs, accepted ? obs : 0, accepted ? 0 : obs, 0,
            false, false, false, 200, 1500, exposedSec, ttvMs, ttvMs, accepted ? null : 700, false, obs, 5.0, 6.0, 15.0,
            GatedAccepted: accepted, FalseAcceptEventCount: accepted && !isTarget ? 1 : 0);
}
