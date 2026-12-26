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
        Console.WriteLine("[SelfTest] Running speaker benchmark self-tests...");
        TestDeterministicHash();
        TestAcousticSynthesizerLevels();
        TestMetricsCalculator();
        await TestEndToEndVerifierMiniRunAsync(options, cancellationToken).ConfigureAwait(false);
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

    private static void TestAcousticSynthesizerLevels()
    {
        float[] speech = GenerateHarmonicVoice(SampleRate * 2, f0Hz: 135.0, seed: 1);
        float[] noise = GenerateWhiteNoise(SampleRate * 3, seed: 2);
        float[] farEnd = GenerateHarmonicVoice(SampleRate * 4, f0Hz: 210.0, seed: 3);

        var trial = new SpeakerTrialCase(
            "SELF-1", "smoke", SpeakerScenarioCategory.NoisyReverb, "self_snr10", "SingleTalk",
            "owner1", "cluster1", true, "none", "owner1", "M", "self",
            null, null, null, null, null, null, null, null, null, "white",
            false, false, false, SignalToNoiseRatioDb: 10.0, SignalToEchoRatioDb: 99.0,
            EchoDelayMs: 0, ClockDriftPpm: 0, NearEndOnsetMs: 200, WarmupDurationMs: 0,
            StrongUpstreamEvidence: false, SourceDurationSeconds: 2.0);

        SynthesizedSpeakerScene scene = AcousticSceneSynthesizer.Synthesize(trial, speech, null, null, null, null, null, null, null, noise);
        double nearActive = OracleSpeechActivity.ActiveSpeechLevel(scene.NearTrack, SampleRate);
        if (Math.Abs(nearActive - AcousticSceneSynthesizer.NearEndActiveSpeechLevel) > 0.01)
            throw new InvalidOperationException($"Near-end active level anchor drifted: {nearActive:F4}.");

        // Noise level during leading silence (first 150ms) should be ~10 dB below 0.05 = 0.0158.
        double noiseRms = OracleSpeechActivity.ComputeRms(scene.Microphone.AsSpan(0, SampleRate * 150 / 1000));
        double measuredSnrDb = 20.0 * Math.Log10(nearActive / Math.Max(1e-9, noiseRms));
        if (Math.Abs(measuredSnrDb - 10.0) > 1.8)
            throw new InvalidOperationException($"Measured SNR {measuredSnrDb:F2} dB diverged from target 10.0 dB.");

        var dtTrial = trial with { Scenario = SpeakerScenarioCategory.BargeInDoubleTalk, Purpose = "BargeInCommand", SignalToEchoRatioDb = 0.0, SignalToNoiseRatioDb = 99.0, EchoDelayMs = 30, NearEndOnsetMs = 2500, WarmupDurationMs = 2000 };
        SynthesizedSpeakerScene dtScene = AcousticSceneSynthesizer.Synthesize(dtTrial, speech, null, farEnd, null, null, null, null, null, null);
        if (!dtScene.HasPlaybackActive || dtScene.TotalSamples < SampleRate * 4)
            throw new InvalidOperationException("Double-talk scene missing active playback timeline.");

        Console.WriteLine($"  [PASS] AcousticSceneSynthesizer level anchor ({nearActive:F4}) & SNR ({measuredSnrDb:F2} dB)");
    }

    private static void TestMetricsCalculator()
    {
        var results = new List<SpeakerTrialResult>
        {
            MakeSyntheticResult("T1", isTarget: true, accepted: true, score: 4.0f, ttvMs: 380),
            MakeSyntheticResult("T2", isTarget: true, accepted: true, score: 3.5f, ttvMs: 550),
            MakeSyntheticResult("T3", isTarget: true, accepted: false, score: 2.0f, ttvMs: null),
            MakeSyntheticResult("T4", isTarget: false, accepted: false, score: 0.5f, ttvMs: null, exposedSec: 1800),
            MakeSyntheticResult("T5", isTarget: false, accepted: false, score: 1.0f, ttvMs: null, exposedSec: 1800),
        };
        SpeakerSliceMetrics m = SpeakerMetricsCalculator.Compute("Unit", results);
        if (Math.Abs(m.Tpr - 2.0 / 3.0) > 1e-6 || Math.Abs(m.Far - 0.0) > 1e-6)
            throw new InvalidOperationException($"Unexpected TPR/FAR: {m.Tpr} / {m.Far}");
        if (m.Eer is null || m.Eer.Value > 0.001)
            throw new InvalidOperationException($"Expected EER=0 on separable synthetic scores, got {m.Eer}.");
        if (m.TtvP50Ms is null || Math.Abs(m.TtvP50Ms.Value - 550) > 1e-6)
            throw new InvalidOperationException($"Expected right-censored TTV P50=550, got {m.TtvP50Ms}.");
        if (m.TtvP95Ms is not null || m.TtvCensoredCount != 1)
            throw new InvalidOperationException($"Expected right-censored TTV P95=null with 1 censored, got {m.TtvP95Ms} / {m.TtvCensoredCount}.");
        if (m.FalseAcceptsPerHourPoisson95Upper is null || Math.Abs(m.FalseAcceptsPerHourPoisson95Upper.Value - 2.995732) > 0.01)
            throw new InvalidOperationException($"Expected Poisson 95% upper bound ~2.996 FA/h for 0/1h, got {m.FalseAcceptsPerHourPoisson95Upper}.");

        Console.WriteLine("  [PASS] SpeakerMetricsCalculator EER, Wilson CI, right-censored TTV & Poisson upper bound");
    }

    private static async Task TestEndToEndVerifierMiniRunAsync(SpeakerBenchmarkOptions options, CancellationToken cancellationToken)
    {
        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-selftest-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            string e1 = "enroll1.wav";
            string e2 = "enroll2.wav";
            string e3 = "enroll3.wav";
            string pos = "pos.wav";
            string neg = "neg.wav";
            string far = "far.wav";

            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, e1), GenerateHarmonicVoice(SampleRate * 2, 130.0, 11), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, e2), GenerateHarmonicVoice(SampleRate * 2, 133.0, 12), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, e3), GenerateHarmonicVoice(SampleRate * 2, 128.0, 13), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, pos), GenerateHarmonicVoice(SampleRate * 2, 131.0, 14), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, neg), GenerateHarmonicVoice(SampleRate * 2, 265.0, 15), SampleRate);
            WaveAudioCodec.WritePcm16Mono(Path.Combine(tempDir, far), GenerateHarmonicVoice(SampleRate * 4, 240.0, 16), SampleRate);

            var owner = new SpeakerOwnerEntry(
                "self_owner", "self", "self_owner", "M", "general",
                IsRealRecordedNoExtraRir: true,
                BaseRoomId: "self", BaseNearRirPath: null, BaseEchoRirPath: null, BaseAmbientNoisePath: null, CalibrationTtsPath: far,
                CleanEnrollPaths: [e1, e2, e3], DoubleTalkEnrollPaths: [e1, e2], WakeupEnrollPaths: []);

            using AudioServiceManager manager = SpeakerBenchmarkEvaluator.BuildSpeakerServiceManager(options);
            ISpeakerService speaker = manager.GetSpeakerServiceInstance();
            string profilePath = Path.Combine(tempDir, "owner.json");
            await SpeakerProfileEnrollmentRunner.EnrollOwnerAsync(speaker, tempDir, owner, profilePath, context: null, cancellationToken).ConfigureAwait(false);

            var posTrial = new SpeakerTrialCase(
                "SELF-POS", "smoke", SpeakerScenarioCategory.SingleTalkCore, "self_pos", "SingleTalk",
                owner.OwnerId, "c1", true, "none", owner.OwnerId, "M", "self",
                pos, null, null, null, null, null, null, null, null, "none",
                true, false, false, 99.0, 99.0, 0, 0, 200, 0, false, 2.0);
            var echoTrial = new SpeakerTrialCase(
                "SELF-ECHO", "smoke", SpeakerScenarioCategory.BargeInPureEcho, "self_echo", "BargeInCommand",
                owner.OwnerId, "c2", false, "pure_echo_synth", "tts", "U", "self",
                null, null, far, null, null, null, null, null, null, "none",
                false, false, false, 99.0, 0.0, 25, 0, 0, 1200, false, 4.0);

            (SpeakerTrialResult r1, SpeakerAuthMetadata meta) = await VoiceBoxSpeakerVerifierRunner
                .RunTrialAsync(speaker, options, tempDir, owner, profilePath, posTrial, context: null, cancellationToken)
                .ConfigureAwait(false);
            (SpeakerTrialResult r2, _) = await VoiceBoxSpeakerVerifierRunner
                .RunTrialAsync(speaker, options, tempDir, owner, profilePath, echoTrial, context: null, cancellationToken)
                .ConfigureAwait(false);

            if (!string.IsNullOrWhiteSpace(r1.Error) || !string.IsNullOrWhiteSpace(r2.Error))
                throw new InvalidOperationException($"End-to-end mini run returned errors: '{r1.Error}' / '{r2.Error}'.");
            if (r1.InferencesCompleted <= 0)
                throw new InvalidOperationException("End-to-end mini run completed zero inferences.");

            Console.WriteLine(
                $"  [PASS] End-to-end Verifier+APM+DTD mini run ({meta.AlgorithmFamily}/{meta.SpeakerProvider}, " +
                $"pos={r1.Status}[{r1.FinalScore:F2}], echo={r2.Status}[{r2.FinalScore:F2}], inf={r1.InferencesCompleted})");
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

    private static SpeakerTrialResult MakeSyntheticResult(string id, bool isTarget, bool accepted, float score, double? ttvMs, double exposedSec = 2.0)
        => new(
            id, "SingleTalkCore", "unit", "SingleTalk", "o1", id, isTarget, isTarget ? "none" : "random_impostor", "unit", false,
            accepted ? "Match" : "Mismatch", accepted ? "MajorityMatch" : "MajorityMismatch", accepted,
            score, score, 2.5f, 0.5f, float.NaN, float.NaN, 0f, 2, accepted ? 2 : 0, accepted ? 0 : 2, 0,
            false, false, false, 200, 1500, exposedSec, ttvMs, ttvMs, accepted ? null : 700, false, 2, 5.0, 6.0, 15.0);
}
