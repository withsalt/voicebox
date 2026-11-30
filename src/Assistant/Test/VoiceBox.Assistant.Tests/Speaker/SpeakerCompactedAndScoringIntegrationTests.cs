using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Enrollment;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;
using Xunit;

#pragma warning disable CS0067

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerCompactedAndScoringIntegrationTests : IDisposable
{
    private const int Hop = 1600;
    private const int Window = 8000;
    private readonly List<IDisposable> _disposables = [];
    private readonly List<string> _tempFiles = [];

    [Fact]
    public async Task ShortInterjection_BelowStandardWindow_MatchesAcrossPurposesAndThroughSilence()
    {
        var speaker = new ScriptedSpeakerService();
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        options.Confirmation.MinimumSpeechMs = 300;
        SpeechGatedSpeakerVerifier verifier = CreateVerifier(speaker, options, singleTalk: true);
        verifier.Prefetch.SetEnabled(false);

        // 300ms (4800 samples < 8000 standard window) of owner speech at normal 0.62f score.
        FeedFrames(verifier, count: 3, ownerScore: 0.62f);

        SpeakerVerificationResult singleTalk = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 3 * Hop, InputComplete: true, CandidateId: new SpeakerCandidateId(1)),
            TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Match, singleTalk.Status);
        Assert.Equal(SpeakerVerificationReason.CompactedUtteranceMatch, singleTalk.Reason);

        SpeakerVerificationResult bargeIn = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 3 * Hop, InputComplete: true, CandidateId: new SpeakerCandidateId(2)),
            TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Match, bargeIn.Status);
        Assert.Equal(SpeakerVerificationReason.CompactedUtteranceMatch, bargeIn.Reason);

        // Now test silence-diluted candidate: 300ms silence + 300ms speech + 300ms silence = 900ms (no raw 500ms window reaches 50% speech).
        FeedFrames(verifier, count: 3, ownerScore: 0f, startFrame: 3);
        FeedFrames(verifier, count: 3, ownerScore: 0.65f, startFrame: 6);
        FeedFrames(verifier, count: 3, ownerScore: 0f, startFrame: 9);

        SpeakerVerificationResult silenceDiluted = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 3 * Hop, 12 * Hop, InputComplete: true, CandidateId: new SpeakerCandidateId(3)),
            TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Match, silenceDiluted.Status);
        Assert.Equal(SpeakerVerificationReason.CompactedUtteranceMatch, silenceDiluted.Reason);
    }

    [Fact]
    public async Task DoubleTalkWithDtdEchoMasking_AndOnlineRenderCompetitor_AcceptsOwnerAndRejectsPureEcho()
    {
        var speaker = new MultiAxisSpeakerService();
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        options.Confirmation.MinimumSpeechMs = 300;
        SpeechGatedSpeakerVerifier verifier = CreateVerifier(speaker, options, singleTalk: false);
        verifier.Prefetch.SetEnabled(false);
        verifier.SetPlaybackActive(true);

        // 1. Feed 600ms of pure TTS render reference so SpeakerCompetitorTracker learns the TTS voice online.
        long pos = 0;
        for (int i = 0; i < 6; i++)
        {
            float[] silenceMic = new float[Hop];
            float[] ttsRender = MultiAxisSpeakerService.MakeSignal(Hop, MultiAxisSpeakerService.SignalKind.Tts);
            verifier.OnSpeakerCapture(new SpeakerCaptureFrame(
                new CaptureRange(1, i, i, pos, pos + Hop, 1),
                16000,
                1,
                silenceMic,
                false,
                "test-fingerprint",
                ttsRender,
                RenderRms: 0.25f));
            pos += Hop;
        }

        await WaitUntilAsync(() => verifier.Competitors.Snapshot.IsUsable);

        // 2. Pure TTS echo on mic during BargeInCommand -> rejected as EchoDominatedMismatch.
        long echoStart = pos;
        for (int i = 0; i < 5; i++)
        {
            float[] echoMic = MultiAxisSpeakerService.MakeSignal(Hop, MultiAxisSpeakerService.SignalKind.Tts);
            float[] ttsRender = MultiAxisSpeakerService.MakeSignal(Hop, MultiAxisSpeakerService.SignalKind.Tts);
            verifier.OnSpeakerCapture(new SpeakerCaptureFrame(
                new CaptureRange(1, 10 + i, 10 + i, pos, pos + Hop, 1),
                16000,
                1,
                echoMic,
                false,
                "test-fingerprint",
                ttsRender,
                RenderRms: 0.25f));
            pos += Hop;
        }

        SpeakerVerificationResult echoVerdict = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, echoStart, pos, InputComplete: true, CandidateId: new SpeakerCandidateId(10)),
            TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Mismatch, echoVerdict.Status);
        Assert.Equal(SpeakerVerificationReason.EchoDominatedMismatch, echoVerdict.Reason);
        Assert.True(echoVerdict.CompetitorScore > 0.90f);
        Assert.True(echoVerdict.LogLikelihoodRatio <= -2.0f);

        // 3. Double-talk with 300ms DTD echo-like prefix + 300ms owner+TTS glimpse (raw owner cosine 0.42 < 0.50).
        //    CompactedNearEnd strips echo-like frames, and regularized orthogonal projection rescues the owner!
        long dtStart = pos;
        for (int i = 0; i < 3; i++)
        {
            float[] echoMic = MultiAxisSpeakerService.MakeSignal(Hop, MultiAxisSpeakerService.SignalKind.Tts);
            float[] ttsRender = MultiAxisSpeakerService.MakeSignal(Hop, MultiAxisSpeakerService.SignalKind.Tts);
            verifier.OnSpeakerCapture(new SpeakerCaptureFrame(
                new CaptureRange(1, 20 + i, 20 + i, pos, pos + Hop, 1),
                16000,
                1,
                echoMic,
                false,
                "test-fingerprint",
                ttsRender,
                RenderRms: 0.25f));
            verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(1, pos, pos + Hop, 0.10f, IsNearEndSpeech: false, IsEchoLike: true, 0.85f));
            pos += Hop;
        }

        for (int i = 0; i < 3; i++)
        {
            float[] dtMic = MultiAxisSpeakerService.MakeSignal(Hop, MultiAxisSpeakerService.SignalKind.OwnerPlusTts);
            float[] ttsRender = MultiAxisSpeakerService.MakeSignal(Hop, MultiAxisSpeakerService.SignalKind.Tts);
            verifier.OnSpeakerCapture(new SpeakerCaptureFrame(
                new CaptureRange(1, 30 + i, 30 + i, pos, pos + Hop, 1),
                16000,
                1,
                dtMic,
                false,
                "test-fingerprint",
                ttsRender,
                RenderRms: 0.25f));
            verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(1, pos, pos + Hop, 0.88f, IsNearEndSpeech: true, IsEchoLike: false, 0.15f));
            pos += Hop;
        }

        SpeakerVerificationResult rescued = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, dtStart, pos, InputComplete: true, CandidateId: new SpeakerCandidateId(11)),
            TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Match, rescued.Status);
        Assert.True(rescued.Reason is SpeakerVerificationReason.CompactedUtteranceMatch or SpeakerVerificationReason.HighConfidenceMatch);
        Assert.True(rescued.OrthogonalOwnerScore > 0.55f);
    }

    [Fact]
    public async Task LongGrowingUtterance_RescuesBorderlineShortWindowsViaFullContextPooling()
    {
        // Service scores <= 500ms windows as ambiguous (0.46f), but >= 1000ms full utterances cleanly at 0.72f.
        var speaker = new DurationSensitiveSpeakerService();
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        SpeechGatedSpeakerVerifier verifier = CreateVerifier(speaker, options, singleTalk: true);
        verifier.Prefetch.SetEnabled(false);

        // 1200ms (12 hops = 19200 samples >= 2 * WindowSamples).
        FeedFrames(verifier, count: 12, ownerScore: 0.5f);

        SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 12 * Hop, InputComplete: true, CandidateId: new SpeakerCandidateId(20)),
            TimeSpan.FromSeconds(2));

        Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
        Assert.Equal(SpeakerVerificationReason.CompactedUtteranceMatch, result.Reason);
        Assert.True(result.Score >= 0.58f);
    }

    [Fact]
    public async Task MultiWindowEmbeddingFusion_CancelsOrthogonalNoiseAndMatchesViaAggregatedMatch()
    {
        // Window 0 and Window 1 individually have orthogonal noise giving 0.46f (ambiguous),
        // while their quality-weighted mean cancels the noise and aligns strongly with owner!
        var speaker = new AlternatingNoiseSpeakerService();
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        SpeechGatedSpeakerVerifier verifier = CreateVerifier(speaker, options, singleTalk: false);
        verifier.Prefetch.SetEnabled(false);
        verifier.SetPlaybackActive(true);

        FeedFrames(verifier, count: 6, ownerScore: 0.5f);

        SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, Window + Hop, InputComplete: true, CandidateId: new SpeakerCandidateId(30)),
            TimeSpan.FromSeconds(2));

        Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
        Assert.True(result.Reason is SpeakerVerificationReason.AggregatedMatch or SpeakerVerificationReason.HighConfidenceMatch);
        Assert.Equal(2, result.ObservedWindows);
        Assert.Equal(0, result.MatchedWindows);
    }

    [Fact]
    public async Task SpeakerModule_LoadsConfiguredCohortFile_AndPopulatesCohortNormalizedScore()
    {
        var speaker = new ScriptedSpeakerService();
        SpeakerCaptureDescriptor descriptor = SpeakerTestProfiles.Descriptor();
        string profilePath = await SpeakerTestProfiles.WriteProfileAsync(speaker, descriptor);
        _tempFiles.Add(profilePath);

        string cohortPath = Path.Combine(Path.GetTempPath(), $"voicebox-module-cohort-{Guid.NewGuid():N}.json");
        _tempFiles.Add(cohortPath);
        var cohortEmbeddings = new List<float[]>(10);
        for (int i = 0; i < 10; i++)
        {
            var v = new float[8];
            v[0] = 0.05f;
            v[1 + (i % 6)] = 0.90f;
            v[7] = 0.2f * (i % 3);
            Assert.True(SpeakerEmbeddingMath.TryNormalizeInPlace(v));
            cohortEmbeddings.Add(v);
        }
        await SpeakerCohortStore.SaveAsync(speaker, cohortPath, cohortEmbeddings);

        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options(profilePath);
        options.Confirmation.Enable = true;
        options.Confirmation.MinimumSpeechMs = 300;
        options.Scoring.CohortPath = cohortPath;
        options.Scoring.CohortTopK = 8;

        var module = new SpeakerModule(speaker, options, new SpeakerPurposeSet(true, true, true), descriptor, 16000, 1, NullLogger.Instance);
        _disposables.Add(module);
        module.Start();

        // Compressed owner score (0.48f < 0.50f threshold) rescued by loaded cohort AS-Norm!
        for (int i = 0; i < 3; i++)
        {
            module.OnSpeakerCapture(SpeakerTestProfiles.Frame(1, i * Hop, ScriptedSpeakerService.OwnerScoreAudio(0.48f, Hop), sequence: i));
        }

        SpeakerVerificationResult result = await module.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 3 * Hop, InputComplete: true, CandidateId: new SpeakerCandidateId(40)),
            TimeSpan.FromSeconds(2));

        Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
        Assert.True(float.IsFinite(result.CohortNormalizedScore));
        Assert.True(result.Score >= 0.50f);
    }

    private SpeechGatedSpeakerVerifier CreateVerifier(ISpeakerService speaker, VoiceAssistantSpeakerOptions options, bool singleTalk)
    {
        SpeakerVerificationPolicy policy = SpeakerTestProfiles.Policy(speaker, options, singleTalk: singleTalk);
        var verifier = new SpeechGatedSpeakerVerifier(speaker, policy, SpeakerTestProfiles.Variant(SpeakerTestProfiles.Descriptor()), NullLogger.Instance);
        verifier.Start();
        _disposables.Add(verifier);
        return verifier;
    }

    private static void FeedFrames(SpeechGatedSpeakerVerifier verifier, int count, float ownerScore, int startFrame = 0)
    {
        for (int i = 0; i < count; i++)
        {
            int frameIndex = startFrame + i;
            float[] audio = ownerScore <= 0f ? new float[Hop] : ScriptedSpeakerService.OwnerScoreAudio(ownerScore, Hop);
            verifier.OnSpeakerCapture(SpeakerTestProfiles.Frame(1, frameIndex * Hop, audio, sequence: frameIndex));
        }
    }

    private static async Task WaitUntilAsync(Func<bool> condition, int timeoutMs = 2000)
    {
        DateTime deadline = DateTime.UtcNow.AddMilliseconds(timeoutMs);
        while (!condition())
        {
            if (DateTime.UtcNow >= deadline)
                throw new TimeoutException("Condition was not met within timeout.");
            await Task.Delay(5);
        }
    }

    public void Dispose()
    {
        foreach (IDisposable item in _disposables)
            item.Dispose();
        foreach (string path in _tempFiles)
        {
            try { File.Delete(path); }
            catch { }
        }
    }

    private abstract class TestSpeakerServiceBase : ISpeakerService
    {
        public int SampleRate => 16000;
        public int StreamingWindowSamples => Window;
        public int StreamingHopSamples => Hop;
        public int EmbeddingSize => 8;
        public float Threshold => 0.5f;
        public IReadOnlyCollection<string> EnrolledSpeakers => [];
        public event EventHandler<SpeakerEventArgs>? OnResult;
        public abstract float[] ExtractEmbedding(ReadOnlySpan<float> samples);
        public float CompareEmbeddings(ReadOnlySpan<float> a, ReadOnlySpan<float> b) => SpeakerEmbeddingMath.CosineSimilarity(a, b);
        public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2) => CompareEmbeddings(ExtractEmbedding(samples1), ExtractEmbedding(samples2));
        public void Enroll(string speakerName, ReadOnlySpan<float> samples) { }
        public bool Unenroll(string speakerName) => false;
        public void FeedAudio(ReadOnlySpan<float> samples) { }
        public void Reset() { }
        public void Dispose() { }
    }

    private sealed class MultiAxisSpeakerService : TestSpeakerServiceBase
    {
        public enum SignalKind
        {
            Owner = 1,
            Tts = 2,
            OwnerPlusTts = 3,
        }

        public static float[] MakeSignal(int samples, SignalKind kind)
        {
            float amplitude = kind switch
            {
                SignalKind.Owner => 0.20f,
                SignalKind.Tts => 0.40f,
                SignalKind.OwnerPlusTts => 0.60f,
                _ => 0.10f,
            };
            var pcm = new float[samples];
            for (int i = 0; i < samples; i++)
                pcm[i] = (i & 1) == 0 ? amplitude : -amplitude;
            return pcm;
        }

        public override float[] ExtractEmbedding(ReadOnlySpan<float> samples)
        {
            double energy = 0;
            for (int i = 0; i < samples.Length; i++)
                energy += samples[i] * samples[i];
            float rms = samples.Length == 0 ? 0f : (float)Math.Sqrt(energy / samples.Length);

            var emb = new float[8];
            if (rms >= 0.50f)
            {
                // Owner + TTS double-talk mix: raw owner cosine 0.42 < 0.50 threshold, TTS cosine 0.78.
                emb[0] = 0.42f;
                emb[1] = 0.78f;
                emb[3] = MathF.Sqrt(MathF.Max(0f, 1f - 0.42f * 0.42f - 0.78f * 0.78f));
            }
            else if (rms >= 0.30f)
            {
                // Pure TTS on axis 1 (orthogonal to owner on axis 0).
                emb[1] = 1f;
            }
            else
            {
                emb[0] = 1f;
            }

            SpeakerEmbeddingMath.TryNormalizeInPlace(emb);
            return emb;
        }
    }

    private sealed class DurationSensitiveSpeakerService : TestSpeakerServiceBase
    {
        public override float[] ExtractEmbedding(ReadOnlySpan<float> samples)
        {
            float ownerComponent = samples.Length >= Window * 2 ? 0.60f : 0.46f;
            var emb = new float[8];
            emb[0] = ownerComponent;
            emb[1] = MathF.Sqrt(MathF.Max(0f, 1f - ownerComponent * ownerComponent));
            return emb;
        }
    }

    private sealed class AlternatingNoiseSpeakerService : TestSpeakerServiceBase
    {
        private int _call;

        public override float[] ExtractEmbedding(ReadOnlySpan<float> samples)
        {
            int idx = Interlocked.Increment(ref _call);
            float sign = (idx & 1) == 1 ? 1f : -1f;
            var emb = new float[8];
            emb[0] = 0.46f;
            emb[1] = sign * MathF.Sqrt(1f - 0.46f * 0.46f);
            return emb;
        }
    }
}
