using System.Runtime.CompilerServices;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Policies;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Dtd.RenderAware;
using VoiceBox.Dtd.RenderAware.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class PlaybackSpeakerConditionedBargeInTests
{
    [Fact]
    public async Task ThreeTierGate_GreenFastConfirm_AuthorizesShortUtteranceWithoutWaitingForWeSpeaker()
    {
        var stubDtd = new ControlledSpeakerDtdService { NearProb = 0.95f, TargetProb = 0.88f };
        var stubSpeaker = new PendingOnlySpeakerVerifier();
        await using var harness = await PlaybackHarness.CreateAsync(stubDtd, stubSpeaker);

        harness.PushHops(5);

        BargeInDecision decision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.True(decision.HasSpeakerConditioning);
        Assert.Equal(SpeakerConditionedDtdTier.FastConfirm, decision.SpeakerTier);
        Assert.True(decision.TargetConfirmedFrameCount >= 3);

        ActiveNearEndDiagnosticSnapshot diag = harness.NearEnd.GetDiagnosticSnapshot();
        Assert.True(diag.ConfirmationPending, $"Expected Green fast confirm to queue barge-in immediately; outcome={diag.LastCandidateOutcome}");
        Assert.True(stubSpeaker.CancelCallCount >= 1, "Expected Green fast confirm to cancel the superseded Tier 2 WeSpeaker candidate.");

        Assert.True(harness.NearEnd.TryAcquire(operationId: 1, out NearEndConfirmationLease lease));
        Assert.Equal(SpeakerVerificationStatus.Match, lease.SpeakerResult.Status);
        Assert.Equal(SpeakerVerificationReason.SpeakerConditionedDtdFastConfirm, lease.SpeakerResult.Reason);
        Assert.True(lease.SpeakerResult.HighConfidenceMatch);
    }

    [Fact]
    public async Task ThreeTierGate_YellowSpeculativeDuck_DucksPlaybackAndHandsOffToTier2WeSpeaker()
    {
        var stubDtd = new ControlledSpeakerDtdService { NearProb = 0.90f, TargetProb = 0.52f };
        var stubSpeaker = new PendingOnlySpeakerVerifier();
        await using var harness = await PlaybackHarness.CreateAsync(stubDtd, stubSpeaker);

        harness.PushHops(5);

        BargeInDecision decision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.SpeculativeDuck, decision.SpeakerTier);

        ActiveNearEndDiagnosticSnapshot diag = harness.NearEnd.GetDiagnosticSnapshot();
        Assert.True(diag.CandidateActive);
        Assert.False(diag.CandidateAuthorized);
        Assert.False(diag.ConfirmationPending);
        Assert.True(stubSpeaker.EvaluateCallCount > 0, "Yellow tier must invoke Tier 2 WeSpeaker verification.");
        Assert.True(harness.Play.Gain < 0.99f, $"Yellow tier must engage speculative soft-ducking, got gain={harness.Play.Gain:F2}.");

        stubSpeaker.NextStatus = SpeakerVerificationStatus.Match;
        harness.PushHops(1);
        ActiveNearEndDiagnosticSnapshot afterMatch = harness.NearEnd.GetDiagnosticSnapshot();
        Assert.True(afterMatch.ConfirmationPending);
    }

    [Fact]
    public async Task ThreeTierGate_YellowSpeculativeDuck_HonorsEnableSpeculativeDuckingFalse()
    {
        var stubDtd = new ControlledSpeakerDtdService { NearProb = 0.90f, TargetProb = 0.52f };
        var stubSpeaker = new PendingOnlySpeakerVerifier();
        await using var harness = await PlaybackHarness.CreateAsync(stubDtd, stubSpeaker, enableSpeculativeDucking: false);

        harness.PushHops(5);

        BargeInDecision decision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.SpeculativeDuck, decision.SpeakerTier);
        Assert.True(harness.NearEnd.GetDiagnosticSnapshot().CandidateActive);
        Assert.Equal(1.0f, harness.Play.Gain, precision: 3);
    }

    [Fact]
    public async Task ThreeTierGate_NeutralTier_DoesNotOverDuckPlayback()
    {
        var stubDtd = new ControlledSpeakerDtdService { NearProb = 0.90f, TargetProb = 0.30f };
        var stubSpeaker = new PendingOnlySpeakerVerifier();
        await using var harness = await PlaybackHarness.CreateAsync(stubDtd, stubSpeaker, enableSpeculativeDucking: true);

        harness.PushHops(12);

        BargeInDecision decision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.Neutral, decision.SpeakerTier);
        Assert.Equal(1.0f, harness.Play.Gain, precision: 3);
    }

    [Fact]
    public async Task ThreeTierGate_RedImpostorReject_SuppressesBargeInAndNeverDucks_ThenAllowsOwnerImmediately()
    {
        var stubDtd = new ControlledSpeakerDtdService { NearProb = 0.95f, TargetProb = 0.10f };
        var stubSpeaker = new PendingOnlySpeakerVerifier();
        await using var harness = await PlaybackHarness.CreateAsync(stubDtd, stubSpeaker);

        harness.PushHops(10);

        BargeInDecision redDecision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.RejectImpostor, redDecision.SpeakerTier);
        Assert.Equal(1.0f, harness.Play.Gain, precision: 3);
        Assert.Equal(0, stubSpeaker.EvaluateCallCount);
        ActiveNearEndDiagnosticSnapshot redDiag = harness.NearEnd.GetDiagnosticSnapshot();
        Assert.False(redDiag.CandidateActive);
        Assert.False(redDiag.ConfirmationPending);

        stubDtd.TargetProb = 0.92f;
        harness.PushHops(5);

        BargeInDecision ownerDecision = harness.Detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(SpeakerConditionedDtdTier.FastConfirm, ownerDecision.SpeakerTier);
        Assert.True(harness.NearEnd.GetDiagnosticSnapshot().ConfirmationPending);
    }

    [Fact]
    public async Task Tier2LinearAecTap_DuringPlaybackDoubleTalk_RoutesConvergedLinearResidualToStreamingEncoder()
    {
        float[] ownerEmb = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
        float[] distortedEmb = FakeSpeakerService.Normalize([0f, 1f, 0f, 0f]);

        using var speakerService = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4)
        {
            StepEmbeddingSelector = span =>
            {
                double energy = 0;
                for (int i = 0; i < span.Length; i++)
                    energy += (double)span[i] * span[i];
                return Math.Sqrt(energy / Math.Max(1, span.Length)) >= 0.25 ? ownerEmb : distortedEmb;
            },
        };
        var descriptor = new IdentityCaptureDescriptor("identity-test", 16000, 1, "aec", "ns", "none", "fp-linear-test");

        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(1.60f) };
        var speakerTuning = new SpeakerTuning { HighConfidenceThreshold = 2.40f };

        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            speakerService,
            options,
            16000,
            1,
            new SpeakerPurposeSet(false, true, true),
            tuning: speakerTuning);
        var cleanBank = new SpeakerPrototypeBank(ownerEmb, [new SpeakerPrototype("c1", ownerEmb, 1f), new SpeakerPrototype("c2", ownerEmb, 1f)]);
        var dtBank = new SpeakerPrototypeBank(ownerEmb, [new SpeakerPrototype("d1", ownerEmb, 1f), new SpeakerPrototype("d2", ownerEmb, 1f)]);
        var variant = new SpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = cleanBank,
                [SpeakerPurposeBank.DoubleTalkNearEnd] = dtBank,
            },
            SpeakerProfileQuality.Empty);

        using var verifier = new SpeakerVerifier(
            speakerService,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            TimeProvider.System);
        Assert.True(verifier.TryGetConditioningEmbedding("owner", out ReadOnlyMemory<float> conditioningEmbedding));
        Assert.Equal(4, conditioningEmbedding.Length);

        verifier.Start();
        try
        {
            verifier.SetPlaybackActive(true);
            const int totalSamples = 8000;
            const int hop = 320;
            float[] distortedAfterAec = CreateTone(totalSamples, amplitude: 0.11f, frequencyHz: 420f);
            float[] cleanLinearResidual = CreateTone(totalSamples, amplitude: 0.50f, frequencyHz: 420f);
            float[] renderTone = CreateTone(totalSamples, amplitude: 0.15f, frequencyHz: 250f);

            for (int off = 0; off < totalSamples; off += hop)
            {
                int len = Math.Min(hop, totalSamples - off);
                long seq = off / hop + 1;
                verifier.ObserveLinearAecAudio(1, off, off + len, cleanLinearResidual.AsSpan(off, len), isConverged: true);
                verifier.ObserveNearEndQuality(new ResolvedNearEndQuality(1, off, off + len, 0.95f, IsNearEndSpeech: true, IsEchoLike: false));
                var captureFrame = new IdentityCaptureFrame(
                    new CaptureRange(1, seq, seq, off, off + len, seq),
                    16000,
                    1,
                    distortedAfterAec.AsMemory(off, len),
                    HasDiscontinuity: false,
                    descriptor.FrontendFingerprint,
                    RenderAudio: renderTone.AsMemory(off, len),
                    RenderRms: 0.10f);
                verifier.OnIdentityCapture(in captureFrame);
            }

            var dtQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                StreamEpoch: 1,
                CandidateStartSample: 0,
                CandidateEndSampleExclusive: totalSamples,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult dtResult = await verifier.WaitForDecisionAsync(dtQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, dtResult.Status);
            Assert.True(speakerService.DualBatch2CallCount >= 1);

            verifier.SetPlaybackActive(false);
            var stCapture = new IdentityCaptureFrame(
                new CaptureRange(1, 2, 2, totalSamples, totalSamples * 2, 0),
                16000,
                1,
                distortedAfterAec,
                HasDiscontinuity: false,
                descriptor.FrontendFingerprint,
                RenderAudio: ReadOnlyMemory<float>.Empty,
                RenderRms: 0f);
            verifier.OnIdentityCapture(in stCapture);
            var stQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                StreamEpoch: 1,
                CandidateStartSample: totalSamples,
                CandidateEndSampleExclusive: totalSamples * 2,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            SpeakerVerificationResult stResult = await verifier.WaitForDecisionAsync(stQuery, TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Mismatch, stResult.Status);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void DetectorWithRealLinearAec_DrainsConvergedLinearHopsWithZeroSteadyAllocations()
    {
        const int hop = 320;
        var stubDtd = new ControlledSpeakerDtdService { NearProb = 0.05f, TargetProb = 0.02f };
        var bargeInOptions = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning
        {
            EnableLinearAecFrontend = true,
            EnableLinearAecForSpeakerVerification = true,
        };
        using var detector = new RenderAwarePlaybackBargeInDetector(
            bargeInOptions,
            stubDtd,
            TimeProvider.System,
            enableLinearAecForSpeaker: true,
            tuning: bargeInTuning);

        float[] renderStream = GenerateLcg(hop * 90, 777UL, 0.25f);
        var micStream = new float[renderStream.Length];
        for (int i = 48; i < micStream.Length; i++)
            micStream[i] = 0.55f * renderStream[i - 48];

        var drainScratch = new float[hop];
        int convergedCount = 0;

        for (int h = 0; h < 60; h++)
        {
            long ticks = (h + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                h + 1,
                ticks,
                16000,
                1,
                hop,
                true,
                renderStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                1,
                h * hop);
            detector.Push(
                in frame,
                new RenderDelayHint(3, ticks, IsStable: true),
                decisionEnabled: true,
                echoLearningEnabled: true,
                qualityObservationEnabled: true);
            while (detector.TryDequeueLinearAecHop(drainScratch, out _, out _, out _, out bool converged))
            {
                if (converged)
                    convergedCount++;
            }
        }

        Assert.True(detector.GetSnapshot().LinearAecMainActive);
        Assert.True(convergedCount > 0, "Expected converged linear-AEC hops to be drained.");
        Assert.True(stubDtd.PostAecActiveCallCount > 0, "Expected detector to feed linear-AEC residual to Contract v2.1 DTD.");

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int h = 60; h < 85; h++)
        {
            long ticks = (h + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                h + 1,
                ticks,
                16000,
                1,
                hop,
                true,
                renderStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                1,
                h * hop);
            detector.Push(
                in frame,
                new RenderDelayHint(3, ticks, IsStable: true),
                decisionEnabled: true,
                echoLearningEnabled: true,
                qualityObservationEnabled: true);
            while (detector.TryDequeueLinearAecHop(drainScratch, out _, out _, out _, out _)) { }
        }
        long steadyAlloc = GC.GetAllocatedBytesForCurrentThread() - allocBefore;
        Assert.Equal(0L, steadyAlloc);
    }

    [Fact]
    public void VoiceAssistantValidator_ValidatesSpeakerConditionedDtdThresholds()
    {
        var validPublic = new VoiceAssistantOptions();
        var validTuning = new AssistantTuning
        {
            BargeIn = new BargeInTuning
            {
                SpeakerImpostorRejectThreshold = 0.25f,
                SpeakerSpeculativeDuckThreshold = 0.35f,
                SpeakerFastConfirmThreshold = 0.775f,
            },
        };
        VoiceAssistantValidator.ValidateAllOptions(validPublic, "options");
        VoiceAssistantValidator.ValidateAllTuning(validTuning, validPublic, "options");

        VoiceAssistantBargeInOptions clonedPublic = VoiceAssistantOptionsCloner.CloneBargeIn(validPublic.BargeIn);
        BargeInTuning copiedTuning = validTuning.BargeIn with { };
        Assert.Equal(validPublic.BargeIn.DtdModel.TargetThreshold, clonedPublic.DtdModel.TargetThreshold);
        Assert.Equal(0.775f, copiedTuning.SpeakerFastConfirmThreshold);
        Assert.Equal(0.35f, copiedTuning.SpeakerSpeculativeDuckThreshold);
        Assert.Equal(0.25f, copiedTuning.SpeakerImpostorRejectThreshold);
        Assert.True(copiedTuning.EnableLinearAecFrontend);
        Assert.True(copiedTuning.EnableLinearAecForSpeakerVerification);

        var badOrder = new AssistantTuning
        {
            BargeIn = new BargeInTuning
            {
                SpeakerImpostorRejectThreshold = 0.50f,
                SpeakerSpeculativeDuckThreshold = 0.35f,
            },
        };
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateAllTuning(badOrder, validPublic, "options"));

        var badHops = new AssistantTuning { BargeIn = new BargeInTuning { SpeakerFastConfirmMinHops = 0 } };
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateAllTuning(badHops, validPublic, "options"));
    }

    private static float[] CreateTone(int samples, float amplitude, float frequencyHz)
    {
        var data = new float[samples];
        for (int i = 0; i < samples; i++)
            data[i] = amplitude * MathF.Sin(2f * MathF.PI * frequencyHz * i / 16000f);
        return data;
    }

    private static float[] GenerateLcg(int length, ulong seed, float scale)
    {
        var result = new float[length];
        ulong state = seed;
        for (int i = 0; i < length; i++)
        {
            unchecked { state = state * 6364136223846793005UL + 1442695040888963407UL; }
            double u = (state >> 40) / (double)(1UL << 24);
            result[i] = (float)((u * 2.0 - 1.0) * scale);
        }
        return result;
    }

    private sealed class ControlledSpeakerDtdService : IRenderAwareDtdService
    {
        private long _hops;
        public float NearProb { get; set; } = 0.9f;
        public float TargetProb { get; set; } = 0.9f;
        public int PostAecActiveCallCount { get; private set; }

        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;
        public bool SupportsSpeakerConditioning => true;
        public bool HasActiveSpeakerProfile => true;
        public int SpeakerEmbeddingDimension => 256;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
            => Process(microphone, render, ReadOnlySpan<float>.Empty, hasAfterAec: false, channels, sampleRate);

        public RenderAwareDtdObservation? Process(
            ReadOnlySpan<float> microphone,
            ReadOnlySpan<float> render,
            ReadOnlySpan<float> microphoneAfterAec,
            bool hasAfterAec,
            uint channels,
            uint sampleRate)
        {
            if (hasAfterAec)
                PostAecActiveCallCount++;
            _hops++;
            if (_hops == 1)
                return null;
            return new RenderAwareDtdObservation(
                NearProb,
                NearProb,
                NearProb >= 0.55f,
                _hops - 1,
                TimeSpan.FromMilliseconds((_hops - 1) * 20),
                TimeSpan.FromMilliseconds(20),
                TargetProb,
                TargetProb,
                TargetProb >= 0.775f,
                HasSpeakerConditioning: true);
        }

        public void Reset() => _hops = 0;
        public void Dispose() { }
    }

    private sealed class PendingOnlySpeakerVerifier : ISpeakerVerifier
    {
        private long _nextId;
        public SpeakerVerificationStatus NextStatus { get; set; } = SpeakerVerificationStatus.Pending;
        public int EvaluateCallCount { get; private set; }
        public int CancelCallCount { get; private set; }

        public IdentityCaptureDescriptor Descriptor { get; } = new("stub", 16000, 1, "aec", "none", "none", "fp");
        public SpeakerDecisionPolicy Policy { get; } = CreateStubPolicy();
        public AudioRetentionRequirement RetentionRequirement => Policy.RetentionRequirement;
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers { get; } = [new AssistantUserProfile("owner", "Owner")];
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding) { embedding = default; return false; }
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void OnIdentityCapture(in IdentityCaptureFrame frame) { }
        public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextId));
        public void Cancel(SpeakerCandidateId candidateId) => CancelCallCount++;
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromMilliseconds(500);

        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
        {
            EvaluateCallCount++;
            if (NextStatus == SpeakerVerificationStatus.Match)
            {
                return new SpeakerVerificationResult(
                    SpeakerVerificationStatus.Match,
                    0.90f,
                    0.65f,
                    query.StreamEpoch,
                    query.CandidateStartSample,
                    query.CandidateEndSampleExclusive,
                    SpeakerVerificationReason.HighConfidenceMatch,
                    ObservedWindows: 1,
                    MatchedWindows: 1,
                    RequiredMatches: 1,
                    HighConfidenceMatch: true,
                    CandidateId: query.CandidateId,
                    MatchedUserId: "owner");
            }

            return SpeakerVerificationResult.Pending(0.65f, in query, SpeakerVerificationReason.WaitingForEvidence);
        }

        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
            => Task.FromResult(Evaluate(in query));

        public void Dispose() { }

        private static SpeakerDecisionPolicy CreateStubPolicy()
        {
            using var fake = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
            return SpeakerDecisionPolicy.Create(fake, new VoiceAssistantSpeakerOptions(), 16000, 1, new SpeakerPurposeSet(false, true, false));
        }
    }

    private sealed class PlaybackHarness : IAsyncDisposable
    {
        private readonly SplitAssistantAudioFrontend _frontend;
        private readonly AssistantStopSignal _stopSignal;
        private readonly PlaybackCoordinator _playback;
        private readonly SpeechPlaybackHandle _playbackResult;
        private readonly RenderReferenceRouter _pipeline;
        private readonly FixedDelayMetrics _metrics;
        private readonly AudioTrack _track;
        private long _hopIndex;

        public RenderAwarePlaybackBargeInDetector Detector { get; }
        public BargeInSessionCoordinator NearEnd { get; }
        public FakeAudioPlayService Play { get; }

        private PlaybackHarness(
            SplitAssistantAudioFrontend frontend,
            FakeAudioPlayService play,
            AssistantStopSignal stopSignal,
            PlaybackCoordinator playback,
            SpeechPlaybackHandle playbackResult,
            RenderAwarePlaybackBargeInDetector detector,
            BargeInSessionCoordinator nearEnd,
            RenderReferenceRouter pipeline,
            FixedDelayMetrics metrics,
            AudioTrack track)
        {
            _frontend = frontend;
            Play = play;
            _stopSignal = stopSignal;
            _playback = playback;
            _playbackResult = playbackResult;
            Detector = detector;
            NearEnd = nearEnd;
            _pipeline = pipeline;
            _metrics = metrics;
            _track = track;
        }

        public static async Task<PlaybackHarness> CreateAsync(IRenderAwareDtdService dtd, ISpeakerVerifier speaker, bool enableSpeculativeDucking = true)
        {
            var record = new FakeAudioRecordService();
            var play = new FakeAudioPlayService { AutoCompletePlayback = false };
            var frontend = new SplitAssistantAudioFrontend(record, play, TimeProvider.System);
            var options = new VoiceAssistantOptions
            {
                MinSentenceChars = 1,
                PlaybackPreRoll = TimeSpan.Zero,
                PlaybackTailBuffer = TimeSpan.Zero,
            };
            options.BargeIn.MinDuration = TimeSpan.FromMilliseconds(180);
            options.BargeIn.MinRms = 0.03f;
            options.BargeIn.StartupGuard = TimeSpan.Zero;
            options.BargeIn.EnableSpeculativeDucking = enableSpeculativeDucking;

            var bargeInTuning = new BargeInTuning
            {
                SpeakerSpeculativeDuckGain = 0.30f,
                EnableLinearAecFrontend = false,
            };

            var detector = new RenderAwarePlaybackBargeInDetector(options.BargeIn, dtd, TimeProvider.System, tuning: bargeInTuning);
            var stopSignal = new AssistantStopSignal();
            var assistantContext = TestContextFactory.CreateAssistantContext(time: TimeProvider.System, stopSignal: stopSignal);
            var stateStore = new StateStore();
            var runtimeContext = TestContextFactory.CreateRuntimeContext(assistant: assistantContext, state: stateStore, stopSignal: stopSignal);
            var startupGuard = new PlaybackStartupGuard(TimeProvider.System);
            var playbackConfig = PlaybackConfig.Create(new PcmFormat(16000, 1), minSentenceChars: 1);
            var playback = new PlaybackCoordinator(
                assistantContext,
                playbackConfig,
                new FakeTtsService(),
                frontend.Output,
                startupGuard,
                new RecordingPlaybackObserver(),
                logger: NullLogger.Instance);
            await playback.StartAsync(CancellationToken.None);
            var track = new AudioTrack(16000 * 35);
            var candidates = new SpeechCandidateGate(
                new SpeechCandidateAccumulator(track, 180, 0.03f, 16000, 1),
                new BargeInConfirmationSettings(180, 0.03f),
                listeningGate: null);
            var conversationView = new ActiveNearEndConversationView(stateStore, candidates);
            var speakerSession = new SpeakerCandidateSession(speaker, TimeProvider.System);
            var observer = new RecordingBargeInSessionObserver();
            var nearEnd = BargeInSessionCoordinator.Create(
                options.BargeIn,
                assistantContext,
                track,
                conversationView,
                detector,
                observer,
                new NoOpNearEndRecognitionFeed(),
                playback,
                speakerSession: speakerSession,
                logger: NullLogger.Instance,
                tuning: bargeInTuning);
            var metrics = new FixedDelayMetrics();
            var aecMetrics = new AecMetricsSampler(metrics, NullLogger.Instance, TimeProvider.System);
            var pipeline = new RenderReferenceRouter(
                runtimeContext,
                detector,
                aecMetrics,
                startupGuard,
                conversationView,
                nearEnd,
                playback,
                speaker,
                benchmarkProbe: null,
                NullLogger.Instance);

            Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
            Assert.True(stateStore.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
            TurnState speaking = TurnState.Initial with { ConversationState = AssistantState.Speaking, TurnId = 1 };
            Assert.True(stateStore.TryCommitTurnState(running.TurnVersion, speaking, out _, out _));
            var started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            SpeechPlaybackHandle result = await playback.EnqueueAsync(1, EmitHoldAsync(started), CancellationToken.None);
            await started.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.True(SpinWait.SpinUntil(() => playback.IsPlaybackActive, TimeSpan.FromSeconds(5)));

            return new PlaybackHarness(
                frontend,
                play,
                stopSignal,
                playback,
                result,
                detector,
                nearEnd,
                pipeline,
                metrics,
                track);
        }

        public void PushHops(int count)
        {
            const int hop = 320;
            float[] render = CreateTone(hop, 0.12f, 300f);
            float[] near = CreateTone(hop, 0.25f, 820f);
            var mic = new float[hop];
            for (int i = 0; i < hop; i++)
                mic[i] = 0.4f * render[i] + near[i];

            long baseTicks = TimeProvider.System.GetTimestamp();
            for (int k = 0; k < count; k++)
            {
                long idx = _hopIndex++;
                long start = idx * hop;
                long ticks = baseTicks + idx * TimeSpan.TicksPerMillisecond * 20;
                _metrics.TimestampTicks = ticks;
                var range = new CaptureRange(1, idx + 1, idx + 1, start, start + hop, ticks);
                var timeline = new CaptureSignalTimeline(range, 0, hop);
                var seg = AudioSegment.From(in range);
                AudioWriteResult written = _track.Write(near, in seg);
                NearEnd.ObserveRecognitionAudio(in seg, written.TimelineGeneration, hasDiscontinuity: false);
                var duplex = new DuplexAudioFrame(
                    idx + 1,
                    ticks,
                    16000,
                    1,
                    hop,
                    true,
                    render,
                    mic,
                    mic,
                    near,
                    1,
                    start,
                    false,
                    new DuplexCaptureTimeline(timeline, timeline, timeline),
                    PlaybackGain: Play.Gain);
                _pipeline.OnRenderReference(in duplex);
            }
        }

        public async ValueTask DisposeAsync()
        {
            _playback.StopOwnedPlayback(1);
            try { await _playbackResult.Completion; } catch (OperationCanceledException) { }
            await _playback.StopAsync();
            _playback.Dispose();
            Detector.Dispose();
            _stopSignal.Dispose();
            _frontend.Dispose();
        }

        private static async IAsyncEnumerable<SpeakableTextDelta> EmitHoldAsync(
            TaskCompletionSource started,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            yield return new SpeakableTextDelta("测试播放文本。");
            started.TrySetResult();
            await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
        }
    }

    private sealed class NoOpNearEndRecognitionFeed : Capabilities.BargeIn.Session.Contracts.INearEndRecognitionFeed
    {
        public bool HasAttachedSession(long turnId) => false;
        public bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration = 0) => false;
        public void ResetAudio(long turnId) { }
    }

    private sealed class FixedDelayMetrics : IAcousticProcessingMetricsSource
    {
        public long TimestampTicks { get; set; }

        public bool TryGetLatestMetrics(out AcousticProcessingMetrics metrics)
        {
            metrics = new AcousticProcessingMetrics(
                HasEchoReturnLoss: false,
                EchoReturnLoss: 0,
                HasEchoReturnLossEnhancement: false,
                EchoReturnLossEnhancement: 0,
                HasDelayMs: true,
                DelayMs: 0,
                HasDelayMedianMs: true,
                DelayMedianMs: 0,
                HasResidualEchoLikelihood: false,
                ResidualEchoLikelihood: 0,
                TimestampTicks: TimestampTicks);
            return true;
        }
    }
}
