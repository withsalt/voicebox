using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Builder;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class CompositionTests
{
    [Fact]
    public void Build_MissingRequiredRole_ThrowsVbxComp001()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService());

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
        Assert.Equal("VBX-COMP-001", ex.Code);
    }

    [Fact]
    public void Build_DuplicateRequiredRole_ThrowsVbxComp002()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseVad(new FakeVadService());

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.UseVad(new FakeVadService()));
        Assert.Equal("VBX-COMP-002", ex.Code);
    }

    [Fact]
    public void Build_SplitAudioWithBargeIn_ThrowsVbxComp008()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddBargeIn(new FakeDelayEstimatorFactory());

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
        Assert.Equal("VBX-COMP-008", ex.Code);
    }

    [Fact]
    public void Build_SpeakerConfirmationWithoutSpeakerProvider_ThrowsVbxComp004()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .UseOptions(options => options.Speaker.Confirmation.Enable = true);

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
        Assert.Equal("VBX-COMP-004", ex.Code);
    }

    [Fact]
    public void Build_BargeInWithoutSpeakerConfirmation_AutomaticallyUsesGeneralDtd()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioDuplexService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddBargeIn(new FakeDelayEstimatorFactory());

        using VoiceAssistant assistant = builder.Build();
        Assert.NotNull(assistant);
    }

    [Fact]
    public void Build_SpeakerConfirmationWithNonStreamingSpeakerProvider_ThrowsVbxComp004()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioDuplexService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddSpeakerVerification(new FakeNonStreamingSpeakerService(embeddingSize: 192))
            .UseOptions(options => options.Speaker.Confirmation.Enable = true);

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
        Assert.Equal("VBX-COMP-004", ex.Code);
    }

    [Fact]
    public async Task Build_BargeInWithSpeakerConfirmationAndMismatchedEncoderContract_ThrowsVbxComp014()
    {
        string profilePath = Path.Combine(Path.GetTempPath(), $"vbx-comp014-{Guid.NewGuid():N}.json");
        try
        {
            var fakeSpeaker = new FakeSpeakerService(embeddingSize: 256) { ModelId = "mismatched-encoder" };
            float[] unit = new float[256];
            unit[0] = 1f;
            var bank = new SpeakerPrototypeBank(unit, [new SpeakerPrototype("p1", unit, 1f), new SpeakerPrototype("p2", unit, 1f)]);
            var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = bank,
                [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
            };
            var duplex = new FakeAudioDuplexService();
            SpeakerCaptureDescriptor descriptor = new VoiceBox.Assistant.Modules.AudioFrontend.Adapters.DuplexAssistantAudioFrontend(duplex).SpeakerCapture!;
            var variant = new OwnerSpeakerProfileVariant(
                "v1",
                descriptor.FrontendFingerprint,
                descriptor.TapId,
                DateTimeOffset.UtcNow,
                banks,
                OwnerSpeakerProfileQuality.Empty);
            var profile = new OwnerSpeakerProfile(
                OwnerSpeakerProfile.OwnerSpeakerId,
                DateTimeOffset.UtcNow,
                SpeakerProfileStore.DescribeProvider(fakeSpeaker),
                [variant]);
            await SpeakerProfileStore.SaveAsync(fakeSpeaker, profilePath, profile);

            VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(new FakeVadService())
                .UseAsr(new FakeAsrService())
                .UseConversation(new FakeConversationSession())
                .UseTts(new FakeTtsService())
                .AddSpeakerVerification(fakeSpeaker)
                .AddBargeIn(new FakeDelayEstimatorFactory())
                .UseOptions(o =>
                {
                    o.Speaker.ProfilePath = profilePath;
                    o.Speaker.Confirmation.Enable = true;
                });

            AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
            Assert.Equal("VBX-COMP-014", ex.Code);
        }
        finally
        {
            if (File.Exists(profilePath))
                File.Delete(profilePath);
        }
    }

    [Fact]
    public void UseOptions_MutatingInputAfterCallback_DoesNotMutateSnapshot()
    {
        VoiceAssistantOptions? captured = null;
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .UseOptions(options =>
            {
                captured = options;
                options.Listening.MinDurationMs = 250;
            });

        Assert.NotNull(captured);
        captured!.Listening.MinDurationMs = -999;

        using VoiceAssistant assistant = builder.Build();
        Assert.NotNull(assistant);
    }

    [Fact]
    public void UseOptions_AfterOptionalRegistrations_SucceedsAndComposesWithAddBargeIn()
    {
        VoiceAssistantBuilder wakeupBuilder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioDuplexService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddWakeup(new FakeWakeupService())
            .AddSpeakerVerification(new FakeSpeakerService())
            .UseOptions(options => options.Listening.MinDurationMs = 220);

        using VoiceAssistant wakeupAssistant = wakeupBuilder.Build();
        Assert.NotNull(wakeupAssistant);

        VoiceAssistantBuilder bargeInBuilder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioDuplexService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddWakeup(new FakeWakeupService())
            .AddSpeakerVerification(new FakeSpeakerService())
            .AddBargeIn(new FakeDelayEstimatorFactory(), b => b.MinDurationMs = 350)
            .UseOptions(options =>
            {
                Assert.Equal(350, options.BargeIn.MinDurationMs);
                options.Listening.MinDurationMs = 220;
            });

        using VoiceAssistant bargeInAssistant = bargeInBuilder.BuildForBenchmark(
            TimeProvider.System,
            new VoiceAssistantBenchmarkProbe(),
            playbackBargeInDetectorFactory: new StubBargeInDetectorFactory());
        Assert.NotNull(bargeInAssistant);

        AssistantCompositionException duplicate = Assert.Throws<AssistantCompositionException>(() => bargeInBuilder.UseOptions(_ => { }));
        Assert.Equal("VBX-COMP-002", duplicate.Code);
    }

    [Fact]
    public void Build_ValidationFailureOnSplitAudio_DisposesFrontendAndUnsubscribesRecordEvents()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddBargeIn(new FakeDelayEstimatorFactory());

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
        Assert.Equal("VBX-COMP-008", ex.Code);
        Assert.False(record.HasDataAvailableSubscribers);
    }

    [Fact]
    public void Builder_ReentrancyAndNullSubOptions_FailPredictablyWithoutNre()
    {
        VoiceAssistantBuilder reentrant = VoiceAssistant.CreateBuilder();
        AssistantCompositionException reentrantEx = Assert.Throws<AssistantCompositionException>(() =>
            reentrant.UseOptions(_ => reentrant.AddBargeIn(new FakeDelayEstimatorFactory())));
        Assert.Equal("VBX-COMP-002", reentrantEx.Code);

        VoiceAssistantBuilder nullOptionsBuilder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .UseOptions(options =>
            {
                options.Wakeup = null!;
                options.BargeIn = null!;
            });

        Assert.Throws<ArgumentException>(() => nullOptionsBuilder.Build());
    }

    [Fact]
    public void Build_SpeakerAsNormThresholds_ValidatesZScoreScaleAndOrder()
    {
        VoiceAssistantBuilder CreateBuilder(Action<VoiceAssistantOptions> configure) => VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioDuplexService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService())
            .AddSpeakerVerification(new FakeSpeakerService())
            .UseOptions(configure);

        // Valid Z-score thresholds beyond [-1, 1] are accepted.
        using VoiceAssistant valid = CreateBuilder(o =>
        {
            o.Speaker.Threshold = 1.80f;
            o.Speaker.Confirmation.Threshold = 2.10f;
            o.Speaker.Confirmation.HighConfidenceThreshold = 3.00f;
            o.Speaker.Confirmation.IndeterminateScoreMargin = 0.50f;
            o.Speaker.Scoring.ShortUtterancePriorThresholdRelaxation = 0.45f;
        }).Build();
        Assert.NotNull(valid);

        // HighConfidenceThreshold <= effective normal threshold (default 1.60) is rejected.
        Assert.Throws<ArgumentException>(() => CreateBuilder(o => o.Speaker.Confirmation.HighConfidenceThreshold = 1.50f).Build());

        // Out-of-range Z-score threshold is rejected.
        Assert.Throws<ArgumentException>(() => CreateBuilder(o => o.Speaker.Confirmation.Threshold = 25f).Build());
        Assert.Throws<ArgumentException>(() => CreateBuilder(o => o.Speaker.Threshold = -6f).Build());

        // Implicit default HighConfidenceThreshold (Threshold + 0.65) exceeding 20 is rejected at validation time.
        Assert.Throws<ArgumentException>(() => CreateBuilder(o => o.Speaker.Confirmation.Threshold = 19.50f).Build());

        // AsNormTopK == 1 is rejected consistently with cohort TopK >= 2 requirement.
        Assert.Throws<ArgumentException>(() => CreateBuilder(o => o.Speaker.Scoring.AsNormTopK = 1).Build());
    }

    private sealed class StubBargeInDetectorFactory : IPlaybackBargeInDetectorFactory
    {
        public IPlaybackBargeInDetector Create() => new StubBargeInDetector();
    }

    private sealed class StubBargeInDetector : IPlaybackBargeInDetector
    {
        public DtdProcessBatch Push(
            in DuplexAudioFrame frame,
            RenderDelayHint? primaryAecDelay,
            bool decisionEnabled,
            bool echoLearningEnabled,
            bool qualityObservationEnabled = false) => default;
        public RenderAwareBargeInSnapshot GetSnapshot() => default;
        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => default;
        public void ResetDecisionState() { }
        public void ResetStream() { }
        public void Dispose() { }
    }
}
