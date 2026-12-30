using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Builder;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Configuration;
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
    public void Build_SpeakerVerificationWithNullProvider_ThrowsArgumentNullException()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseAudio(new FakeAudioRecordService(), new FakeAudioPlayService())
            .UseVad(new FakeVadService())
            .UseAsr(new FakeAsrService())
            .UseConversation(new FakeConversationSession())
            .UseTts(new FakeTtsService());

        Assert.Throws<ArgumentNullException>(() => builder.AddSpeakerVerification(null!));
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
            .AddSpeakerVerification(new FakeNonStreamingSpeakerService(embeddingSize: 192));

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
                .UseOptions(o => o.Speaker.ProfilePath = profilePath);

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
                options.ListeningMinDurationMs = 250;
            });

        Assert.NotNull(captured);
        captured!.ListeningMinDurationMs = -999;

        using VoiceAssistant assistant = builder.Build();
        Assert.NotNull(assistant);
    }

    [Fact]
    public async Task UseOptions_AfterOptionalRegistrations_SucceedsAndComposesWithAddBargeIn()
    {
        string profilePath = Path.Combine(Path.GetTempPath(), $"vbx-comp-compose-{Guid.NewGuid():N}.json");
        try
        {
            var duplex1 = new FakeAudioDuplexService();
            var speaker1 = new FakeSpeakerService();
            await SaveTestProfileAsync(speaker1, duplex1, profilePath);

            VoiceAssistantBuilder wakeupBuilder = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex1)
                .UseVad(new FakeVadService())
                .UseAsr(new FakeAsrService())
                .UseConversation(new FakeConversationSession())
                .UseTts(new FakeTtsService())
                .AddWakeup(new FakeWakeupService())
                .AddSpeakerVerification(speaker1, s => s.ProfilePath = profilePath)
                .UseOptions(options => options.ListeningMinDurationMs = 220);

            using VoiceAssistant wakeupAssistant = wakeupBuilder.Build();
            Assert.NotNull(wakeupAssistant);

            var duplex2 = new FakeAudioDuplexService();
            var speaker2 = new FakeSpeakerService();
            VoiceAssistantBuilder bargeInBuilder = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex2)
                .UseVad(new FakeVadService())
                .UseAsr(new FakeAsrService())
                .UseConversation(new FakeConversationSession())
                .UseTts(new FakeTtsService())
                .AddWakeup(new FakeWakeupService())
                .AddSpeakerVerification(speaker2, s => s.ProfilePath = profilePath)
                .AddBargeIn(new FakeDelayEstimatorFactory(), b => b.MinDurationMs = 350)
                .UseOptions(options =>
                {
                    Assert.Equal(350, options.BargeIn.MinDurationMs);
                    options.ListeningMinDurationMs = 220;
                });

            using VoiceAssistant bargeInAssistant = bargeInBuilder.BuildForBenchmark(
                TimeProvider.System,
                new VoiceAssistantBenchmarkProbe(),
                playbackBargeInDetectorFactory: new StubBargeInDetectorFactory());
            Assert.NotNull(bargeInAssistant);

            AssistantCompositionException duplicate = Assert.Throws<AssistantCompositionException>(() => bargeInBuilder.UseOptions(_ => { }));
            Assert.Equal("VBX-COMP-002", duplicate.Code);
        }
        finally
        {
            if (File.Exists(profilePath))
                File.Delete(profilePath);
        }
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
                options.Speaker = null!;
                options.BargeIn = null!;
            });

        Assert.Throws<ArgumentException>(() => nullOptionsBuilder.Build());
    }

    [Fact]
    public void Build_SpeakerAsNormThresholds_ValidatesZScoreScaleAndOrder()
    {
        // Valid Z-score thresholds beyond [-1, 1] are accepted.
        var valid = new VoiceAssistantOptions();
        valid.Speaker.Threshold = new VoiceAssistantSpeakerThresholds(2.10f);
        var validInternal = new AssistantInternalOptions();
        validInternal.Speaker.HighConfidenceThreshold = 3.00f;
        validInternal.Speaker.IndeterminateScoreMargin = 0.50f;
        validInternal.Speaker.ShortUtterancePriorThresholdRelaxation = 0.45f;
        VoiceAssistantBuilder.ValidateOptions(valid);
        VoiceAssistantValidator.ValidateInternalOptions(validInternal, valid, nameof(validInternal));

        // Null/default thresholds fall back to DefaultThreshold and pass validation.
        var defaultStruct = new VoiceAssistantOptions();
        defaultStruct.Speaker.Threshold = default;
        VoiceAssistantBuilder.ValidateOptions(defaultStruct);

        // HighConfidenceThreshold <= max(Wakeup, BargeIn, SingleTalk) is rejected even if greater than other fields.
        var mixedPublic = new VoiceAssistantOptions();
        mixedPublic.Speaker.Threshold = new VoiceAssistantSpeakerThresholds(2.80f, 3.40f, 3.00f);
        var belowMaxHigh = new AssistantInternalOptions();
        belowMaxHigh.Speaker.HighConfidenceThreshold = 3.20f;
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateInternalOptions(belowMaxHigh, mixedPublic, nameof(belowMaxHigh)));

        var equalMaxHigh = new AssistantInternalOptions();
        equalMaxHigh.Speaker.HighConfidenceThreshold = 3.40f;
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateInternalOptions(equalMaxHigh, mixedPublic, nameof(equalMaxHigh)));

        var aboveAllHigh = new AssistantInternalOptions();
        aboveAllHigh.Speaker.HighConfidenceThreshold = 3.50f;
        VoiceAssistantValidator.ValidateInternalOptions(aboveAllHigh, mixedPublic, nameof(aboveAllHigh));

        // HighConfidenceThreshold <= Threshold (default 3.00) is rejected.
        var lowHigh = new AssistantInternalOptions();
        lowHigh.Speaker.HighConfidenceThreshold = 1.50f;
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateInternalOptions(lowHigh, new VoiceAssistantOptions(), nameof(lowHigh)));

        // Out-of-range Z-score threshold is rejected.
        var tooHigh = new VoiceAssistantOptions();
        tooHigh.Speaker.Threshold = new VoiceAssistantSpeakerThresholds(25f);
        Assert.Throws<ArgumentException>(() => VoiceAssistantBuilder.ValidateOptions(tooHigh));

        var tooLow = new VoiceAssistantOptions();
        tooLow.Speaker.Threshold = new VoiceAssistantSpeakerThresholds(-6f);
        Assert.Throws<ArgumentException>(() => VoiceAssistantBuilder.ValidateOptions(tooLow));

        // Implicit default HighConfidenceThreshold (Threshold + 0.80) exceeding 20 is rejected at validation time.
        var implicitOverflow = new VoiceAssistantOptions();
        implicitOverflow.Speaker.Threshold = new VoiceAssistantSpeakerThresholds(19.50f);
        Assert.Throws<ArgumentException>(() => VoiceAssistantBuilder.ValidateOptions(implicitOverflow));

        // AsNormTopK == 1 is rejected consistently with cohort TopK >= 2 requirement.
        var badTopK = new AssistantInternalOptions();
        badTopK.Speaker.AsNormTopK = 1;
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateInternalOptions(badTopK, new VoiceAssistantOptions(), nameof(badTopK)));
    }

    [Theory]
    [InlineData(25f, null, null)]
    [InlineData(null, -6f, null)]
    [InlineData(null, null, float.NaN)]
    [InlineData(19.50f, null, null)]
    [InlineData(null, 19.50f, null)]
    [InlineData(null, null, 19.50f)]
    public void ValidateOptions_InvalidPerPurposeSpeakerThreshold_ThrowsArgumentException(float? wakeup, float? bargeIn, float? singleTalk)
    {
        // Arrange
        var options = new VoiceAssistantOptions();
        options.Speaker.Threshold = new VoiceAssistantSpeakerThresholds(wakeup, bargeIn, singleTalk);

        // Act & Assert
        Assert.Throws<ArgumentException>(() => VoiceAssistantBuilder.ValidateOptions(options));
    }

    private static async Task SaveTestProfileAsync(FakeSpeakerService speaker, FakeAudioDuplexService duplex, string profilePath)
    {
        float[] unit = new float[speaker.EmbeddingSize];
        unit[0] = 1f;
        var bank = new SpeakerPrototypeBank(unit, [new SpeakerPrototype("p1", unit, 1f), new SpeakerPrototype("p2", unit, 1f)]);
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = bank,
            [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
        };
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
            SpeakerProfileStore.DescribeProvider(speaker),
            [variant]);
        await SpeakerProfileStore.SaveAsync(speaker, profilePath, profile);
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
