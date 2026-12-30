using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Composition.Builder;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Onnx;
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
            .UseConversation(new FakeConversationSessionFactory())
            .UseTts(new FakeTtsService())
            .AddSpeakerVerification(new FakeNonStreamingSpeakerService(embeddingSize: 192));

        AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
        Assert.Equal("VBX-COMP-004", ex.Code);
    }

    [Fact]
    public async Task Build_BargeInWithSpeakerConfirmationAndMismatchedEncoderContract_ThrowsVbxComp014()
    {
        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-comp014-{Guid.NewGuid():N}");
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
            var variant = new SpeakerProfileVariant(
                "v1",
                descriptor.FrontendFingerprint,
                descriptor.TapId,
                DateTimeOffset.UtcNow,
                banks,
                SpeakerProfileQuality.Empty);
            var profile = new SpeakerProfile(
                "owner",
                DateTimeOffset.UtcNow,
                SpeakerProfileStore.DescribeProvider(fakeSpeaker),
                [variant]);
            await SpeakerRegistryStore.UpsertUserAsync(registryDir, fakeSpeaker, new AssistantUserProfile("owner", "Owner"), profile);

            VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(new FakeVadService())
                .UseAsr(new FakeAsrService())
                .UseConversation(new FakeConversationSessionFactory())
                .UseTts(new FakeTtsService())
                .AddSpeakerVerification(fakeSpeaker)
                .AddBargeIn(new FakeDelayEstimatorFactory())
                .UseOptions(o => o.Speaker.RegistryDirectory = registryDir);

            AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());
            Assert.Equal("VBX-COMP-014", ex.Code);
        }
        finally
        {
            if (Directory.Exists(registryDir))
                Directory.Delete(registryDir, recursive: true);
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
                options.ListeningMinDuration = TimeSpan.FromMilliseconds(250);
            });

        Assert.NotNull(captured);
        captured!.ListeningMinDuration = TimeSpan.FromMilliseconds(-999);

        using VoiceAssistant assistant = builder.Build();
        Assert.NotNull(assistant);
    }

    [Fact]
    public async Task UseOptions_AfterOptionalRegistrations_SucceedsAndComposesWithAddBargeIn()
    {
        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-comp-compose-{Guid.NewGuid():N}");
        try
        {
            var duplex1 = new FakeAudioDuplexService();
            var speaker1 = new FakeSpeakerService();
            await SaveTestProfileAsync(speaker1, duplex1, registryDir);

            VoiceAssistantBuilder wakeupBuilder = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex1)
                .UseVad(new FakeVadService())
                .UseAsr(new FakeAsrService())
                .UseConversation(new FakeConversationSessionFactory())
                .UseTts(new FakeTtsService())
                .AddWakeup(new FakeWakeupService())
                .AddSpeakerVerification(speaker1, s => s.RegistryDirectory = registryDir)
                .UseOptions(options => options.ListeningMinDuration = TimeSpan.FromMilliseconds(220));

            using VoiceAssistant wakeupAssistant = wakeupBuilder.Build();
            Assert.NotNull(wakeupAssistant);

            var duplex2 = new FakeAudioDuplexService();
            var speaker2 = new FakeSpeakerService();
            VoiceAssistantBuilder bargeInBuilder = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex2)
                .UseVad(new FakeVadService())
                .UseAsr(new FakeAsrService())
                .UseConversation(new FakeConversationSessionFactory())
                .UseTts(new FakeTtsService())
                .AddWakeup(new FakeWakeupService())
                .AddSpeakerVerification(speaker2, s => s.RegistryDirectory = registryDir)
                .AddBargeIn(new FakeDelayEstimatorFactory(), b => b.MinDuration = TimeSpan.FromMilliseconds(350))
                .UseOptions(options =>
                {
                    Assert.Equal(TimeSpan.FromMilliseconds(350), options.BargeIn.MinDuration);
                    options.ListeningMinDuration = TimeSpan.FromMilliseconds(220);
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
            if (Directory.Exists(registryDir))
                Directory.Delete(registryDir, recursive: true);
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
        valid.Speaker.Thresholds = new VoiceAssistantSpeakerThresholds(2.10f);
        var validTuning = new AssistantTuning
        {
            Speaker = new SpeakerTuning
            {
                HighConfidenceThreshold = 3.00f,
                IndeterminateScoreMargin = 0.50f,
                ShortUtterancePriorThresholdRelaxation = 0.45f,
            },
        };
        VoiceAssistantBuilder.ValidateOptions(valid);
        VoiceAssistantValidator.ValidateTuning(validTuning, valid, nameof(validTuning));

        // Null/default thresholds fall back to DefaultThreshold and pass validation.
        var defaultStruct = new VoiceAssistantOptions();
        defaultStruct.Speaker.Thresholds = default;
        VoiceAssistantBuilder.ValidateOptions(defaultStruct);

        // HighConfidenceThreshold <= max(Wakeup, BargeIn, SingleTalk) is rejected even if greater than other fields.
        var mixedPublic = new VoiceAssistantOptions();
        mixedPublic.Speaker.Thresholds = new VoiceAssistantSpeakerThresholds(2.80f, 3.40f, 3.00f);
        var belowMaxHigh = new AssistantTuning { Speaker = new SpeakerTuning { HighConfidenceThreshold = 3.20f } };
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateTuning(belowMaxHigh, mixedPublic, nameof(belowMaxHigh)));

        var equalMaxHigh = new AssistantTuning { Speaker = new SpeakerTuning { HighConfidenceThreshold = 3.40f } };
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateTuning(equalMaxHigh, mixedPublic, nameof(equalMaxHigh)));

        var aboveAllHigh = new AssistantTuning { Speaker = new SpeakerTuning { HighConfidenceThreshold = 3.50f } };
        VoiceAssistantValidator.ValidateTuning(aboveAllHigh, mixedPublic, nameof(aboveAllHigh));

        // HighConfidenceThreshold <= Threshold (default 3.00) is rejected.
        var lowHigh = new AssistantTuning { Speaker = new SpeakerTuning { HighConfidenceThreshold = 1.50f } };
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateTuning(lowHigh, new VoiceAssistantOptions(), nameof(lowHigh)));

        // Out-of-range Z-score threshold is rejected.
        var tooHigh = new VoiceAssistantOptions();
        tooHigh.Speaker.Thresholds = new VoiceAssistantSpeakerThresholds(25f);
        Assert.Throws<ArgumentException>(() => VoiceAssistantBuilder.ValidateOptions(tooHigh));

        var tooLow = new VoiceAssistantOptions();
        tooLow.Speaker.Thresholds = new VoiceAssistantSpeakerThresholds(-6f);
        Assert.Throws<ArgumentException>(() => VoiceAssistantBuilder.ValidateOptions(tooLow));

        // Implicit default HighConfidenceThreshold (Threshold + 0.80) exceeding 20 is rejected at validation time.
        var implicitOverflow = new VoiceAssistantOptions();
        implicitOverflow.Speaker.Thresholds = new VoiceAssistantSpeakerThresholds(19.50f);
        Assert.Throws<ArgumentException>(() => VoiceAssistantBuilder.ValidateOptions(implicitOverflow));

        // AsNormTopK == 1 is rejected consistently with cohort TopK >= 2 requirement.
        var badTopK = new AssistantTuning { Speaker = new SpeakerTuning { AsNormTopK = 1 } };
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateTuning(badTopK, new VoiceAssistantOptions(), nameof(badTopK)));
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
        options.Speaker.Thresholds = new VoiceAssistantSpeakerThresholds(wakeup, bargeIn, singleTalk);

        // Act & Assert
        Assert.Throws<ArgumentException>(() => VoiceAssistantBuilder.ValidateOptions(options));
    }

    private static async Task SaveTestProfileAsync(FakeSpeakerService speaker, FakeAudioDuplexService duplex, string registryDirectory)
    {
        float[] unit = new float[speaker.EmbeddingDimension];
        unit[0] = 1f;
        var bank = new SpeakerPrototypeBank(unit, [new SpeakerPrototype("p1", unit, 1f), new SpeakerPrototype("p2", unit, 1f)]);
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = bank,
            [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
        };
        SpeakerCaptureDescriptor descriptor = new VoiceBox.Assistant.Modules.AudioFrontend.Adapters.DuplexAssistantAudioFrontend(duplex).SpeakerCapture!;
        var variant = new SpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            SpeakerProfileQuality.Empty);
        var profile = new SpeakerProfile(
            "owner",
            DateTimeOffset.UtcNow,
            SpeakerProfileStore.DescribeProvider(speaker),
            [variant]);
        await SpeakerRegistryStore.UpsertUserAsync(registryDirectory, speaker, new AssistantUserProfile("owner", "Owner"), profile);
    }

    [Fact]
    public void VoiceAssistantOptionsCloner_Clone_IsolatesNestedListsAndCudaTuning()
    {
        var original = new VoiceAssistantOptions
        {
            MinSentenceChars = 12,
            Wakeup = new VoiceAssistantWakeupOptions
            {
                EndConversationKeywords = ["再见"],
            },
            BargeIn = new VoiceAssistantBargeInOptions
            {
                MinDuration = TimeSpan.FromMilliseconds(240),
                DtdModel = new VoiceBox.DTD.RenderAware.Models.RenderAwareDtdOptions
                {
                    Threshold = 0.62f,
                    TargetThreshold = 0.78f,
                    CudaTuning = new CudaExecutionTuning
                    {
                        GpuMemLimitBytes = 1024,
                        AdditionalOptions = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase) { ["k1"] = "v1" },
                    },
                },
            },
            Speaker = new VoiceAssistantSpeakerOptions
            {
                RegistryDirectory = "custom-speakers",
                Thresholds = new VoiceAssistantSpeakerThresholds(2.5f, 3.2f, 2.9f),
            },
        };

        VoiceAssistantOptions cloned = VoiceAssistantOptionsCloner.Clone(original);
        original.Wakeup.EndConversationKeywords.Add("结束");
        original.BargeIn.MinDuration = TimeSpan.FromMilliseconds(500);
        original.BargeIn.DtdModel.Threshold = 0.90f;
        original.BargeIn.DtdModel.CudaTuning!.GpuMemLimitBytes = 2048;
        original.BargeIn.DtdModel.CudaTuning.AdditionalOptions!["k1"] = "mutated";
        original.Speaker.RegistryDirectory = "mutated-speakers";

        Assert.Equal(12, cloned.MinSentenceChars);
        Assert.Equal(["再见"], cloned.Wakeup.EndConversationKeywords);
        Assert.Equal(TimeSpan.FromMilliseconds(240), cloned.BargeIn.MinDuration);
        Assert.Equal(0.62f, cloned.BargeIn.DtdModel.Threshold);
        Assert.Equal(0.78f, cloned.BargeIn.DtdModel.TargetThreshold);
        Assert.Equal(1024, cloned.BargeIn.DtdModel.CudaTuning!.GpuMemLimitBytes);
        Assert.Equal("v1", cloned.BargeIn.DtdModel.CudaTuning.AdditionalOptions!["K1"]);
        Assert.Equal("custom-speakers", cloned.Speaker.RegistryDirectory);
        Assert.Equal(new VoiceAssistantSpeakerThresholds(2.5f, 3.2f, 2.9f), cloned.Speaker.Thresholds);
    }

    [Fact]
    public void UseTuning_NullTuning_ThrowsArgumentNullException()
    {
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder();
        Assert.Throws<ArgumentNullException>(() => builder.UseTuning(null!));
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
