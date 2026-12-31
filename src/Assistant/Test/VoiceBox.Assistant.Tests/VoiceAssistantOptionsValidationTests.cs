using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Core.Onnx;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class VoiceAssistantOptionsValidationTests
{
    [Fact]
    public void ValidateAllOptions_DefaultsAndValidBoundaries_ReturnNoException()
    {
        // Arrange
        var options = new VoiceAssistantOptions();
        options.BargeIn.MinDuration = TimeSpan.FromMilliseconds(1);
        options.BargeIn.DtdModel.Threshold = 0.5f;
        options.BargeIn.DtdModel.TargetThreshold = 0.99f;
        options.BargeIn.DtdModel.ThreadCount = 0;

        // Act
        Exception? optionsEx = Record.Exception(() => VoiceAssistantValidator.ValidateAllOptions(options, nameof(options)));
        Exception? tuningEx = Record.Exception(() => VoiceAssistantValidator.ValidateAllTuning(AssistantTuning.Default, options, nameof(options)));

        // Assert
        Assert.Null(optionsEx);
        Assert.Null(tuningEx);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(-1)]
    public void ValidateAllOptions_BargeInMinDurationZeroOrNegative_ThrowsArgumentExceptionWithParamName(int minDurationMs)
    {
        // Arrange
        var options = new VoiceAssistantOptions();
        options.BargeIn.MinDuration = TimeSpan.FromMilliseconds(minDurationMs);

        // Act
        ArgumentException ex = Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateAllOptions(options, nameof(options)));

        // Assert
        Assert.Equal(nameof(options), ex.ParamName);
        Assert.Contains("BargeIn.MinDuration", ex.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(0f)]
    [InlineData(1f)]
    [InlineData(-0.1f)]
    [InlineData(1.2f)]
    [InlineData(float.NaN)]
    [InlineData(float.PositiveInfinity)]
    public void ValidateAllOptions_DtdModelTargetThresholdOutOfOpenUnitInterval_ThrowsArgumentException(float targetThreshold)
    {
        // Arrange
        var options = new VoiceAssistantOptions();
        options.BargeIn.DtdModel.TargetThreshold = targetThreshold;

        // Act
        ArgumentException ex = Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateAllOptions(options, nameof(options)));

        // Assert
        Assert.Equal(nameof(options), ex.ParamName);
        Assert.Contains("TargetThreshold", ex.Message, StringComparison.Ordinal);
    }

    [Fact]
    public void ValidateAllOptions_DtdModelNegativeThreadCount_ThrowsArgumentException()
    {
        // Arrange
        var options = new VoiceAssistantOptions();
        options.BargeIn.DtdModel.ThreadCount = -1;

        // Act
        ArgumentException ex = Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateAllOptions(options, nameof(options)));

        // Assert
        Assert.Equal(nameof(options), ex.ParamName);
        Assert.Contains("ThreadCount", ex.Message, StringComparison.Ordinal);
    }

    [Theory]
    [InlineData(true, false, false)]
    [InlineData(false, true, false)]
    [InlineData(false, false, true)]
    public void ValidateEnabledOptions_ValidatesOnlyEnabledOptionalCapabilities(bool wakeupEnabled, bool bargeInEnabled, bool speakerEnabled)
    {
        // Arrange: Keep the single enabled optional section valid while poisoning both disabled optional sections.
        var validEnabledWithPoisonedDisabled = new VoiceAssistantOptions();
        if (!wakeupEnabled)
            validEnabledWithPoisonedDisabled.Wakeup.PreRoll = TimeSpan.FromSeconds(-5);
        if (!bargeInEnabled)
            validEnabledWithPoisonedDisabled.BargeIn.MinDuration = TimeSpan.Zero;
        if (!speakerEnabled)
            validEnabledWithPoisonedDisabled.Speaker.RegistryDirectory = "   ";

        // Act & Assert: Disabled sections must be skipped even when poisoned.
        Exception? skippedEx = Record.Exception(() => VoiceAssistantValidator.ValidateEnabledOptions(
            validEnabledWithPoisonedDisabled,
            nameof(validEnabledWithPoisonedDisabled),
            wakeupEnabled,
            bargeInEnabled,
            speakerEnabled));
        Assert.Null(skippedEx);

        // Arrange & Act & Assert: Poisoning the enabled section must fail fast.
        if (wakeupEnabled)
            validEnabledWithPoisonedDisabled.Wakeup.PreRoll = TimeSpan.FromSeconds(-5);
        if (bargeInEnabled)
            validEnabledWithPoisonedDisabled.BargeIn.MinDuration = TimeSpan.Zero;
        if (speakerEnabled)
            validEnabledWithPoisonedDisabled.Speaker.RegistryDirectory = "   ";

        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateEnabledOptions(
            validEnabledWithPoisonedDisabled,
            nameof(validEnabledWithPoisonedDisabled),
            wakeupEnabled,
            bargeInEnabled,
            speakerEnabled));
    }

    [Theory]
    [InlineData(true, false)]
    [InlineData(false, true)]
    public void ValidateEnabledTuning_SkipsDisabledOptionalTuningAndValidatesEnabled(bool bargeInEnabled, bool speakerEnabled)
    {
        // Arrange: Keep enabled tuning valid while poisoning the disabled tuning section.
        var options = new VoiceAssistantOptions();
        var tuning = new AssistantTuning
        {
            BargeIn = bargeInEnabled ? new BargeInTuning() : new BargeInTuning { SpeakerImpostorRejectThreshold = 2f },
            Speaker = speakerEnabled ? new SpeakerTuning() : new SpeakerTuning { AsNormTopK = 1 },
        };

        // Act & Assert: Disabled tuning section is skipped.
        Exception? skippedEx = Record.Exception(() =>
            VoiceAssistantValidator.ValidateEnabledTuning(tuning, options, nameof(tuning), bargeInEnabled, speakerEnabled));
        Assert.Null(skippedEx);

        // Poison the enabled section and verify it throws.
        var poisonedEnabled = new AssistantTuning
        {
            BargeIn = bargeInEnabled ? new BargeInTuning { SpeakerImpostorRejectThreshold = 2f } : new BargeInTuning(),
            Speaker = speakerEnabled ? new SpeakerTuning { AsNormTopK = 1 } : new SpeakerTuning(),
        };
        Assert.Throws<ArgumentException>(() =>
            VoiceAssistantValidator.ValidateEnabledTuning(poisonedEnabled, options, nameof(poisonedEnabled), bargeInEnabled, speakerEnabled));
    }

    [Fact]
    public void ValidateAllTuning_InvalidSpeakerAndBargeInTuning_ThrowsArgumentException()
    {
        // Arrange
        var options = new VoiceAssistantOptions();
        options.Speaker.Thresholds = new VoiceAssistantSpeakerThresholds(19.5f);
        var badBargeInOrder = new AssistantTuning
        {
            BargeIn = new BargeInTuning
            {
                SpeakerImpostorRejectThreshold = 0.6f,
                SpeakerSpeculativeDuckThreshold = 0.4f,
                SpeakerFastConfirmThreshold = 0.8f,
            },
        };
        var badTopK = new AssistantTuning { Speaker = new SpeakerTuning { AsNormTopK = 1 } };

        // Act & Assert
        ArgumentException highConfEx = Assert.Throws<ArgumentException>(() =>
            VoiceAssistantValidator.ValidateAllTuning(AssistantTuning.Default, options, nameof(options)));
        Assert.Contains("high-confidence", highConfEx.Message, StringComparison.OrdinalIgnoreCase);

        var validOptions = new VoiceAssistantOptions();
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateAllTuning(badBargeInOrder, validOptions, nameof(validOptions)));
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateAllTuning(badTopK, validOptions, nameof(validOptions)));
    }

    [Fact]
    public void SpeakerOptions_ResolveRegistryDirectoryAndThresholdsRecordSemantics_WorkCorrectly()
    {
        // Arrange
        var speakerOptions = new VoiceAssistantSpeakerOptions { RegistryDirectory = Path.Combine("rel", "speakers") };
        var single = new VoiceAssistantSpeakerThresholds(2.75f);
        VoiceAssistantSpeakerThresholds modified = single with { BargeIn = 3.25f };

        // Act
        string resolved = speakerOptions.ResolveRegistryDirectory();
        speakerOptions.RegistryDirectory = "   ";

        // Assert
        Assert.Equal(Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "rel", "speakers")), resolved);
        Assert.Throws<InvalidOperationException>(() => speakerOptions.ResolveRegistryDirectory());
        Assert.Equal(2.75f, single.Wakeup);
        Assert.Equal(2.75f, single.BargeIn);
        Assert.Equal(2.75f, single.SingleTalk);
        Assert.Equal(3.25f, modified.BargeIn);
        Assert.Equal(2.75f, modified.Wakeup);
        Assert.NotEqual(single, modified);
    }

    [Fact]
    public void OptionsCloner_DeepClonesGetterOnlySubOptionsAndCudaTuningWithoutCrossMutation()
    {
        // Arrange
        var original = new VoiceAssistantOptions
        {
            MinSentenceChars = 12,
            TtsVoice = "zh-CN",
            TtsSpeed = 1.15f,
        };
        original.Wakeup.EndConversationKeywords.Add("自定义结束");
        original.BargeIn.MinDuration = TimeSpan.FromMilliseconds(220);
        original.BargeIn.DtdModel.Threshold = 0.62f;
        original.BargeIn.DtdModel.CudaTuning = new CudaExecutionTuning
        {
            GpuMemLimitBytes = 1024,
            AdditionalOptions = new Dictionary<string, string>(StringComparer.Ordinal) { ["k"] = "v1" },
        };
        original.Speaker.Thresholds = new VoiceAssistantSpeakerThresholds(2.5f, 3.1f, 2.8f);
        original.Users.AllowContinuousConversationSwitch = false;
        original.Users.DefaultUser = new AssistantUserProfile("u1", "Alice", attributes: new Dictionary<string, string> { ["tier"] = "vip" });

        // Act
        VoiceAssistantOptions clone = VoiceAssistantOptionsCloner.Clone(original);
        original.Wakeup.EndConversationKeywords.Clear();
        original.BargeIn.MinDuration = TimeSpan.FromMilliseconds(400);
        original.BargeIn.DtdModel.Threshold = 0.40f;
        original.BargeIn.DtdModel.CudaTuning.AdditionalOptions["k"] = "mutated";
        original.Speaker.Thresholds = new VoiceAssistantSpeakerThresholds(5.0f);
        original.Users.AllowContinuousConversationSwitch = true;

        // Assert
        Assert.NotSame(original.Wakeup, clone.Wakeup);
        Assert.NotSame(original.BargeIn, clone.BargeIn);
        Assert.NotSame(original.BargeIn.DtdModel, clone.BargeIn.DtdModel);
        Assert.NotSame(original.BargeIn.DtdModel.CudaTuning, clone.BargeIn.DtdModel.CudaTuning);
        Assert.Equal("v1", clone.BargeIn.DtdModel.CudaTuning!.AdditionalOptions!["k"]);
        Assert.NotSame(original.Speaker, clone.Speaker);
        Assert.NotSame(original.Users, clone.Users);
        Assert.Contains("自定义结束", clone.Wakeup.EndConversationKeywords);
        Assert.Equal(TimeSpan.FromMilliseconds(220), clone.BargeIn.MinDuration);
        Assert.Equal(0.62f, clone.BargeIn.DtdModel.Threshold);
        Assert.Equal(new VoiceAssistantSpeakerThresholds(2.5f, 3.1f, 2.8f), clone.Speaker.Thresholds);
        Assert.False(clone.Users.AllowContinuousConversationSwitch);
        Assert.Equal("vip", clone.Users.DefaultUser.Attributes["tier"]);
    }

    [Fact]
    public void AssistantUserProfile_NormalizationAndValueEquality_MatchNormalizedFields()
    {
        // Arrange
        var p1 = new AssistantUserProfile(
            "alice_01",
            "  Alice  ",
            role: "  owner ",
            ttsVoice: "   ",
            ttsSpeed: 1.1f,
            attributes: new Dictionary<string, string> { [" k "] = " v " });
        var p2 = new AssistantUserProfile(
            "alice_01",
            "Alice",
            role: "owner",
            ttsVoice: null,
            ttsSpeed: 1.1f,
            attributes: new Dictionary<string, string> { ["k"] = "v" });

        // Assert
        Assert.Equal("Alice", p1.DisplayName);
        Assert.Equal("owner", p1.Role);
        Assert.Null(p1.TtsVoice);
        Assert.Equal("v", p1.Attributes["k"]);
        Assert.Equal(p1, p2);
        Assert.Equal(p1.GetHashCode(), p2.GetHashCode());
    }

    [Theory]
    [InlineData("..", "Invalid", null)]
    [InlineData("alice", "   ", null)]
    [InlineData("alice", "Alice", 0f)]
    [InlineData("alice", "Alice", float.NaN)]
    public void AssistantUserProfile_InvalidInputs_ThrowArgumentException(string userId, string displayName, float? ttsSpeed)
    {
        // Act & Assert
        Assert.Throws<ArgumentException>(() => new AssistantUserProfile(userId, displayName, ttsSpeed: ttsSpeed));
    }

    [Fact]
    public void AssistantCompositionException_PreservesCodeAndRejectsBlankCode()
    {
        // Arrange & Act
        var ex = new AssistantCompositionException("VBX-COMP-002", "Duplicate registration.");

        // Assert
        Assert.Equal("VBX-COMP-002", ex.Code);
        Assert.Equal("Duplicate registration.", ex.Message);
        Assert.Throws<ArgumentException>(() => new AssistantCompositionException(" ", "msg"));
    }

    [Theory]
    [InlineData(-1)]
    [InlineData(5001)]
    public void ValidateAllTuning_InvalidRenderAlignmentMaxTrackedDelayMs_ThrowsArgumentException(int invalidDelayMs)
    {
        // Arrange
        var options = new VoiceAssistantOptions();
        var tuning = new AssistantTuning
        {
            BargeIn = new BargeInTuning
            {
                RenderAlignment = new RenderAlignmentTuning { MaxTrackedDelayMs = invalidDelayMs },
            },
        };

        // Act & Assert
        Assert.Throws<ArgumentException>(() => VoiceAssistantValidator.ValidateAllTuning(tuning, options, nameof(tuning)));
    }
}
