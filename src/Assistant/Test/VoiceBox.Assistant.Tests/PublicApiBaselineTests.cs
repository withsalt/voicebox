using System.Reflection;
using System.Runtime.CompilerServices;
using System.Text;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class PublicApiBaselineTests
{
    private static readonly Assembly AssistantAssembly = typeof(AssistantState).Assembly;

    /// <summary>
    /// Full exported public contract baseline (32 types: 29 Api.* + 3 root types).
    /// </summary>
    private static readonly string[] ExpectedPublicTypes =
    [
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantBargeInOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantSpeakerOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantSpeakerThresholds",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantUserOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantWakeupOptions",
        "VoiceBox.Assistant.Api.Events.ActiveUserChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantFaultedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantStateChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantWakeModeChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantWakeupDetectedEventArgs",
        "VoiceBox.Assistant.Api.Events.BargeInAcceptReason",
        "VoiceBox.Assistant.Api.Events.BargeInStage",
        "VoiceBox.Assistant.Api.Events.BargeInStateChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.ResponseGeneratedEventArgs",
        "VoiceBox.Assistant.Api.Events.ResponsePlayedEventArgs",
        "VoiceBox.Assistant.Api.Events.ResponseTextDeltaEventArgs",
        "VoiceBox.Assistant.Api.Events.SpeakerRejectedEventArgs",
        "VoiceBox.Assistant.Api.Events.UserSpeakingEventArgs",
        "VoiceBox.Assistant.Api.Events.UserSpokeEventArgs",
        "VoiceBox.Assistant.Api.Playback.SpeechPlaybackHandle",
        "VoiceBox.Assistant.Api.Playback.SpeechQueuePosition",
        "VoiceBox.Assistant.Api.State.AssistantState",
        "VoiceBox.Assistant.Api.State.AssistantWakeMode",
        "VoiceBox.Assistant.Api.Users.ActiveUserChangeReason",
        "VoiceBox.Assistant.Api.Users.AssistantUserIdentity",
        "VoiceBox.Assistant.Api.Users.AssistantUserProfile",
        "VoiceBox.Assistant.Api.Users.SpeakerRejectionReason",
        "VoiceBox.Assistant.Api.Users.SpeakerRejectionStage",
        "VoiceBox.Assistant.AssistantCompositionException",
        "VoiceBox.Assistant.VoiceAssistant",
        "VoiceBox.Assistant.VoiceAssistantBuilder",
    ];

    [Fact]
    public void ExportedTypes_MatchCleanPublicApiBaseline()
    {
        // Act
        string[] actual = AssistantAssembly.GetExportedTypes().Select(static t => t.FullName!).OrderBy(static n => n, StringComparer.Ordinal).ToArray();
        string[] expected = ExpectedPublicTypes.OrderBy(static n => n, StringComparer.Ordinal).ToArray();

        // Assert
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void ApprovedPublicApiCleanups_EnforceExactTypesInitSemanticsAndEnumNumericValues()
    {
        // Arrange
        Type thresholdsType = typeof(VoiceAssistantSpeakerThresholds);
        Type optionsType = typeof(VoiceAssistantOptions);
        Type exceptionType = typeof(AssistantCompositionException);

        // Act
        MethodInfo? printMembers = thresholdsType.GetMethod("PrintMembers", BindingFlags.Instance | BindingFlags.NonPublic, [typeof(StringBuilder)]);
        PropertyInfo reasonProp = typeof(BargeInStateChangedEventArgs).GetProperty(nameof(BargeInStateChangedEventArgs.Reason))!;
        PropertyInfo codeProp = exceptionType.GetProperty(nameof(AssistantCompositionException.Code))!;

        // Assert: VoiceAssistantSpeakerThresholds is a readonly record struct with init-only properties.
        Assert.True(thresholdsType.IsValueType);
        Assert.True(thresholdsType.IsDefined(typeof(IsReadOnlyAttribute), inherit: false));
        Assert.Contains(typeof(IEquatable<VoiceAssistantSpeakerThresholds>), thresholdsType.GetInterfaces());
        Assert.Equal(typeof(bool), printMembers?.ReturnType);
        Assert.True(printMembers?.IsPrivate);
        string[] thresholdProperties =
        [
            nameof(VoiceAssistantSpeakerThresholds.Wakeup),
            nameof(VoiceAssistantSpeakerThresholds.BargeIn),
            nameof(VoiceAssistantSpeakerThresholds.SingleTalk),
        ];
        foreach (string propName in thresholdProperties)
        {
            MethodInfo setter = thresholdsType.GetProperty(propName)!.SetMethod!;
            Assert.Contains(typeof(IsExternalInit), setter.ReturnParameter.GetRequiredCustomModifiers());
        }
        Assert.True(typeof(VoiceAssistantSpeakerOptions).GetProperty(nameof(VoiceAssistantSpeakerOptions.Thresholds))!.CanWrite);

        // VoiceAssistantOptions nested sections are getter-only.
        Assert.False(optionsType.GetProperty(nameof(VoiceAssistantOptions.Wakeup))!.CanWrite);
        Assert.False(optionsType.GetProperty(nameof(VoiceAssistantOptions.BargeIn))!.CanWrite);
        Assert.False(optionsType.GetProperty(nameof(VoiceAssistantOptions.Speaker))!.CanWrite);
        Assert.False(optionsType.GetProperty(nameof(VoiceAssistantOptions.Users))!.CanWrite);

        // ActiveUserChangeReason omits BackgroundMessage while preserving existing numeric values (IdleReset == 5).
        Assert.Equal(5, Enum.GetValues<ActiveUserChangeReason>().Length);
        Assert.DoesNotContain("BackgroundMessage", Enum.GetNames<ActiveUserChangeReason>(), StringComparer.Ordinal);
        Assert.Equal(0, (int)ActiveUserChangeReason.Initialized);
        Assert.Equal(1, (int)ActiveUserChangeReason.Wakeup);
        Assert.Equal(2, (int)ActiveUserChangeReason.SingleTalk);
        Assert.Equal(3, (int)ActiveUserChangeReason.BargeIn);
        Assert.Equal(5, (int)ActiveUserChangeReason.IdleReset);

        // AssistantCompositionException is sealed InvalidOperationException in root namespace with read-only Code; AssistantWakeMode in Api.State.
        Assert.True(exceptionType.IsSealed);
        Assert.Equal(typeof(InvalidOperationException), exceptionType.BaseType);
        Assert.Equal("VoiceBox.Assistant", exceptionType.Namespace);
        Assert.Equal(typeof(string), codeProp.PropertyType);
        Assert.False(codeProp.CanWrite);
        Assert.Equal("VoiceBox.Assistant.Api.State", typeof(AssistantWakeMode).Namespace);
        Assert.Equal(3, Enum.GetValues<AssistantWakeMode>().Length);
        Assert.Equal(0, (int)AssistantWakeMode.Disabled);
        Assert.Equal(1, (int)AssistantWakeMode.WaitingForWakeWord);
        Assert.Equal(2, (int)AssistantWakeMode.ContinuousConversation);

        // BargeInStateChangedEventArgs.Reason is nullable BargeInAcceptReason? with exact values.
        Assert.Equal(typeof(BargeInAcceptReason?), reasonProp.PropertyType);
        Assert.Equal(2, Enum.GetValues<BargeInAcceptReason>().Length);
        Assert.Equal(0, (int)BargeInAcceptReason.SpeakerMatch);
        Assert.Equal(1, (int)BargeInAcceptReason.AudioConfirmed);

        // API #1: AddSpeakerVerification tightened to IStreamingSpeakerService.
        MethodInfo addSpeaker = typeof(VoiceAssistantBuilder).GetMethod(nameof(VoiceAssistantBuilder.AddSpeakerVerification))!;
        Assert.Equal(typeof(VoiceBox.Core.Services.SpeakerService.IStreamingSpeakerService), addSpeaker.GetParameters()[0].ParameterType);

        // API #5: VoiceAssistant.StopAsync accepts optional CancellationToken = default.
        MethodInfo stopAsync = typeof(VoiceAssistant).GetMethod(nameof(VoiceAssistant.StopAsync))!;
        ParameterInfo[] stopParams = stopAsync.GetParameters();
        Assert.Single(stopParams);
        Assert.Equal(typeof(CancellationToken), stopParams[0].ParameterType);
        Assert.True(stopParams[0].HasDefaultValue);

        // API #7: VoiceAssistant and VoiceAssistantBuilder reside in root namespace VoiceBox.Assistant.
        Assert.Equal("VoiceBox.Assistant", typeof(VoiceAssistant).Namespace);
        Assert.Equal("VoiceBox.Assistant", typeof(VoiceAssistantBuilder).Namespace);
    }

    [Theory]
    [InlineData(typeof(VoiceAssistantOptions))]
    [InlineData(typeof(VoiceAssistantBargeInOptions))]
    [InlineData(typeof(VoiceAssistantSpeakerOptions))]
    [InlineData(typeof(VoiceAssistantSpeakerThresholds))]
    [InlineData(typeof(VoiceAssistantUserOptions))]
    [InlineData(typeof(VoiceAssistantWakeupOptions))]
    public void PublicConfigurationOptions_ExposeZeroInternalMembers(Type optionsType)
    {
        const BindingFlags nonPublicDeclared = BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
        const BindingFlags publicDeclared = BindingFlags.Public | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

        PropertyInfo[] nonPublicProperties = optionsType.GetProperties(nonPublicDeclared);
        PropertyInfo[] propertiesWithNonPublicAccessor = optionsType.GetProperties(publicDeclared)
            .Where(static p => p.GetAccessors(nonPublic: true).Any(static a => !a.IsPublic))
            .ToArray();
        EventInfo[] nonPublicEvents = optionsType.GetEvents(nonPublicDeclared);
        FieldInfo[] nonPublicFields = optionsType.GetFields(nonPublicDeclared)
            .Where(static f => !f.IsDefined(typeof(CompilerGeneratedAttribute), inherit: false))
            .ToArray();
        MethodInfo[] nonPublicMethods = optionsType.GetMethods(nonPublicDeclared)
            .Where(static m => !m.IsSpecialName && !m.IsDefined(typeof(CompilerGeneratedAttribute), inherit: false))
            .ToArray();
        ConstructorInfo[] nonPublicConstructors = optionsType.GetConstructors(nonPublicDeclared)
            .Where(static c => !c.IsStatic)
            .ToArray();
        Type[] nonPublicNestedTypes = optionsType.GetNestedTypes(nonPublicDeclared);

        Assert.Empty(nonPublicProperties);
        Assert.Empty(propertiesWithNonPublicAccessor);
        Assert.Empty(nonPublicEvents);
        Assert.Empty(nonPublicFields);
        Assert.Empty(nonPublicMethods);
        Assert.Empty(nonPublicConstructors);
        Assert.Empty(nonPublicNestedTypes);
    }
}
