using System.Reflection;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class PublicApiBaselineTests
{
    private static readonly Assembly AssistantAssembly = typeof(VoiceAssistant).Assembly;

    private static readonly string[] PermanentPublicTypes =
    [
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantBargeInOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantSpeakerOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantSpeakerThresholds",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantUserOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantWakeupOptions",
        "VoiceBox.Assistant.Api.Events.ActiveUserChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantFaultedEventArgs",
        "VoiceBox.Assistant.Api.Events.ResponsePlayedEventArgs",
        "VoiceBox.Assistant.Api.Events.ResponseGeneratedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantStateChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.ResponseTextDeltaEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantWakeMode",
        "VoiceBox.Assistant.Api.Events.AssistantWakeModeChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantWakeupDetectedEventArgs",
        "VoiceBox.Assistant.Api.Events.BargeInStateChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.BargeInStage",
        "VoiceBox.Assistant.Api.Events.SpeakerRejectedEventArgs",
        "VoiceBox.Assistant.Api.Events.UserSpeakingEventArgs",
        "VoiceBox.Assistant.Api.Events.UserSpokeEventArgs",
        "VoiceBox.Assistant.Api.Playback.SpeechPlaybackHandle",
        "VoiceBox.Assistant.Api.Playback.SpeechQueuePosition",
        "VoiceBox.Assistant.Api.State.AssistantState",
        "VoiceBox.Assistant.Api.Users.ActiveUserChangeReason",
        "VoiceBox.Assistant.Api.Users.AssistantUserIdentity",
        "VoiceBox.Assistant.Api.Users.AssistantUserProfile",
        "VoiceBox.Assistant.Api.Users.SpeakerRejectionReason",
        "VoiceBox.Assistant.Api.Users.SpeakerRejectionStage",
        "VoiceBox.Assistant.Composition.Builder.VoiceAssistantBuilder",
        "VoiceBox.Assistant.Composition.Exceptions.AssistantCompositionException",
        "VoiceBox.Assistant.VoiceAssistant",
    ];

    [Fact]
    public void ExportedTypes_MatchCleanPublicApiBaseline()
    {
        string[] actual = AssistantAssembly.GetExportedTypes().Select(static t => t.FullName!).OrderBy(static n => n, StringComparer.Ordinal).ToArray();
        string[] expected = PermanentPublicTypes.OrderBy(static n => n, StringComparer.Ordinal).ToArray();
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void VoiceAssistant_PreservesPublicCapabilitiesAndEvents()
    {
        Type facade = typeof(VoiceAssistant);
        MethodInfo[] enqueueMethods = facade.GetMethods(BindingFlags.Public | BindingFlags.Instance).Where(static m => m.Name == nameof(VoiceAssistant.EnqueueSpeechAsync)).ToArray();

        Assert.Single(enqueueMethods);
        Assert.NotNull(facade.GetMethod(nameof(VoiceAssistant.StopCurrentSpeech), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.UserSpeaking), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.UserSpoke), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.StateChanged), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.BargeInStateChanged), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.WakeModeChanged), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.WakeupDetected), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.ResponseTextDelta), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.ResponseGenerated), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.ResponsePlayed), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.ActiveUserChanged), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.SpeakerRejected), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.Faulted), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetProperty(nameof(VoiceAssistant.ActiveUser), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetProperty(nameof(VoiceAssistant.RegisteredUsers), BindingFlags.Public | BindingFlags.Instance));

        Assert.True(Enum.IsDefined(BargeInStage.Heard));
        Assert.True(Enum.IsDefined(BargeInStage.Accepted));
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
        Assert.Empty(nonPublicFields);
        Assert.Empty(nonPublicMethods);
        Assert.Empty(nonPublicConstructors);
        Assert.Empty(nonPublicNestedTypes);
    }
}
