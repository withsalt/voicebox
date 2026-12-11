using System.Reflection;
using VoiceBox.Assistant.Api.Events;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class PublicApiBaselineTests
{
    private static readonly Assembly AssistantAssembly = typeof(VoiceAssistant).Assembly;

    private static readonly string[] PermanentPublicTypes =
    [
        "VoiceBox.Assistant.Api.Configuration.SpeakerConfirmationOptions",
        "VoiceBox.Assistant.Api.Configuration.SpeakerScoringOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantBargeInOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantConversationOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantListeningOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantRenderAlignmentOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantRenderAwareDtdOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantSpeakerOptions",
        "VoiceBox.Assistant.Api.Configuration.VoiceAssistantWakeupOptions",
        "VoiceBox.Assistant.Api.Events.AssistantFaultedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantReplyEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantResponseGeneratedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantStateChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantTextEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantWakeMode",
        "VoiceBox.Assistant.Api.Events.AssistantWakeModeChangedEventArgs",
        "VoiceBox.Assistant.Api.Events.AssistantWakeupDetectedEventArgs",
        "VoiceBox.Assistant.Api.Events.BargeInTriggerSource",
        "VoiceBox.Assistant.Api.Events.BargeInValidationEventArgs",
        "VoiceBox.Assistant.Api.Events.BargeInValidationKind",
        "VoiceBox.Assistant.Api.Events.UserSpeakingEventArgs",
        "VoiceBox.Assistant.Api.Events.UserSpokeEventArgs",
        "VoiceBox.Assistant.Api.Playback.SpeechEnqueueResult",
        "VoiceBox.Assistant.Api.Playback.SpeechPlaybackQueuePosition",
        "VoiceBox.Assistant.Api.State.AssistantState",
        "VoiceBox.Assistant.Composition.Builder.VoiceAssistantBuilder",
        "VoiceBox.Assistant.Composition.Exceptions.AssistantCompositionException",
        "VoiceBox.Assistant.Modules.AudioFrontend.Adapters.SpeakerCaptureFrameFactory",
        "VoiceBox.Assistant.Modules.AudioFrontend.Models.SpeakerCaptureDescriptor",
        "VoiceBox.Assistant.Modules.AudioFrontend.Models.SpeakerCaptureFrame",
        "VoiceBox.Assistant.Modules.Speaker.Models.OwnerSpeakerProfile",
        "VoiceBox.Assistant.Modules.Speaker.Models.OwnerSpeakerProfileQuality",
        "VoiceBox.Assistant.Modules.Speaker.Models.OwnerSpeakerProfileVariant",
        "VoiceBox.Assistant.Modules.Speaker.Models.SpeakerProfileProvider",
        "VoiceBox.Assistant.Modules.Speaker.Models.SpeakerPrototype",
        "VoiceBox.Assistant.Modules.Speaker.Models.SpeakerPrototypeBank",
        "VoiceBox.Assistant.Modules.Speaker.Models.SpeakerPurposeBank",
        "VoiceBox.Assistant.Modules.Speaker.Models.SpeakerWindowQuality",
        "VoiceBox.Assistant.Modules.Speaker.Policies.SpeakerEmbeddingMath",
        "VoiceBox.Assistant.Modules.Speaker.Policies.SpeakerWindowQualityEvaluator",
        "VoiceBox.Assistant.Modules.Speaker.Profiles.SpeakerProfileStore",
        "VoiceBox.Assistant.VoiceAssistant",
    ];

    [Fact]
    public void ExportedTypes_MatchFrozenPublicApiBaseline()
    {
        string[] actual = AssistantAssembly.GetExportedTypes().Select(static t => t.FullName!).OrderBy(static n => n, StringComparer.Ordinal).ToArray();
        string[] expected = PermanentPublicTypes.OrderBy(static n => n, StringComparer.Ordinal).ToArray();
        Assert.Equal(expected, actual);
    }

    [Fact]
    public void VoiceAssistant_PreservesReservedPublicCapabilitiesAndEvents()
    {
        Type facade = typeof(VoiceAssistant);
        MethodInfo[] enqueueMethods = facade.GetMethods(BindingFlags.Public | BindingFlags.Instance).Where(static m => m.Name == nameof(VoiceAssistant.EnqueueSpeechAsync)).ToArray();

        Assert.Equal(2, enqueueMethods.Length);
        Assert.NotNull(facade.GetMethod(nameof(VoiceAssistant.StopCurrentSpeechPlayback), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.UserSpeaking), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.UserSpoke), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.StateChanged), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.BargeInValidation), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.WakeModeChanged), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.WakeupDetected), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.AssistantText), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.AssistantResponseGenerated), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.AssistantReplied), BindingFlags.Public | BindingFlags.Instance));
        Assert.NotNull(facade.GetEvent(nameof(VoiceAssistant.Faulted), BindingFlags.Public | BindingFlags.Instance));

        // BargeInValidationKind.Rejected must remain in the public enum for Demo & Benchmark source compatibility.
        Assert.True(Enum.IsDefined(BargeInValidationKind.Heard));
        Assert.True(Enum.IsDefined(BargeInValidationKind.Accepted));
        Assert.True(Enum.IsDefined(BargeInValidationKind.Rejected));
    }
}
