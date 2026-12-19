using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Composition.Wiring.Models;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.WakeupService;

namespace VoiceBox.Assistant.Composition.Configuration;

internal static class VoiceAssistantCompositionValidator
{
    private const string RequiredSpeakerConditioningServiceType = "VoiceBox.Speaker.WeSpeaker.WeSpeakerService";
    private const string RequiredSpeakerConditioningAssemblyName = "VoiceBox.Speaker.WeSpeaker";

    public static SpeakerPurposeSet Validate(VoiceAssistantBuildContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        VoiceAssistantOptions options = context.Options;
        VoiceAssistantOptionsValidator.Validate(options, nameof(options));
        ValidateAudioFormat(context.Audio);
        SpeakerPurposeSet effectivePurposes = ResolveSpeakerPurposes(options, context.SpeakerPurposesOverride);
        ValidateOptionalCapabilities(context.Audio, options, context.Wakeup, context.Speaker, effectivePurposes);
        return effectivePurposes;
    }

    private static void ValidateAudioFormat(IAssistantAudioFrontend audio)
    {
        IAssistantAudioInput input = audio.Input;
        IAssistantAudioOutput output = audio.Output;
        if (input.SampleRate == 0 || input.ChannelCount == 0 || output.SampleRate == 0 || output.ChannelCount == 0)
            throw new AssistantCompositionException("VBX-COMP-005", "Audio capture and playback must declare non-zero sample rate and channel count.");

        if (!audio.SupportsSimultaneousCapturePlayback &&
            (input.SampleRate != output.SampleRate || input.ChannelCount != output.ChannelCount || input.SampleFormat != output.SampleFormat))
        {
            throw new AssistantCompositionException("VBX-COMP-006", "Split audio capture and playback formats must match before Runtime startup.");
        }
    }

    private static SpeakerPurposeSet ResolveSpeakerPurposes(VoiceAssistantOptions options, SpeakerPurposeSet? @override)
        => options.Speaker.Confirmation?.Enable == true
            ? @override is { } configured
                ? new SpeakerPurposeSet(configured.Wakeup && options.Wakeup.Enable, configured.BargeInCommand && options.BargeIn.Enable, configured.SingleTalk)
                : new SpeakerPurposeSet(Wakeup: options.Wakeup.Enable, BargeInCommand: options.BargeIn.Enable, SingleTalk: true)
            : SpeakerPurposeSet.None;

    private static void ValidateOptionalCapabilities(
        IAssistantAudioFrontend audio,
        VoiceAssistantOptions options,
        IWakeupService? wakeup,
        ISpeakerService? speaker,
        SpeakerPurposeSet effectivePurposes)
    {
        if (options.Speaker.Confirmation?.Enable == true)
        {
            if (speaker is null)
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-004",
                    "Speaker.Confirmation.Enable requires owner-speaker verification but no typed ISpeakerService registration was provided.");
            }
            if (!audio.SupportsSpeakerCaptureTimeline || audio.SpeakerCapture is null)
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-013",
                    "Online speaker verification requires the identity capture tap "
                    + "(after the capture processor, before any independent DNR) with its own source timeline; "
                    + "the selected audio frontend does not provide it.");
            }
            if (effectivePurposes.Any)
                VoiceAssistantOptionsValidator.ValidateSpeakerGeometry(options, speaker, effectivePurposes, "options");
        }

        if (options.BargeIn.IsSpeakerConditioningEnabled && !IsWeSpeakerService(speaker))
        {
            string actual = speaker is null ? "<none>" : speaker.GetType().FullName ?? speaker.GetType().Name;
            throw new AssistantCompositionException(
                "VBX-COMP-014",
                $"BargeIn.EnableSpeakerConditioning requires VoiceBox.Speaker.WeSpeaker ({RequiredSpeakerConditioningServiceType}), got '{actual}'.");
        }

        if (options.BargeIn.Enable &&
            (!audio.SupportsSimultaneousCapturePlayback || !audio.SupportsRenderReference || !audio.SupportsProcessedCaptureTimeline))
        {
            throw new AssistantCompositionException(
                "VBX-COMP-008",
                "Barge-in requires simultaneous capture/playback, render reference, and processed capture timeline.");
        }

        if (wakeup is not null && !audio.SupportsProcessedCaptureTimeline)
            throw new AssistantCompositionException("VBX-COMP-009", "Wakeup requires the declared processed capture timeline.");
    }

    private static bool IsWeSpeakerService(ISpeakerService? speaker)
    {
        if (speaker is null)
            return false;

        Type type = speaker.GetType();
        return string.Equals(type.FullName, RequiredSpeakerConditioningServiceType, StringComparison.Ordinal) &&
            string.Equals(type.Assembly.GetName().Name, RequiredSpeakerConditioningAssemblyName, StringComparison.Ordinal);
    }
}
