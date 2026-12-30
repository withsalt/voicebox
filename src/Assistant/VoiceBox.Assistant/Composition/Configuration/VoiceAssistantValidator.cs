using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Composition.Wiring.Models;
using VoiceBox.Assistant.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.WakeupService;

namespace VoiceBox.Assistant.Composition.Configuration;

internal static class VoiceAssistantValidator
{
    public static void ValidateOptions(VoiceAssistantOptions options, string optionsParameterName)
    {
        ArgumentNullException.ThrowIfNull(options);

        if (options.MinSentenceChars < 1)
            throw new ArgumentException("MinSentenceChars must be >= 1.", optionsParameterName);
        if (options.PlaybackTailBufferMs < 0)
            throw new ArgumentException("PlaybackTailBufferMs must be >= 0.", optionsParameterName);
        if (options.PlaybackPrerollMs < 0)
            throw new ArgumentException("PlaybackPrerollMs must be >= 0.", optionsParameterName);
        if (options.TtsSpeed is { } ttsSpeed && (!float.IsFinite(ttsSpeed) || ttsSpeed <= 0))
            throw new ArgumentException("TtsSpeed must be null, finite, and > 0.", optionsParameterName);
        if (options.ContinuousConversationIdleTimeout < TimeSpan.Zero)
            throw new ArgumentException("ContinuousConversationIdleTimeout must be >= TimeSpan.Zero.", optionsParameterName);
        if (options.EndConversationKeywords is null)
            throw new ArgumentException("EndConversationKeywords must not be null.", optionsParameterName);
        foreach (string? keyword in options.EndConversationKeywords)
        {
            if (string.IsNullOrWhiteSpace(keyword))
                throw new ArgumentException("EndConversationKeywords cannot contain null or whitespace.", optionsParameterName);
        }
        if (options.ListeningMinDurationMs < 0)
            throw new ArgumentException("ListeningMinDurationMs must be >= 0.", optionsParameterName);
        if (!float.IsFinite(options.ListeningMinRms) || options.ListeningMinRms < 0)
            throw new ArgumentException("ListeningMinRms must be finite and >= 0.", optionsParameterName);
        if (options.WakeupPreRollMs is < 0 or > 60000)
            throw new ArgumentException("WakeupPreRollMs must be within [0, 60000].", optionsParameterName);

        ValidatePublicBargeIn(options.BargeIn, optionsParameterName);
        ValidatePublicSpeaker(options.Speaker, optionsParameterName);
    }

    public static void ValidateInternalOptions(AssistantInternalOptions internalOptions, VoiceAssistantOptions publicOptions, string optionsParameterName)
    {
        ArgumentNullException.ThrowIfNull(internalOptions);
        ArgumentNullException.ThrowIfNull(publicOptions);

        if (internalOptions.WakeupReplayLeadInMs < 0)
            throw new ArgumentException("WakeupReplayLeadInMs must be >= 0.", optionsParameterName);
        ValidateInternalBargeIn(internalOptions.BargeIn, optionsParameterName);
        ValidateInternalSpeaker(internalOptions.Speaker, publicOptions.Speaker, optionsParameterName);
    }

    public static SpeakerPurposeSet ValidateComposition(VoiceAssistantBuildContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        ValidateOptions(context.Options, nameof(context.Options));
        ValidateInternalOptions(context.InternalOptions, context.Options, nameof(context.InternalOptions));
        ValidateAudioFormat(context.Audio);
        SpeakerPurposeSet effectivePurposes = ResolveSpeakerPurposes(context.InternalOptions, context.SpeakerPurposesOverride);
        ValidateOptionalCapabilities(context.Audio, context.Options, context.InternalOptions, context.Wakeup, context.Speaker, effectivePurposes);
        return effectivePurposes;
    }

    private static void ValidatePublicBargeIn(VoiceAssistantBargeInOptions bargeIn, string optionsParameterName)
    {
        if (bargeIn is null)
            throw new ArgumentException("BargeIn must not be null.", optionsParameterName);
        if (bargeIn.MinDurationMs < 0)
            throw new ArgumentException("BargeIn.MinDurationMs must be >= 0.", optionsParameterName);
        if (!float.IsFinite(bargeIn.MinRms) || bargeIn.MinRms < 0)
            throw new ArgumentException("BargeIn.MinRms must be finite and >= 0.", optionsParameterName);
        if (bargeIn.StartupGuardMs < 0)
            throw new ArgumentException("BargeIn.StartupGuardMs must be >= 0.", optionsParameterName);
        if (bargeIn.DtdModel is null)
            throw new ArgumentException("BargeIn.DtdModel must not be null.", optionsParameterName);
        if (!float.IsFinite(bargeIn.DtdModel.Threshold) || bargeIn.DtdModel.Threshold is <= 0f or >= 1f)
            throw new ArgumentException("BargeIn.DtdModel.Threshold must be finite and within (0, 1).", optionsParameterName);
    }

    private static void ValidateInternalBargeIn(BargeInInternalOptions bargeIn, string optionsParameterName)
    {
        if (bargeIn is null)
            throw new ArgumentException("InternalOptions.BargeIn must not be null.", optionsParameterName);
        if (bargeIn.ActiveNearEndWindowMs is <= 0 or > 60000)
            throw new ArgumentException("BargeIn.ActiveNearEndWindowMs must be within [1, 60000].", optionsParameterName);
        if (!float.IsFinite(bargeIn.SpeakerImpostorRejectThreshold)
            || !float.IsFinite(bargeIn.SpeakerSpeculativeDuckThreshold)
            || !float.IsFinite(bargeIn.SpeakerFastConfirmThreshold)
            || bargeIn.SpeakerImpostorRejectThreshold < 0f
            || bargeIn.SpeakerFastConfirmThreshold > 1f
            || bargeIn.SpeakerImpostorRejectThreshold > bargeIn.SpeakerSpeculativeDuckThreshold
            || bargeIn.SpeakerSpeculativeDuckThreshold > bargeIn.SpeakerFastConfirmThreshold)
        {
            throw new ArgumentException("BargeIn speaker-conditioned DTD thresholds must be finite, within [0, 1], and ordered.", optionsParameterName);
        }
        if (bargeIn.SpeakerFastConfirmMinHops < 1 || bargeIn.SpeakerImpostorRejectMinHops < 1)
            throw new ArgumentException("BargeIn speaker-conditioned DTD min hops must be >= 1.", optionsParameterName);
    }

    private static void ValidatePublicSpeaker(VoiceAssistantSpeakerOptions speaker, string optionsParameterName)
    {
        if (speaker is null)
            throw new ArgumentException("Speaker must not be null.", optionsParameterName);
        if (string.IsNullOrWhiteSpace(speaker.ProfilePath))
            throw new ArgumentException("Speaker.ProfilePath cannot be null or empty.", optionsParameterName);
        (float wakeup, float bargeIn, float singleTalk) = SpeakerInternalOptions.ResolveThresholds(speaker.Threshold);
        ValidateSpeakerThreshold(wakeup, "Speaker.Threshold.WakeupThreshold", optionsParameterName);
        ValidateSpeakerThreshold(bargeIn, "Speaker.Threshold.BargeInThreshold", optionsParameterName);
        ValidateSpeakerThreshold(singleTalk, "Speaker.Threshold.SingleTalkThreshold", optionsParameterName);
        if (speaker.MinimumSpeechMs is < 240 or > 60000)
            throw new ArgumentException("Speaker.MinimumSpeechMs must be within [240, 60000].", optionsParameterName);
        if (speaker.RecentOwnerPriorMs is < 0 or > 60000)
            throw new ArgumentException("Speaker.RecentOwnerPriorMs must be within [0, 60000].", optionsParameterName);
    }

    private static void ValidateInternalSpeaker(SpeakerInternalOptions internalSpeaker, VoiceAssistantSpeakerOptions publicSpeaker, string optionsParameterName)
    {
        if (internalSpeaker is null)
            throw new ArgumentException("InternalOptions.Speaker must not be null.", optionsParameterName);
        (float wakeup, float bargeIn, float singleTalk) = SpeakerInternalOptions.ResolveThresholds(publicSpeaker.Threshold);
        if (internalSpeaker.HighConfidenceThreshold is { } high)
        {
            float maxThreshold = Math.Max(wakeup, Math.Max(bargeIn, singleTalk));
            if (!float.IsFinite(high) || high is < -5f or > 20f || high <= maxThreshold)
            {
                throw new ArgumentException(
                    "Speaker high-confidence threshold must be finite, within [-5, 20], and greater than all thresholds.",
                    optionsParameterName);
            }
        }
        else
        {
            ValidateImplicitHighConfidenceThreshold(wakeup, "Wakeup", optionsParameterName);
            ValidateImplicitHighConfidenceThreshold(bargeIn, "BargeIn", optionsParameterName);
            ValidateImplicitHighConfidenceThreshold(singleTalk, "SingleTalk", optionsParameterName);
        }
        if (internalSpeaker.InferenceTimeoutMs <= 0)
            throw new ArgumentException("Speaker.InferenceTimeoutMs must be > 0.", optionsParameterName);
        if (internalSpeaker.AsNormTopK is < 0 or 1 or > 4096)
            throw new ArgumentException("Speaker.AsNormTopK must be 0 or within [2, 4096].", optionsParameterName);
    }

    private static void ValidateSpeakerThreshold(float threshold, string name, string optionsParameterName)
    {
        if (!float.IsFinite(threshold) || threshold is < -5f or > 20f)
            throw new ArgumentException($"{name} must be finite and within [-5, 20].", optionsParameterName);
    }

    private static void ValidateImplicitHighConfidenceThreshold(float threshold, string name, string optionsParameterName)
    {
        float high = threshold + SpeakerInternalOptions.DefaultHighConfidenceMargin;
        if (!float.IsFinite(high) || high is < -5f or > 20f || high <= threshold)
        {
            throw new ArgumentException(
                $"Speaker {name} high-confidence threshold must be finite, within [-5, 20], and greater than threshold.",
                optionsParameterName);
        }
    }

    private static void ValidateAudioFormat(IAssistantAudioFrontend audio)
    {
        IAssistantAudioInput input = audio.Input;
        IAssistantAudioOutput output = audio.Output;
        if (input.SampleRate == 0 || input.ChannelCount == 0 || output.SampleRate == 0 || output.ChannelCount == 0)
            throw new AssistantCompositionException("VBX-COMP-005", "Audio capture and playback must declare non-zero sample rate and channel count.");

        if (!audio.SupportsSimultaneousCapturePlayback
            && (input.SampleRate != output.SampleRate || input.ChannelCount != output.ChannelCount || input.SampleFormat != output.SampleFormat))
        {
            throw new AssistantCompositionException("VBX-COMP-006", "Split audio capture and playback formats must match before Runtime startup.");
        }
    }

    private static SpeakerPurposeSet ResolveSpeakerPurposes(AssistantInternalOptions internalOptions, SpeakerPurposeSet? @override)
        => internalOptions.SpeakerVerificationEnabled
            ? @override is { } configured
                ? new SpeakerPurposeSet(
                    configured.Wakeup && internalOptions.WakeupEnabled,
                    configured.BargeInCommand && internalOptions.BargeInEnabled,
                    configured.SingleTalk)
                : new SpeakerPurposeSet(Wakeup: internalOptions.WakeupEnabled, BargeInCommand: internalOptions.BargeInEnabled, SingleTalk: true)
            : SpeakerPurposeSet.None;

    private static void ValidateOptionalCapabilities(
        IAssistantAudioFrontend audio,
        VoiceAssistantOptions options,
        AssistantInternalOptions internalOptions,
        IWakeupService? wakeup,
        ISpeakerService? speaker,
        SpeakerPurposeSet effectivePurposes)
    {
        if (internalOptions.SpeakerVerificationEnabled)
        {
            if (speaker is not IStreamSpeakerService streamingEncoder)
            {
                string actual = speaker?.GetType().FullName ?? "null";
                throw new AssistantCompositionException(
                    "VBX-COMP-004",
                    $"Online speaker verification requires an IStreamSpeakerService implementation (e.g., VoiceBox.Speaker.Streaming), got '{actual}'.");
            }
            if (!audio.SupportsSpeakerCaptureTimeline || audio.SpeakerCapture is null)
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-013",
                    "Online speaker verification requires the identity capture tap (after the capture processor, before any independent DNR) "
                    + "with its own source timeline; the selected audio frontend does not provide it.");
            }
            if (effectivePurposes.Any)
                ValidateSpeakerGeometry(audio, options, internalOptions, streamingEncoder, effectivePurposes, "options");
        }

        if (internalOptions.BargeInEnabled
            && (!audio.SupportsSimultaneousCapturePlayback || !audio.SupportsRenderReference || !audio.SupportsProcessedCaptureTimeline))
        {
            throw new AssistantCompositionException(
                "VBX-COMP-008",
                "Barge-in requires simultaneous capture/playback, render reference, and processed capture timeline.");
        }

        if (wakeup is not null && !audio.SupportsProcessedCaptureTimeline)
            throw new AssistantCompositionException("VBX-COMP-009", "Wakeup requires the declared processed capture timeline.");
    }

    private static void ValidateSpeakerGeometry(
        IAssistantAudioFrontend audio,
        VoiceAssistantOptions options,
        AssistantInternalOptions internalOptions,
        IStreamSpeakerService encoder,
        SpeakerPurposeSet effective,
        string optionsParameterName)
    {
        bool invalidGeometry = encoder.SampleRate <= 0
            || encoder.StepSamples <= 0
            || encoder.FeatureDim <= 0
            || encoder.CacheFloats <= 0
            || encoder.FrameLengthSamples <= 0
            || encoder.FrameShiftSamples <= 0
            || encoder.StreamingChunkSamples < encoder.StepSamples
            || encoder.StreamingChunkSamples % encoder.StepSamples != 0
            || encoder.PlaybackChunkSamples < encoder.StepSamples
            || encoder.PlaybackChunkSamples % encoder.StepSamples != 0
            || encoder.FrameEmbeddingDim <= 0
            || encoder.EmbeddingSize <= 0;
        if (invalidGeometry)
        {
            throw new ArgumentException(
                $"Streaming speaker encoder returned invalid geometry: sr={encoder.SampleRate}, step={encoder.StepSamples}, "
                + $"chunk={encoder.StreamingChunkSamples}/{encoder.PlaybackChunkSamples}, frame={encoder.FrameLengthSamples}/{encoder.FrameShiftSamples}, "
                + $"dims={encoder.FeatureDim}/{encoder.FrameEmbeddingDim}/{encoder.EmbeddingSize}, cache={encoder.CacheFloats}.",
                optionsParameterName);
        }

        if (audio.Input.SampleRate != (uint)encoder.SampleRate || audio.Input.ChannelCount != 1u)
        {
            throw new AssistantCompositionException(
                "VBX-COMP-013",
                $"Online speaker verification requires mono capture matching the encoder rate ({encoder.SampleRate}Hz/1ch), "
                + $"got {audio.Input.SampleRate}Hz/{audio.Input.ChannelCount}ch.");
        }

        int effectiveEarlyExitMs = Math.Min(internalOptions.Speaker.EarlyExitMinSpeechMs, options.Speaker.MinimumSpeechMs);
        if (effective.Wakeup && options.WakeupPreRollMs < effectiveEarlyExitMs)
        {
            throw new ArgumentException(
                $"WakeupPreRollMs must be >= {effectiveEarlyExitMs} when wakeup speaker verification is enabled.",
                optionsParameterName);
        }
        if (effective.BargeInCommand && internalOptions.BargeInEnabled && internalOptions.BargeIn.PlaybackMaxCandidateMs == 0)
            throw new ArgumentException("BargeIn.PlaybackMaxCandidateMs must be > 0 when owner-speaker barge-in is enabled.", optionsParameterName);
    }
}
