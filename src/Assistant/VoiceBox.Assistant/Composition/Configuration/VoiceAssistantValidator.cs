using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Composition.Wiring.Models;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Composition.Configuration;

internal static class VoiceAssistantValidator
{
    public static void ValidateOptions(VoiceAssistantOptions options, string optionsParameterName)
    {
        ArgumentNullException.ThrowIfNull(options);

        if (options.MinSentenceChars < 1)
            throw new ArgumentException("MinSentenceChars must be >= 1.", optionsParameterName);
        if (options.PlaybackTailBuffer < TimeSpan.Zero)
            throw new ArgumentException("PlaybackTailBuffer must be >= TimeSpan.Zero.", optionsParameterName);
        if (options.PlaybackPreRoll < TimeSpan.Zero)
            throw new ArgumentException("PlaybackPreRoll must be >= TimeSpan.Zero.", optionsParameterName);
        if (options.TtsSpeed is { } ttsSpeed && (!float.IsFinite(ttsSpeed) || ttsSpeed <= 0))
            throw new ArgumentException("TtsSpeed must be null, finite, and > 0.", optionsParameterName);
        if (options.ListeningMinDuration < TimeSpan.Zero)
            throw new ArgumentException("ListeningMinDuration must be >= TimeSpan.Zero.", optionsParameterName);
        if (!float.IsFinite(options.ListeningMinRms) || options.ListeningMinRms < 0)
            throw new ArgumentException("ListeningMinRms must be finite and >= 0.", optionsParameterName);

        ValidatePublicWakeup(options.Wakeup, optionsParameterName);
        ValidatePublicBargeIn(options.BargeIn, optionsParameterName);
        ValidatePublicSpeaker(options.Speaker, optionsParameterName);
        ValidatePublicUsers(options.Users, optionsParameterName);
    }

    private static void ValidatePublicWakeup(VoiceAssistantWakeupOptions wakeup, string optionsParameterName)
    {
        if (wakeup is null)
            throw new ArgumentException("Wakeup must not be null.", optionsParameterName);
        if (wakeup.IdleTimeout < TimeSpan.Zero)
            throw new ArgumentException("Wakeup.IdleTimeout must be >= TimeSpan.Zero.", optionsParameterName);
        if (wakeup.EndConversationKeywords is null)
            throw new ArgumentException("Wakeup.EndConversationKeywords must not be null.", optionsParameterName);
        foreach (string? keyword in wakeup.EndConversationKeywords)
        {
            if (string.IsNullOrWhiteSpace(keyword))
                throw new ArgumentException("Wakeup.EndConversationKeywords cannot contain null or whitespace.", optionsParameterName);
        }
        if (wakeup.PreRoll < TimeSpan.Zero || wakeup.PreRoll > TimeSpan.FromSeconds(60))
            throw new ArgumentException("Wakeup.PreRoll must be within [0, 60s].", optionsParameterName);
    }

    public static void ValidateTuning(AssistantTuning tuning, VoiceAssistantOptions publicOptions, string optionsParameterName)
    {
        ArgumentNullException.ThrowIfNull(tuning);
        ArgumentNullException.ThrowIfNull(publicOptions);

        ValidateBargeInTuning(tuning.BargeIn, optionsParameterName);
        ValidateSpeakerTuning(tuning.Speaker, publicOptions.Speaker, optionsParameterName);
    }

    public static SpeakerPurposeSet ValidateComposition(VoiceAssistantBuildContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        ValidateOptions(context.Options, nameof(context.Options));
        ValidateTuning(context.Tuning, context.Options, nameof(context.Tuning));
        ValidateAudioFormat(context.Audio);
        SpeakerPurposeSet effectivePurposes = ResolveSpeakerPurposes(context);
        ValidateOptionalCapabilities(context, effectivePurposes);
        return effectivePurposes;
    }

    private static void ValidatePublicBargeIn(VoiceAssistantBargeInOptions bargeIn, string optionsParameterName)
    {
        if (bargeIn is null)
            throw new ArgumentException("BargeIn must not be null.", optionsParameterName);
        if (bargeIn.MinDuration < TimeSpan.Zero)
            throw new ArgumentException("BargeIn.MinDuration must be >= TimeSpan.Zero.", optionsParameterName);
        if (!float.IsFinite(bargeIn.MinRms) || bargeIn.MinRms < 0)
            throw new ArgumentException("BargeIn.MinRms must be finite and >= 0.", optionsParameterName);
        if (bargeIn.StartupGuard < TimeSpan.Zero)
            throw new ArgumentException("BargeIn.StartupGuard must be >= TimeSpan.Zero.", optionsParameterName);
        if (bargeIn.DtdModel is null)
            throw new ArgumentException("BargeIn.DtdModel must not be null.", optionsParameterName);
        if (!float.IsFinite(bargeIn.DtdModel.Threshold) || bargeIn.DtdModel.Threshold is <= 0f or >= 1f)
            throw new ArgumentException("BargeIn.DtdModel.Threshold must be finite and within (0, 1).", optionsParameterName);
    }

    private static void ValidateBargeInTuning(BargeInTuning bargeIn, string optionsParameterName)
    {
        if (bargeIn is null)
            throw new ArgumentException("Tuning.BargeIn must not be null.", optionsParameterName);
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
        if (bargeIn.SpeakerFastConfirmMinHops < 1)
            throw new ArgumentException("BargeIn speaker-conditioned DTD min hops must be >= 1.", optionsParameterName);
    }

    private static void ValidatePublicSpeaker(VoiceAssistantSpeakerOptions speaker, string optionsParameterName)
    {
        if (speaker is null)
            throw new ArgumentException("Speaker must not be null.", optionsParameterName);
        if (string.IsNullOrWhiteSpace(speaker.RegistryDirectory))
            throw new ArgumentException("Speaker.RegistryDirectory cannot be null or empty.", optionsParameterName);
        SpeakerDecisionPolicy.ValidatePublicThresholds(speaker.Thresholds, optionsParameterName);
        if (!float.IsFinite(speaker.CompetitorMargin) || speaker.CompetitorMargin is < 0f or > 10f)
            throw new ArgumentException("Speaker.CompetitorMargin must be finite and within [0, 10].", optionsParameterName);
        if (speaker.MinSpeechDuration < TimeSpan.FromMilliseconds(240) || speaker.MinSpeechDuration > TimeSpan.FromSeconds(60))
            throw new ArgumentException("Speaker.MinSpeechDuration must be within [240ms, 60s].", optionsParameterName);
        if (speaker.RecentSpeakerPriorWindow < TimeSpan.Zero || speaker.RecentSpeakerPriorWindow > TimeSpan.FromSeconds(60))
            throw new ArgumentException("Speaker.RecentSpeakerPriorWindow must be within [0, 60s].", optionsParameterName);
    }

    private static void ValidatePublicUsers(VoiceAssistantUserOptions users, string optionsParameterName)
    {
        if (users is null)
            throw new ArgumentException("Users must not be null.", optionsParameterName);
        if (users.DefaultUser is null)
            throw new ArgumentException("Users.DefaultUser must not be null.", optionsParameterName);
        if (users.MaxCachedSlots < 0)
            throw new ArgumentException("Users.MaxCachedSlots must be >= 0.", optionsParameterName);
        if (users.SlotIdleTimeout < TimeSpan.Zero)
            throw new ArgumentException("Users.SlotIdleTimeout must be >= TimeSpan.Zero.", optionsParameterName);
        if (users.PendingBackgroundInboxCapacity < 1)
            throw new ArgumentException("Users.PendingBackgroundInboxCapacity must be >= 1.", optionsParameterName);
    }

    private static void ValidateSpeakerTuning(SpeakerTuning speakerTuning, VoiceAssistantSpeakerOptions publicSpeaker, string optionsParameterName)
    {
        if (speakerTuning is null)
            throw new ArgumentException("Tuning.Speaker must not be null.", optionsParameterName);
        SpeakerDecisionPolicy.ValidateThresholds(publicSpeaker.Thresholds, speakerTuning.HighConfidenceThreshold, optionsParameterName);
        if (speakerTuning.InferenceTimeoutMs <= 0)
            throw new ArgumentException("Speaker.InferenceTimeoutMs must be > 0.", optionsParameterName);
        if (speakerTuning.AsNormTopK is < 0 or 1 or > 4096)
            throw new ArgumentException("Speaker.AsNormTopK must be 0 or within [2, 4096].", optionsParameterName);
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

    private static SpeakerPurposeSet ResolveSpeakerPurposes(VoiceAssistantBuildContext context)
        => context.SpeakerVerificationEnabled
            ? context.SpeakerPurposesOverride is { } configured
                ? new SpeakerPurposeSet(
                    configured.Wakeup && context.WakeupEnabled,
                    configured.BargeInCommand && context.BargeInEnabled,
                    configured.SingleTalk)
                : new SpeakerPurposeSet(Wakeup: context.WakeupEnabled, BargeInCommand: context.BargeInEnabled, SingleTalk: true)
            : SpeakerPurposeSet.None;

    private static void ValidateOptionalCapabilities(VoiceAssistantBuildContext context, SpeakerPurposeSet effectivePurposes)
    {
        IAssistantAudioFrontend audio = context.Audio;
        if (context.SpeakerVerificationEnabled)
        {
            if (context.ConversationFactory is null || context.Conversation is not null)
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-020",
                    "Online multi-user speaker verification requires UseConversation(IConversationSessionFactory) so each enrolled user gets an isolated conversation session; "
                    + "a single shared UseConversation(IConversationSession) instance cannot be used with speaker verification.");
            }
            if (context.Speaker is not IStreamingSpeakerService streamingEncoder)
            {
                string actual = context.Speaker?.GetType().FullName ?? "null";
                throw new AssistantCompositionException(
                    "VBX-COMP-004",
                    $"Online speaker verification requires an IStreamingSpeakerService implementation (e.g., VoiceBox.Speaker.Streaming), got '{actual}'.");
            }
            if (!audio.SupportsSpeakerCaptureTimeline || audio.SpeakerCapture is null)
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-013",
                    "Online speaker verification requires the identity capture tap (after the capture processor, before any independent DNR) "
                    + "with its own source timeline; the selected audio frontend does not provide it.");
            }
            if (effectivePurposes.Any)
                ValidateSpeakerGeometry(context, streamingEncoder, effectivePurposes, "options");
        }

        if (context.BargeInEnabled
            && (!audio.SupportsSimultaneousCapturePlayback || !audio.SupportsRenderReference || !audio.SupportsProcessedCaptureTimeline))
        {
            throw new AssistantCompositionException(
                "VBX-COMP-008",
                "Barge-in requires simultaneous capture/playback, render reference, and processed capture timeline.");
        }

        if (context.WakeupEnabled && !audio.SupportsProcessedCaptureTimeline)
            throw new AssistantCompositionException("VBX-COMP-009", "Wakeup requires the declared processed capture timeline.");
    }

    private static void ValidateSpeakerGeometry(
        VoiceAssistantBuildContext context,
        IStreamingSpeakerService encoder,
        SpeakerPurposeSet effective,
        string optionsParameterName)
    {
        IAssistantAudioFrontend audio = context.Audio;
        VoiceAssistantOptions options = context.Options;
        AssistantTuning tuning = context.Tuning;
        bool invalidGeometry = encoder.SampleRate <= 0
            || encoder.StepSamples <= 0
            || encoder.FeatureDimension <= 0
            || encoder.CacheFloatCount <= 0
            || encoder.FrameLengthSamples <= 0
            || encoder.FrameShiftSamples <= 0
            || encoder.StreamingChunkSamples < encoder.StepSamples
            || encoder.StreamingChunkSamples % encoder.StepSamples != 0
            || encoder.PlaybackChunkSamples < encoder.StepSamples
            || encoder.PlaybackChunkSamples % encoder.StepSamples != 0
            || encoder.FrameEmbeddingDimension <= 0
            || encoder.EmbeddingDimension <= 0;
        if (invalidGeometry)
        {
            throw new ArgumentException(
                $"Streaming speaker encoder returned invalid geometry: sr={encoder.SampleRate}, step={encoder.StepSamples}, "
                + $"chunk={encoder.StreamingChunkSamples}/{encoder.PlaybackChunkSamples}, frame={encoder.FrameLengthSamples}/{encoder.FrameShiftSamples}, "
                + $"dims={encoder.FeatureDimension}/{encoder.FrameEmbeddingDimension}/{encoder.EmbeddingDimension}, cache={encoder.CacheFloatCount}.",
                optionsParameterName);
        }

        if (audio.Input.SampleRate != (uint)encoder.SampleRate || audio.Input.ChannelCount != 1u)
        {
            throw new AssistantCompositionException(
                "VBX-COMP-013",
                $"Online speaker verification requires mono capture matching the encoder rate ({encoder.SampleRate}Hz/1ch), "
                + $"got {audio.Input.SampleRate}Hz/{audio.Input.ChannelCount}ch.");
        }

        int minSpeechMs = checked((int)Math.Round(options.Speaker.MinSpeechDuration.TotalMilliseconds));
        int wakeupPreRollMs = checked((int)Math.Round(options.Wakeup.PreRoll.TotalMilliseconds));
        int effectiveEarlyExitMs = Math.Min(tuning.Speaker.EarlyExitMinSpeechMs, minSpeechMs);
        if (effective.Wakeup && wakeupPreRollMs < effectiveEarlyExitMs)
        {
            throw new ArgumentException(
                $"Wakeup.PreRoll must be >= {effectiveEarlyExitMs}ms when wakeup speaker verification is enabled.",
                optionsParameterName);
        }
        if (effective.BargeInCommand && context.BargeInEnabled && tuning.BargeIn.PlaybackMaxCandidateMs == 0)
            throw new ArgumentException("BargeIn.PlaybackMaxCandidateMs must be > 0 when owner-speaker barge-in is enabled.", optionsParameterName);
    }
}
