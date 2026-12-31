using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Contracts;
using VoiceBox.Assistant.Composition.Wiring;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Composition.Configuration;

/// <summary>
/// 语音助手公开选项、内部调优参数与组合拓扑集中校验器。
/// 支持无上下文全量校验（<see cref="ValidateAllOptions"/>）、按已启用能力按需校验（<see cref="ValidateEnabledOptions"/>）
/// 与装配期完整拓扑校验（<see cref="ValidateComposition"/>）。
/// </summary>
internal static class VoiceAssistantValidator
{
    public static SpeakerPurposeSet ValidateComposition(VoiceAssistantBuildContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        ValidateEnabledOptions(
            context.Options,
            nameof(context.Options),
            context.WakeupEnabled,
            context.BargeInEnabled,
            context.SpeakerVerificationEnabled);
        ValidateEnabledTuning(
            context.Tuning,
            context.Options,
            nameof(context.Tuning),
            context.BargeInEnabled,
            context.SpeakerVerificationEnabled);
        ValidateAudioFormat(context.Audio);
        SpeakerPurposeSet effectivePurposes = ResolveSpeakerPurposes(context);
        ValidateOptionalCapabilities(context, effectivePurposes);
        return effectivePurposes;
    }

    public static void ValidateAllOptions(VoiceAssistantOptions options, string optionsParameterName)
        => ValidateEnabledOptions(options, optionsParameterName, wakeupEnabled: true, bargeInEnabled: true, speakerEnabled: true);

    public static void ValidateEnabledOptions(
        VoiceAssistantOptions options,
        string optionsParameterName,
        bool wakeupEnabled,
        bool bargeInEnabled,
        bool speakerEnabled)
    {
        ArgumentNullException.ThrowIfNull(options);

        ValidateRoot(options, optionsParameterName);
        ValidateUsers(options.Users, optionsParameterName);

        if (wakeupEnabled)
            ValidateWakeup(options.Wakeup, optionsParameterName);
        if (bargeInEnabled)
            ValidateBargeIn(options.BargeIn, optionsParameterName);
        if (speakerEnabled)
            ValidateSpeaker(options.Speaker, optionsParameterName);
    }

    public static void ValidateAllTuning(AssistantTuning tuning, VoiceAssistantOptions publicOptions, string optionsParameterName)
        => ValidateEnabledTuning(tuning, publicOptions, optionsParameterName, bargeInEnabled: true, speakerEnabled: true);

    public static void ValidateEnabledTuning(
        AssistantTuning tuning,
        VoiceAssistantOptions publicOptions,
        string optionsParameterName,
        bool bargeInEnabled,
        bool speakerEnabled)
    {
        ArgumentNullException.ThrowIfNull(tuning);
        ArgumentNullException.ThrowIfNull(publicOptions);

        if (bargeInEnabled)
            ValidateBargeInTuning(tuning.BargeIn, optionsParameterName);
        if (speakerEnabled)
            ValidateSpeakerTuning(tuning.Speaker, publicOptions.Speaker, optionsParameterName);
    }

    private static void ValidateRoot(VoiceAssistantOptions options, string optionsParameterName)
    {
        if (options.MinSentenceChars < 1)
            throw new ArgumentException("MinSentenceChars must be >= 1.", optionsParameterName);
        if (options.PlaybackTailBuffer < TimeSpan.Zero)
            throw new ArgumentException("PlaybackTailBuffer must be >= TimeSpan.Zero.", optionsParameterName);
        if (options.PlaybackPreRoll < TimeSpan.Zero)
            throw new ArgumentException("PlaybackPreRoll must be >= TimeSpan.Zero.", optionsParameterName);
        if (options.TtsSpeed is { } ttsSpeed && (!float.IsFinite(ttsSpeed) || ttsSpeed <= 0f))
            throw new ArgumentException("TtsSpeed must be null, finite, and > 0.", optionsParameterName);
        if (options.ListeningMinDuration < TimeSpan.Zero)
            throw new ArgumentException("ListeningMinDuration must be >= TimeSpan.Zero.", optionsParameterName);
        if (!float.IsFinite(options.ListeningMinRms) || options.ListeningMinRms < 0f)
            throw new ArgumentException("ListeningMinRms must be finite and >= 0.", optionsParameterName);
    }

    private static void ValidateWakeup(VoiceAssistantWakeupOptions wakeup, string optionsParameterName)
    {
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

    private static void ValidateBargeIn(VoiceAssistantBargeInOptions bargeIn, string optionsParameterName)
    {
        if (bargeIn.MinDuration < TimeSpan.FromMilliseconds(1))
            throw new ArgumentException("BargeIn.MinDuration must be >= 1ms.", optionsParameterName);
        if (!float.IsFinite(bargeIn.MinRms) || bargeIn.MinRms < 0f)
            throw new ArgumentException("BargeIn.MinRms must be finite and >= 0.", optionsParameterName);
        if (bargeIn.StartupGuard < TimeSpan.Zero)
            throw new ArgumentException("BargeIn.StartupGuard must be >= TimeSpan.Zero.", optionsParameterName);
        if (bargeIn.DtdModel is null)
            throw new ArgumentException("BargeIn.DtdModel must not be null.", optionsParameterName);
        if (!float.IsFinite(bargeIn.DtdModel.Threshold) || bargeIn.DtdModel.Threshold is <= 0f or >= 1f)
            throw new ArgumentException("BargeIn.DtdModel.Threshold must be finite and within (0, 1).", optionsParameterName);
        if (!float.IsFinite(bargeIn.DtdModel.TargetThreshold) || bargeIn.DtdModel.TargetThreshold is <= 0f or >= 1f)
            throw new ArgumentException("BargeIn.DtdModel.TargetThreshold must be finite and within (0, 1).", optionsParameterName);
        if (bargeIn.DtdModel.ThreadCount < 0)
            throw new ArgumentException("BargeIn.DtdModel.ThreadCount must be >= 0.", optionsParameterName);
    }

    private static void ValidateBargeInTuning(BargeInTuning bargeIn, string optionsParameterName)
    {
        if (bargeIn is null)
            throw new ArgumentException("Tuning.BargeIn must not be null.", optionsParameterName);
        if (bargeIn.ActiveNearEndWindowMs is <= 0 or > 60000)
            throw new ArgumentException("BargeIn.ActiveNearEndWindowMs must be within [1, 60000].", optionsParameterName);
        if (bargeIn.PlaybackMaxCandidateMs < 0)
            throw new ArgumentException("BargeIn.PlaybackMaxCandidateMs must be >= 0.", optionsParameterName);
        if (bargeIn.PlaybackRecognitionAudioLimitMs < 0)
            throw new ArgumentException("BargeIn.PlaybackRecognitionAudioLimitMs must be >= 0.", optionsParameterName);
        if (bargeIn.ActiveNearEndPreRollMs < 0)
            throw new ArgumentException("BargeIn.ActiveNearEndPreRollMs must be >= 0.", optionsParameterName);
        if (bargeIn.ActiveNearEndEndSilenceMs < 0)
            throw new ArgumentException("BargeIn.ActiveNearEndEndSilenceMs must be >= 0.", optionsParameterName);
        if (bargeIn.ActiveNearEndAudioDrainTimeoutMs < 0)
            throw new ArgumentException("BargeIn.ActiveNearEndAudioDrainTimeoutMs must be >= 0.", optionsParameterName);
        if (bargeIn.ActiveNearEndCooldownMs < 0)
            throw new ArgumentException("BargeIn.ActiveNearEndCooldownMs must be >= 0.", optionsParameterName);
        if (bargeIn.AcousticPathChangeGuardMs is < 0 or > 60000)
            throw new ArgumentException("BargeIn.AcousticPathChangeGuardMs must be within [0, 60000].", optionsParameterName);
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
        if (!float.IsFinite(bargeIn.SpeakerSpeculativeDuckGain) || bargeIn.SpeakerSpeculativeDuckGain is < 0f or > 1f)
            throw new ArgumentException("BargeIn.SpeakerSpeculativeDuckGain must be finite and within [0, 1].", optionsParameterName);
        if (bargeIn.SpeakerFastConfirmMinHops < 1)
            throw new ArgumentException("BargeIn speaker-conditioned DTD min hops must be >= 1.", optionsParameterName);
        if (bargeIn.RenderAlignment is null)
            throw new ArgumentException("BargeIn.RenderAlignment must not be null.", optionsParameterName);
        if (bargeIn.RenderAlignment.MaxTrackedDelayMs is < 0 or > 5000)
            throw new ArgumentException("BargeIn.RenderAlignment.MaxTrackedDelayMs must be within [0, 5000].", optionsParameterName);
    }

    private static void ValidateSpeaker(VoiceAssistantSpeakerOptions speaker, string optionsParameterName)
    {
        if (string.IsNullOrWhiteSpace(speaker.RegistryDirectory))
            throw new ArgumentException("Speaker.RegistryDirectory cannot be null or empty.", optionsParameterName);
        SpeakerThresholdRules.ValidatePublic(speaker.Thresholds, optionsParameterName);
        if (!float.IsFinite(speaker.CompetitorMargin) || speaker.CompetitorMargin is < 0f or > 10f)
            throw new ArgumentException("Speaker.CompetitorMargin must be finite and within [0, 10].", optionsParameterName);
        if (speaker.MinSpeechDuration < TimeSpan.FromMilliseconds(240) || speaker.MinSpeechDuration > TimeSpan.FromSeconds(60))
            throw new ArgumentException("Speaker.MinSpeechDuration must be within [240ms, 60s].", optionsParameterName);
        if (speaker.RecentSpeakerPriorWindow < TimeSpan.Zero || speaker.RecentSpeakerPriorWindow > TimeSpan.FromSeconds(60))
            throw new ArgumentException("Speaker.RecentSpeakerPriorWindow must be within [0, 60s].", optionsParameterName);
    }

    private static void ValidateSpeakerTuning(SpeakerTuning speakerTuning, VoiceAssistantSpeakerOptions publicSpeaker, string optionsParameterName)
    {
        if (speakerTuning is null)
            throw new ArgumentException("Tuning.Speaker must not be null.", optionsParameterName);
        SpeakerThresholdRules.ValidateWithHighConfidence(publicSpeaker.Thresholds, speakerTuning.HighConfidenceThreshold, optionsParameterName);
        if (speakerTuning.InferenceTimeoutMs <= 0)
            throw new ArgumentException("Speaker.InferenceTimeoutMs must be > 0.", optionsParameterName);
        if (speakerTuning.AsNormTopK is < 0 or 1 or > 4096)
            throw new ArgumentException("Speaker.AsNormTopK must be 0 or within [2, 4096].", optionsParameterName);
    }

    private static void ValidateUsers(VoiceAssistantUserOptions users, string optionsParameterName)
    {
        if (users.DefaultUser is null)
            throw new ArgumentException("Users.DefaultUser must not be null.", optionsParameterName);
        if (users.MaxCachedSlots < 0)
            throw new ArgumentException("Users.MaxCachedSlots must be >= 0.", optionsParameterName);
        if (users.SlotIdleTimeout < TimeSpan.Zero)
            throw new ArgumentException("Users.SlotIdleTimeout must be >= TimeSpan.Zero.", optionsParameterName);
        if (users.PendingBackgroundInboxCapacity < 1)
            throw new ArgumentException("Users.PendingBackgroundInboxCapacity must be >= 1.", optionsParameterName);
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
                    "Online multi-user speaker verification requires UseConversation(IConversationSessionFactory) so each enrolled user gets an isolated "
                    + "conversation session; a single shared UseConversation(IConversationSession) instance cannot be used with speaker verification.");
            }

            IStreamingSpeakerService streamingEncoder = context.Speaker!;

            if (!audio.SupportsIdentityCaptureTimeline || audio.IdentityCapture is null)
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
