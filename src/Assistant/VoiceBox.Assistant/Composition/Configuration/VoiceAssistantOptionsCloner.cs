using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Modules.BargeIn.Models;

namespace VoiceBox.Assistant.Composition.Configuration;

/// <summary>公开配置对象的构建期深拷贝工具，用于冻结快照避免外部后续修改影响运行期。</summary>
internal static class VoiceAssistantOptionsCloner
{
    public static VoiceAssistantOptions Clone(VoiceAssistantOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new VoiceAssistantOptions
        {
            MinSentenceChars = source.MinSentenceChars,
            TtsVoice = source.TtsVoice,
            TtsSpeed = source.TtsSpeed,
            PlaybackTailBufferMs = source.PlaybackTailBufferMs,
            PlaybackPrerollMs = source.PlaybackPrerollMs,
            ContinuousConversationEnabled = source.ContinuousConversationEnabled,
            ContinuousConversationIdleTimeout = source.ContinuousConversationIdleTimeout,
            EndConversationKeywords = source.EndConversationKeywords is null ? null! : new List<string>(source.EndConversationKeywords),
            ListeningMinDurationMs = source.ListeningMinDurationMs,
            ListeningMinRms = source.ListeningMinRms,
            WakeupPreRollMs = source.WakeupPreRollMs,
            BargeIn = source.BargeIn is null ? null! : Clone(source.BargeIn),
            Speaker = source.Speaker is null ? null! : Clone(source.Speaker),
            Users = source.Users is null ? null! : Clone(source.Users),
        };
    }

    public static VoiceAssistantBargeInOptions Clone(VoiceAssistantBargeInOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new VoiceAssistantBargeInOptions
        {
            MinDurationMs = source.MinDurationMs,
            MinRms = source.MinRms,
            StartupGuardMs = source.StartupGuardMs,
            EnableSpeculativeDucking = source.EnableSpeculativeDucking,
            DtdModel = source.DtdModel is null ? null! : BargeInTuning.CloneModel(source.DtdModel),
        };
    }

    public static VoiceAssistantSpeakerOptions Clone(VoiceAssistantSpeakerOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new VoiceAssistantSpeakerOptions
        {
            RegistryDirectory = source.RegistryDirectory,
            Threshold = source.Threshold,
            CompetitorMargin = source.CompetitorMargin,
            MinimumSpeechMs = source.MinimumSpeechMs,
            RecentSpeakerPriorMs = source.RecentSpeakerPriorMs,
            AsNormCohortPath = source.AsNormCohortPath,
        };
    }

    public static VoiceAssistantUserOptions Clone(VoiceAssistantUserOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new VoiceAssistantUserOptions
        {
            DefaultUser = source.DefaultUser is null
                ? null!
                : new AssistantUserProfile(
                    source.DefaultUser.UserId,
                    source.DefaultUser.DisplayName,
                    source.DefaultUser.Role,
                    source.DefaultUser.TtsVoice,
                    source.DefaultUser.TtsSpeed,
                    source.DefaultUser.Attributes,
                    source.DefaultUser.Enabled),
            AllowContinuousConversationUserSwitch = source.AllowContinuousConversationUserSwitch,
            HoldPrivateBackgroundMessagesWhenInactive = source.HoldPrivateBackgroundMessagesWhenInactive,
            MaxWarmUserSlots = source.MaxWarmUserSlots,
            UserSlotIdleEvictTimeout = source.UserSlotIdleEvictTimeout,
            PendingBackgroundInboxCapacity = source.PendingBackgroundInboxCapacity,
        };
    }
}
