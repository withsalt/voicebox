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
            PlaybackTailBuffer = source.PlaybackTailBuffer,
            PlaybackPreRoll = source.PlaybackPreRoll,
            ListeningMinDuration = source.ListeningMinDuration,
            ListeningMinRms = source.ListeningMinRms,
            Wakeup = source.Wakeup is null ? null! : Clone(source.Wakeup),
            BargeIn = source.BargeIn is null ? null! : Clone(source.BargeIn),
            Speaker = source.Speaker is null ? null! : Clone(source.Speaker),
            Users = source.Users is null ? null! : Clone(source.Users),
        };
    }

    public static VoiceAssistantWakeupOptions Clone(VoiceAssistantWakeupOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new VoiceAssistantWakeupOptions
        {
            PreRoll = source.PreRoll,
            EnableContinuousConversation = source.EnableContinuousConversation,
            IdleTimeout = source.IdleTimeout,
            EndConversationKeywords = source.EndConversationKeywords is null ? null! : new List<string>(source.EndConversationKeywords),
        };
    }

    public static VoiceAssistantBargeInOptions Clone(VoiceAssistantBargeInOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        return new VoiceAssistantBargeInOptions
        {
            MinDuration = source.MinDuration,
            MinRms = source.MinRms,
            StartupGuard = source.StartupGuard,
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
            Thresholds = source.Thresholds,
            CompetitorMargin = source.CompetitorMargin,
            MinSpeechDuration = source.MinSpeechDuration,
            RecentSpeakerPriorWindow = source.RecentSpeakerPriorWindow,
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
                    source.DefaultUser.IsEnabled),
            AllowContinuousConversationSwitch = source.AllowContinuousConversationSwitch,
            DeferPrivateBackgroundMessages = source.DeferPrivateBackgroundMessages,
            MaxCachedSlots = source.MaxCachedSlots,
            SlotIdleTimeout = source.SlotIdleTimeout,
            PendingBackgroundInboxCapacity = source.PendingBackgroundInboxCapacity,
        };
    }
}
