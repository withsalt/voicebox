using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;

namespace VoiceBox.Assistant.Composition.Configuration;

/// <summary>
/// 深拷贝冻结公开配置对象，防止调用方在 Build 之后通过保留的引用篡改运行期配置。
/// 因 <see cref="VoiceAssistantOptions"/> 子配置为只读容器，采用纯公开属性逐项复制（零非公开成员）。
/// </summary>
internal static class VoiceAssistantOptionsCloner
{
    public static VoiceAssistantOptions Clone(VoiceAssistantOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);

        var copy = new VoiceAssistantOptions
        {
            MinSentenceChars = source.MinSentenceChars,
            TtsVoice = source.TtsVoice,
            TtsSpeed = source.TtsSpeed,
            PlaybackTailBuffer = source.PlaybackTailBuffer,
            PlaybackPreRoll = source.PlaybackPreRoll,
            ListeningMinDuration = source.ListeningMinDuration,
            ListeningMinRms = source.ListeningMinRms,
        };
        CopyWakeup(source.Wakeup, copy.Wakeup);
        CopyBargeIn(source.BargeIn, copy.BargeIn);
        CopySpeaker(source.Speaker, copy.Speaker);
        CopyUsers(source.Users, copy.Users);
        return copy;
    }

    public static VoiceAssistantWakeupOptions CloneWakeup(VoiceAssistantWakeupOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        var copy = new VoiceAssistantWakeupOptions();
        CopyWakeup(source, copy);
        return copy;
    }

    public static VoiceAssistantBargeInOptions CloneBargeIn(VoiceAssistantBargeInOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        var copy = new VoiceAssistantBargeInOptions();
        CopyBargeIn(source, copy);
        return copy;
    }

    public static VoiceAssistantSpeakerOptions CloneSpeaker(VoiceAssistantSpeakerOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        var copy = new VoiceAssistantSpeakerOptions();
        CopySpeaker(source, copy);
        return copy;
    }

    public static VoiceAssistantUserOptions CloneUsers(VoiceAssistantUserOptions source)
    {
        ArgumentNullException.ThrowIfNull(source);
        var copy = new VoiceAssistantUserOptions();
        CopyUsers(source, copy);
        return copy;
    }

    public static void CopyWakeup(VoiceAssistantWakeupOptions source, VoiceAssistantWakeupOptions target)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(target);
        target.PreRoll = source.PreRoll;
        target.EnableContinuousConversation = source.EnableContinuousConversation;
        target.IdleTimeout = source.IdleTimeout;
        target.EndConversationKeywords = source.EndConversationKeywords is null ? null! : [.. source.EndConversationKeywords];
    }

    public static void CopyBargeIn(VoiceAssistantBargeInOptions source, VoiceAssistantBargeInOptions target)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(target);
        target.MinDuration = source.MinDuration;
        target.MinRms = source.MinRms;
        target.StartupGuard = source.StartupGuard;
        target.EnableSpeculativeDucking = source.EnableSpeculativeDucking;
        target.DtdModel = source.DtdModel is null ? null! : RenderAwarePlaybackBargeInDetectorFactory.CloneModelOptions(source.DtdModel);
    }

    public static void CopySpeaker(VoiceAssistantSpeakerOptions source, VoiceAssistantSpeakerOptions target)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(target);
        target.RegistryDirectory = source.RegistryDirectory;
        target.Thresholds = source.Thresholds;
        target.CompetitorMargin = source.CompetitorMargin;
        target.MinSpeechDuration = source.MinSpeechDuration;
        target.RecentSpeakerPriorWindow = source.RecentSpeakerPriorWindow;
        target.AsNormCohortPath = source.AsNormCohortPath;
    }

    public static void CopyUsers(VoiceAssistantUserOptions source, VoiceAssistantUserOptions target)
    {
        ArgumentNullException.ThrowIfNull(source);
        ArgumentNullException.ThrowIfNull(target);
        target.DefaultUser = source.DefaultUser is null ? null! : CloneUserProfile(source.DefaultUser);
        target.AllowContinuousConversationSwitch = source.AllowContinuousConversationSwitch;
        target.DeferPrivateBackgroundMessages = source.DeferPrivateBackgroundMessages;
        target.MaxCachedSlots = source.MaxCachedSlots;
        target.SlotIdleTimeout = source.SlotIdleTimeout;
        target.PendingBackgroundInboxCapacity = source.PendingBackgroundInboxCapacity;
    }

    private static AssistantUserProfile CloneUserProfile(AssistantUserProfile source)
        => new(source.UserId, source.DisplayName, source.Role, source.TtsVoice, source.TtsSpeed, source.Attributes, source.IsEnabled);
}
