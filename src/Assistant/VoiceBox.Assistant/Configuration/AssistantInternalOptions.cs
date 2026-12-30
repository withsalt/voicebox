using VoiceBox.Assistant.Api.Configuration;

namespace VoiceBox.Assistant.Configuration;

/// <summary>语音助手内部运行期配置与模块开关，不对外暴露。</summary>
internal sealed class AssistantInternalOptions
{
    public const int DefaultWakeupReplayLeadInMs = 400;

    public bool WakeupEnabled { get; set; }
    public bool BargeInEnabled { get; set; }
    public bool SpeakerVerificationEnabled { get; set; }
    public int WakeupReplayLeadInMs { get; set; } = DefaultWakeupReplayLeadInMs;
    public BargeInInternalOptions BargeIn { get; set; } = new();
    public SpeakerInternalOptions Speaker { get; set; } = new();

    public AssistantInternalOptions Clone() => new()
    {
        WakeupEnabled = WakeupEnabled,
        BargeInEnabled = BargeInEnabled,
        SpeakerVerificationEnabled = SpeakerVerificationEnabled,
        WakeupReplayLeadInMs = WakeupReplayLeadInMs,
        BargeIn = BargeIn?.Clone()!,
        Speaker = Speaker?.Clone()!,
    };

    public static VoiceAssistantOptions ClonePublic(VoiceAssistantOptions source)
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
            BargeIn = source.BargeIn is null ? null! : BargeInInternalOptions.ClonePublic(source.BargeIn),
            Speaker = source.Speaker is null ? null! : SpeakerInternalOptions.ClonePublic(source.Speaker),
        };
    }
}
