using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.CoreDomain.Text;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>纯无状态播放期打断文本回声与无效词过滤器。</summary>
internal static class PlaybackEchoFilter
{
    public static bool ShouldRejectBargeInText(string text, PlaybackTextEchoGuard echoGuard, out string reason)
    {
        bool meaningful = TranscriptTextRules.IsMeaningfulPlaybackBargeInText(text);
        PlaybackTextEchoMatch echoMatch = meaningful ? echoGuard.Match(text) : default;
        if (meaningful && !echoMatch.IsMatch)
        {
            reason = string.Empty;
            return false;
        }

        reason = echoMatch.IsMatch ? "playback-echo-text" : string.IsNullOrEmpty(text) ? "empty" : "filler";
        return true;
    }
}
