using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Capabilities.Playback.Models;

/// <summary>播放引擎冻结配置快照，彻底隔离公开 Options 类型。</summary>
internal sealed record PlaybackConfig(
    PcmFormat TargetFormat,
    int MinSentenceChars,
    int MaxSentenceChars,
    int PreRollMs,
    int TailBufferMs,
    int StartupGuardMs,
    TtsSynthesisOptions? DefaultTtsOptions)
{
    public const int DefaultMaxSentenceChars = 200;

    public static PlaybackConfig Create(
        PcmFormat targetFormat,
        int minSentenceChars = 8,
        int maxSentenceChars = DefaultMaxSentenceChars,
        int preRollMs = 0,
        int tailBufferMs = 0,
        int startupGuardMs = 0,
        TtsSynthesisOptions? defaultTtsOptions = null)
    {
        if (!targetFormat.IsValid)
            throw new ArgumentOutOfRangeException(nameof(targetFormat), "Target playback format must be valid.");
        ArgumentOutOfRangeException.ThrowIfLessThan(minSentenceChars, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxSentenceChars, minSentenceChars);
        ArgumentOutOfRangeException.ThrowIfNegative(preRollMs);
        ArgumentOutOfRangeException.ThrowIfNegative(tailBufferMs);
        ArgumentOutOfRangeException.ThrowIfNegative(startupGuardMs);

        return new PlaybackConfig(targetFormat, minSentenceChars, maxSentenceChars, preRollMs, tailBufferMs, startupGuardMs, defaultTtsOptions);
    }
}
