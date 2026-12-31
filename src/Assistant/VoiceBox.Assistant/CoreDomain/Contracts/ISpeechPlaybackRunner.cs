using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.CoreDomain.Contracts;

/// <summary>回合播报执行契约（由 Playback 实现，供 Response 驱动回合朗读，彻底隔离 Capabilities.Response 与 Capabilities.Playback）。</summary>
internal interface ISpeechPlaybackRunner
{
    Task<string> PlayAsync(long turnId, IAsyncEnumerable<SpeakableTextDelta> text, CancellationToken cancellationToken, TtsSynthesisOptions? ttsOptions = null);
}
