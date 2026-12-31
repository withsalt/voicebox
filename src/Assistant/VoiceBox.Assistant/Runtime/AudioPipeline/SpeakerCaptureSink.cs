using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Contracts;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>双工音频身份抽头汇：在声纹预取前采样真实播报活跃态（含 TTS 句间间隙）。</summary>
internal sealed class SpeakerCaptureSink(ISpeakerVerifier speaker, PlaybackCoordinator playback) : IIdentityCaptureSink
{
    private readonly ISpeakerVerifier _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));
    private readonly PlaybackCoordinator _playback = playback ?? throw new ArgumentNullException(nameof(playback));

    public void OnIdentityCapture(in IdentityCaptureFrame frame)
    {
        _speaker.SetPlaybackActive(_playback.Activity.IsActive);
        _speaker.OnIdentityCapture(in frame);
    }
}
