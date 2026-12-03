using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Contracts;

namespace VoiceBox.Assistant.Runtime.Pipelines;

/// <summary>Samples real playback ownership before identity prefetch, including TTS sentence gaps.</summary>
internal sealed class SpeakerCapturePipeline(ISpeakerVerifier speaker, PlaybackInterruptionController playback) : ISpeakerCaptureFrameSink
{
    public void OnSpeakerCapture(in SpeakerCaptureFrame frame)
    {
        speaker.SetPlaybackActive(playback.IsPlaybackActive);
        speaker.OnSpeakerCapture(in frame);
    }
}
