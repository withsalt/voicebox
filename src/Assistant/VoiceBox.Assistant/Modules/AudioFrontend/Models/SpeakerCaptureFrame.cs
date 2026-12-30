using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.AudioFrontend.Models;

/// <summary>
/// One identity-tap frame: capture audio after the capture processor / AEC / APM stage and before
/// any independent DNR, paired with optional borrowed playback render reference metadata. Both
/// spans are valid only while the synchronous router dispatch runs.
/// </summary>
internal readonly record struct SpeakerCaptureFrame(
    CaptureRange SourceRange,
    uint SampleRate,
    uint Channels,
    ReadOnlyMemory<float> Audio,
    bool HasDiscontinuity,
    string FrontendFingerprint,
    ReadOnlyMemory<float> RenderAudio = default,
    float RenderRms = 0f)
{
    public bool IsValid => SourceRange.IsValid && !Audio.IsEmpty && SourceRange.Length == Audio.Length;
}
