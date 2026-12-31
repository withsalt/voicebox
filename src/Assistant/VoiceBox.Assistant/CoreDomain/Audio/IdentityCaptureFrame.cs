using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.CoreDomain.Audio;

/// <summary>身份识别采集支路单帧值对象（零分配值传递，生命周期仅限当前回调）。</summary>
internal readonly record struct IdentityCaptureFrame(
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
