using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.AudioFrontend.Contracts;

/// <summary>
/// Static audio frontend selected during Build. Exposes typed input/output ports and frame events
/// directly without secondary frame-source wrapper interfaces.
/// </summary>
internal interface IAssistantAudioFrontend
{
    IAssistantAudioInput Input { get; }

    IAssistantAudioOutput Output { get; }

    /// <summary>Frozen description of the identity tap; null when the tap is not supported.</summary>
    SpeakerCaptureDescriptor? SpeakerCapture { get; }

    bool SupportsSimultaneousCapturePlayback { get; }

    bool SupportsRenderReference { get; }

    bool SupportsProcessedCaptureTimeline { get; }

    bool SupportsSpeakerCaptureTimeline { get; }

    event ProcessedCaptureFrameHandler? OnProcessedCaptureFrame;

    event DuplexAudioFrameHandler? OnDuplexAudioFrame;

    Task StartAsync(CancellationToken cancellationToken = default);

    Task StopAsync(CancellationToken cancellationToken = default);
}
