using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.AudioFrontend.Adapters;

/// <summary>Adapts one duplex provider to the typed capture/playback ports.</summary>
internal sealed class DuplexAssistantAudioFrontend : IAssistantAudioFrontend
{
    private readonly IAudioDuplexService _audio;
    private readonly AudioRecordInputAdapter _input;
    private readonly AudioPlayOutputAdapter _output;
    private readonly Lazy<SpeakerCaptureDescriptor> _speakerCapture;

    public DuplexAssistantAudioFrontend(IAudioDuplexService audio, IAcousticProcessingMetricsSource? acousticDiagnostics = null)
    {
        _audio = audio ?? throw new ArgumentNullException(nameof(audio));
        _input = new AudioRecordInputAdapter(_audio);
        _output = new AudioPlayOutputAdapter(_audio);
        _speakerCapture = new Lazy<SpeakerCaptureDescriptor>(
            () => SpeakerCaptureDescriptor.FromDuplexService(_audio, acousticDiagnostics),
            LazyThreadSafetyMode.ExecutionAndPublication);
    }

    public IAssistantAudioInput Input => _input;

    public IAssistantAudioOutput Output => _output;

    public SpeakerCaptureDescriptor? SpeakerCapture => _speakerCapture.Value;

    public bool SupportsSimultaneousCapturePlayback => true;

    public bool SupportsRenderReference => true;

    public bool SupportsProcessedCaptureTimeline => true;

    public bool SupportsSpeakerCaptureTimeline => true;

    public Task StartAsync(CancellationToken cancellationToken = default) => _audio.StartAsync(cancellationToken: cancellationToken);

    public Task StopAsync(CancellationToken cancellationToken = default) => _audio.StopAsync(cancellationToken);

    public event DuplexAudioFrameHandler? OnDuplexAudioFrame
    {
        add => _audio.DuplexFrameCaptured += value;
        remove => _audio.DuplexFrameCaptured -= value;
    }

    public event ProcessedCaptureFrameHandler? OnProcessedCaptureFrame
    {
        add => _audio.ProcessedCaptureFrameReady += value;
        remove => _audio.ProcessedCaptureFrameReady -= value;
    }
}
