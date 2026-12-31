using VoiceBox.Assistant.Capabilities.AudioFrontend.Contracts;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;

/// <summary>
/// 全双工音频服务适配器。通过按需订阅桥接零拷贝 <see cref="ProcessedCaptureSpanHandler"/>，
/// 并惰性冻结 <see cref="IdentityCaptureDescriptor"/>。
/// </summary>
internal sealed class DuplexAssistantAudioFrontend : IAssistantAudioFrontend
{
    private readonly IAudioDuplexService _audio;
    private readonly AudioRecordInputAdapter _input;
    private readonly AudioPlayOutputAdapter _output;
    private readonly Lazy<IdentityCaptureDescriptor> _identityCapture;
    private readonly Lock _processedSync = new();
    private ProcessedCaptureSpanHandler? _processedHandler;

    public DuplexAssistantAudioFrontend(IAudioDuplexService audio, IAcousticProcessingMetricsSource? acousticDiagnostics = null)
    {
        _audio = audio ?? throw new ArgumentNullException(nameof(audio));
        _input = new AudioRecordInputAdapter(_audio);
        _output = new AudioPlayOutputAdapter(_audio);
        _identityCapture = new Lazy<IdentityCaptureDescriptor>(
            () => IdentityCaptureDescriptorFactory.FromDuplexService(_audio, acousticDiagnostics),
            LazyThreadSafetyMode.ExecutionAndPublication);
    }

    public IAssistantAudioInput Input => _input;

    public IAssistantAudioOutput Output => _output;

    public IdentityCaptureDescriptor? IdentityCapture => _identityCapture.Value;

    public bool SupportsSimultaneousCapturePlayback => true;

    public bool SupportsRenderReference => true;

    public bool SupportsProcessedCaptureTimeline => true;

    public bool SupportsIdentityCaptureTimeline => true;

    public Task StartAsync(CancellationToken cancellationToken = default) => _audio.StartAsync(cancellationToken: cancellationToken);

    public Task StopAsync(CancellationToken cancellationToken = default) => _audio.StopAsync(cancellationToken);

    public event DuplexAudioFrameHandler? OnDuplexAudioFrame
    {
        add => _audio.DuplexFrameCaptured += value;
        remove => _audio.DuplexFrameCaptured -= value;
    }

    public event ProcessedCaptureSpanHandler? OnProcessedCaptureFrame
    {
        add
        {
            if (value is null)
                return;
            lock (_processedSync)
            {
                bool hadAny = _processedHandler is not null;
                if (!hadAny)
                    _audio.ProcessedCaptureFrameReady += OnDuplexProcessedCaptureFrame;
                _processedHandler += value;
            }
        }
        remove
        {
            if (value is null)
                return;
            lock (_processedSync)
            {
                bool hadAny = _processedHandler is not null;
                _processedHandler -= value;
                if (hadAny && _processedHandler is null)
                    _audio.ProcessedCaptureFrameReady -= OnDuplexProcessedCaptureFrame;
            }
        }
    }

    private void OnDuplexProcessedCaptureFrame(in ProcessedCaptureFrame frame)
    {
        ProcessedCaptureSpanHandler? handler = Volatile.Read(ref _processedHandler);
        if (handler is null)
            return;

        var header = new ProcessedCaptureHeader(frame.SourceRange, frame.SampleRate, frame.Channels, frame.DelaySamples, frame.HasDiscontinuity);
        handler.Invoke(in header, frame.Audio.Span);
    }
}
