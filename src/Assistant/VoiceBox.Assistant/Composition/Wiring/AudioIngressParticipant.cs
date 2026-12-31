using VoiceBox.Assistant.Capabilities.AudioFrontend.Contracts;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Core.Services.VadService;

namespace VoiceBox.Assistant.Composition.Wiring;

/// <summary>
/// 音频前端与 VAD 事件订阅生命周期参与者：启动期最后挂载订阅并启动前端，停机期最先解绑并停止前端。
/// </summary>
internal sealed class AudioIngressParticipant(
    IAssistantAudioFrontend audioFrontend,
    bool ownsAudioFrontend,
    bool subscribeDuplexFrames,
    IVoiceActivityDetectionService turnBoundary,
    AudioFrameRouter router,
    VadIngressBridge vadIngress) : ILifecycleParticipant
{
    private readonly IAssistantAudioFrontend _audioFrontend = audioFrontend ?? throw new ArgumentNullException(nameof(audioFrontend));
    private readonly bool _ownsAudioFrontend = ownsAudioFrontend;
    private readonly bool _subscribeDuplexFrames = subscribeDuplexFrames;
    private readonly IVoiceActivityDetectionService _turnBoundary = turnBoundary ?? throw new ArgumentNullException(nameof(turnBoundary));
    private readonly AudioFrameRouter _router = router ?? throw new ArgumentNullException(nameof(router));
    private readonly VadIngressBridge _vadIngress = vadIngress ?? throw new ArgumentNullException(nameof(vadIngress));
    private readonly Lock _sync = new();
    private bool _attached;

    public string Name => "AudioIngress";

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        AttachSubscriptions();
        try
        {
            await _audioFrontend.StartAsync(cancellationToken).ConfigureAwait(false);
        }
        catch
        {
            DetachSubscriptions();
            throw;
        }
    }

    public async Task StopAsync()
    {
        DetachSubscriptions();
        await _audioFrontend.StopAsync().ConfigureAwait(false);
    }

    public ValueTask DisposeAsync()
    {
        DetachSubscriptions();
        if (_ownsAudioFrontend && _audioFrontend is IDisposable disposable)
            disposable.Dispose();
        return ValueTask.CompletedTask;
    }

    private void AttachSubscriptions()
    {
        lock (_sync)
        {
            if (_attached)
                return;
            _attached = true;
        }

        try
        {
            _audioFrontend.OnProcessedCaptureFrame += _router.RouteProcessedCapture;
            if (_subscribeDuplexFrames)
                _audioFrontend.OnDuplexAudioFrame += _router.RouteDuplexFrame;
            _turnBoundary.SpeechStarted += _vadIngress.OnSpeechStarted;
            _turnBoundary.Speaking += _vadIngress.OnSpeaking;
            _turnBoundary.SpeechEnded += _vadIngress.OnSpeechEnded;
        }
        catch
        {
            DetachSubscriptions();
            throw;
        }
    }

    private void DetachSubscriptions()
    {
        lock (_sync)
        {
            if (!_attached)
                return;
            _attached = false;
        }

        _audioFrontend.OnProcessedCaptureFrame -= _router.RouteProcessedCapture;
        if (_subscribeDuplexFrames)
            _audioFrontend.OnDuplexAudioFrame -= _router.RouteDuplexFrame;
        _turnBoundary.SpeechStarted -= _vadIngress.OnSpeechStarted;
        _turnBoundary.Speaking -= _vadIngress.OnSpeaking;
        _turnBoundary.SpeechEnded -= _vadIngress.OnSpeechEnded;
    }
}
