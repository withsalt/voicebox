using VoiceBox.Assistant.Modules.BargeIn.State;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Endpoint VAD ingress and main-timeline location coordinator. Translates capture-callback and
/// control-loop VAD boundary observations into atomic <see cref="NearEndState"/> transitions and
/// triggers lock-free pending activation or drain finalization on <see cref="NearEndCapturePipeline"/>.
/// </summary>
internal sealed class NearEndEndpointCoordinator
{
    private readonly NearEndState _state;
    private readonly NearEndCapturePipeline _capture;

    public NearEndEndpointCoordinator(NearEndState state, NearEndCapturePipeline capture)
    {
        _state = state ?? throw new ArgumentNullException(nameof(state));
        _capture = capture ?? throw new ArgumentNullException(nameof(capture));
    }

    public void ObserveSpeechStarted() => _state.ObserveEndpointSpeechStarted();

    public void ObserveSpeechAudio(ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty)
            return;

        if (_state.ObserveEndpointSpeechAudio(audio))
            _capture.TryActivatePendingCapture();
    }

    public void ObserveUnownedSpeechEnded() => _state.ObserveUnownedEndpointSpeechEnded();

    public void ObserveSpeechEnded(bool captureCommittedAfterEndpoint = false)
    {
        NearEndCaptureStateMachine.Finalization finalization = _state.ObserveEndpointSpeechEnded(captureCommittedAfterEndpoint);
        _capture.CompleteFinalization(in finalization);
    }

    public bool TryLocate(ReadOnlySpan<float> audio, out long streamEpoch, out long startSample, out long endSample)
        => _state.TryLocate(audio, out streamEpoch, out startSample, out endSample);
}
