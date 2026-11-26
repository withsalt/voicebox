using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Kernel.Effects;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Runtime.Effects.Handlers;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.TurnContext;

namespace VoiceBox.Assistant.Runtime.Effects.Execution;

internal sealed class AssistantEffectRunner : IAssistantEffectExecutor
{
    private readonly InputGate _inputGate;
    private readonly RecognitionEffectHandler _recognition;
    private readonly ResponseEffectHandler _responses;
    private readonly PlaybackInterruptionController _playbackInterruption;
    private readonly AssistantRuntimePublicEventEffectHandler _events;
    private readonly ResponseModule _responseModule;
    private readonly TurnCompletionCoordinator _turnCompletion;
    private readonly VoiceAssistantBenchmarkProbe? _benchmarkProbe;

    public AssistantEffectRunner(
        InputGate inputGate,
        RecognitionEffectHandler recognition,
        ResponseEffectHandler responses,
        PlaybackInterruptionController playbackInterruption,
        AssistantRuntimePublicEventEffectHandler events,
        ResponseModule responseModule,
        TurnCompletionCoordinator turnCompletion,
        VoiceAssistantBenchmarkProbe? benchmarkProbe = null)
    {
        _inputGate = inputGate ?? throw new ArgumentNullException(nameof(inputGate));
        _recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));
        _responses = responses ?? throw new ArgumentNullException(nameof(responses));
        _playbackInterruption = playbackInterruption ?? throw new ArgumentNullException(nameof(playbackInterruption));
        _events = events ?? throw new ArgumentNullException(nameof(events));
        _responseModule = responseModule ?? throw new ArgumentNullException(nameof(responseModule));
        _turnCompletion = turnCompletion ?? throw new ArgumentNullException(nameof(turnCompletion));
        _benchmarkProbe = benchmarkProbe;
    }

    public ValueTask ExecuteAsync(AssistantEffect effect, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(effect);
        cancellationToken.ThrowIfCancellationRequested();
        return effect switch
        {
            SetInputGateEffect value => SetInputGate(value),
            PublishWakeModeChangedEffect value => _events.PublishWakeModeChangedAsync(value, cancellationToken),
            PublishWakeupDetectedEffect value => _events.PublishWakeupDetectedAsync(value, cancellationToken),
            PrepareRecognitionEffect value => _recognition.PrepareRecognitionAsync(value, cancellationToken),
            FinishRecognitionEffect value => _recognition.FinishRecognitionAsync(value, cancellationToken),
            GenerateResponseEffect value => _responses.GenerateResponseAsync(value, cancellationToken),
            CancelResponseEffect value => CancelResponse(value, cancellationToken),
            ClearPlaybackQueueEffect value => StopOwnedPlayback("effect.clear-playback", value.TurnId, value.OperationId),
            StopPlaybackEffect value => StopOwnedPlayback("effect.stop-playback", value.TurnId, value.OperationId),
            PublishStateChangedEffect value => _events.PublishStateChangedAsync(value, cancellationToken),
            PublishBargeInValidationEffect value => _events.PublishBargeInValidationAsync(value, cancellationToken),
            PublishUserSpokeEffect value => _events.PublishUserSpokeAsync(value, cancellationToken),
            PublishAssistantResponseGeneratedEffect value => _events.PublishAssistantResponseGeneratedAsync(value, cancellationToken),
            PublishAssistantRepliedEffect value => _events.PublishAssistantRepliedAsync(value, cancellationToken),
            PublishFaultedEffect value => _events.PublishFaultedAsync(value, cancellationToken),
            CancelOperationEffect => CancelActiveResponse(),
            CompleteTurnEffect value => CompleteTurn(value),
            _ => throw new ArgumentOutOfRangeException(nameof(effect), effect.GetType().Name, null),
        };
    }

    private ValueTask SetInputGate(SetInputGateEffect effect)
    {
        if (effect.IsOpen)
            _inputGate.Open();
        else
            _inputGate.Close();
        return ValueTask.CompletedTask;
    }

    private ValueTask CancelResponse(CancelResponseEffect effect, CancellationToken cancellationToken)
    {
        _benchmarkProbe?.ObserveControlTrace("effect.cancel-response", effect.TurnId, effect.OperationId);
        return _responses.CancelResponseAsync(effect, cancellationToken);
    }

    private ValueTask StopOwnedPlayback(string traceStage, long turnId, long operationId)
    {
        _benchmarkProbe?.ObserveControlTrace(traceStage, turnId, operationId);
        _playbackInterruption.StopOwnedPlayback(turnId);
        return ValueTask.CompletedTask;
    }

    private ValueTask CancelActiveResponse()
    {
        _responseModule.CancelActiveResponse();
        return ValueTask.CompletedTask;
    }

    private ValueTask CompleteTurn(CompleteTurnEffect effect)
    {
        _turnCompletion.CompleteTurn(effect.TurnId);
        return ValueTask.CompletedTask;
    }
}
