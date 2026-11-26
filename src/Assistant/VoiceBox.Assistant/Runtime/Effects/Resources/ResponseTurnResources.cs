using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.TurnContext;

namespace VoiceBox.Assistant.Runtime.Effects.Resources;

/// <summary>
/// Lends a response operation the runtime-owned resources it needs — the run token, an operation
/// identity and the turn's cancellation source — and takes them back exactly once. It decides no
/// semantic state; turn completion is submitted as a correlated signal like any other.
/// </summary>
internal sealed class ResponseTurnResources
{
    private readonly TurnContextStore _turnContexts;
    private readonly ITurnStateView _turnState;
    private readonly ControlOperationRegistry _operations;
    private readonly AssistantControlLoop _controlLoop;
    private readonly RuntimeRunScope _runScope;
    private readonly AssistantControlSignalGateway _controlSignals;

    public ResponseTurnResources(
        TurnContextStore turnContexts,
        ITurnStateView turnState,
        ControlOperationRegistry operations,
        AssistantControlLoop controlLoop,
        RuntimeRunScope runScope,
        AssistantControlSignalGateway controlSignals)
    {
        _turnContexts = turnContexts ?? throw new ArgumentNullException(nameof(turnContexts));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _operations = operations ?? throw new ArgumentNullException(nameof(operations));
        _controlLoop = controlLoop ?? throw new ArgumentNullException(nameof(controlLoop));
        _runScope = runScope ?? throw new ArgumentNullException(nameof(runScope));
        _controlSignals = controlSignals ?? throw new ArgumentNullException(nameof(controlSignals));
    }

    public CancellationToken RunToken => _runScope.Token;

    public bool IsShuttingDown => _controlLoop.IsShuttingDown;

    public bool TryAttachResponseContext(long turnId, CancellationTokenSource responseCts)
    {
        if (!_turnContexts.TrySetResponseCts(turnId, responseCts))
            return false;

        if (!_turnState.IsCurrentTurn(turnId))
            return false;

        _turnContexts.GetOrCreate(turnId).ResponseCts = responseCts;
        return true;
    }

    public void ReleaseResponseContext(long turnId, CancellationTokenSource responseCts)
    {
        ArgumentNullException.ThrowIfNull(responseCts);
        TurnResources slot = _turnContexts.GetOrCreate(turnId);
        if (_turnState.IsCurrentTurn(turnId) && ReferenceEquals(slot.ResponseCts, responseCts))
            slot.ResponseCts = null;

        if (_turnContexts.TryTakeResponseCts(turnId, out CancellationTokenSource? owned))
            owned!.Dispose();
        else
            responseCts.Dispose();

        _turnContexts.Release(turnId);
    }

    public async ValueTask PublishTurnCompletedAsync(long turnId, bool endConversationRequested)
    {
        long operationId = _operations.NextOperationId();
        await _controlSignals.EnqueueAsync(
            AssistantSignal.ValidationTurnCompleted(turnId, operationId, endConversationRequested),
            AssistantSignalSource.Response,
            CancellationToken.None).ConfigureAwait(false);
    }

    /// <summary>Cancels the active turn's response without disposing a source it does not own.</summary>
}
