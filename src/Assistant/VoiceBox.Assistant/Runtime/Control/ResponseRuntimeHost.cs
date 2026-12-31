using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Capabilities.Response.Contracts;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Events;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 响应模块极薄宿主适配器：仅负责按 <see cref="ActiveTurnHolder"/> 与 <see cref="StateStore"/> 执行
/// <c>(turnId, operationId)</c> 原子栅栏校验、授予唯一回合令牌租约与转发响应事件（零控制面业务逻辑）。
/// </summary>
internal sealed class ResponseRuntimeHost(
    RuntimeContext runtime,
    ActiveTurnHolder activeTurn,
    AssistantEventDispatcher events) : IResponseSessionHost
{
    private readonly RuntimeContext _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
    private readonly ActiveTurnHolder _activeTurn = activeTurn ?? throw new ArgumentNullException(nameof(activeTurn));
    private readonly AssistantEventDispatcher _events = events ?? throw new ArgumentNullException(nameof(events));

    public bool IsCurrentOperation(long turnId, long operationId)
        => _activeTurn.IsCurrentResponseOperation(turnId, operationId, _runtime.State);

    public bool TryAcquireOperationToken(long turnId, long operationId, out IDisposable? lease, out CancellationToken turnToken)
    {
        if (!_activeTurn.TryAcquireResponseOperationToken(turnId, operationId, _runtime.State, out TurnTokenLease acquired))
        {
            lease = null;
            turnToken = new CancellationToken(canceled: true);
            return false;
        }

        lease = acquired;
        turnToken = acquired.Token;
        return true;
    }

    public async ValueTask<bool> TryTransitionToSpeakingAsync(long turnId, long operationId, CancellationToken cancellationToken)
    {
        if (!IsCurrentOperation(turnId, operationId))
            return false;

        ControlVerdict verdict = await _runtime.Control
            .EnqueueAsync(ControlMessage.ResponseSpeakableStarted(turnId, operationId), cancellationToken)
            .ConfigureAwait(false);
        return verdict.Accepted;
    }

    public bool TryPublishTextDelta(long turnId, long operationId, ResponseTextDeltaEventArgs args)
    {
        if (!IsCurrentOperation(turnId, operationId))
            return false;

        try
        {
            _events.PublishResponseTextDelta(args, turnId);
            return true;
        }
        catch (ObjectDisposedException)
        {
            return false;
        }
        catch (InvalidOperationException)
        {
            return false;
        }
    }

    public async ValueTask PublishResponseGeneratedAsync(long turnId, long operationId, string text, CancellationToken cancellationToken)
    {
        if (!IsCurrentOperation(turnId, operationId))
            return;

        _ = await _runtime.Control
            .EnqueueAsync(ControlMessage.ResponseGenerated(turnId, operationId, text), cancellationToken)
            .ConfigureAwait(false);
    }

    public async ValueTask PublishPlaybackCompletedAsync(
        long turnId,
        long operationId,
        string spokenText,
        TimeSpan duration,
        CancellationToken cancellationToken)
    {
        if (!IsCurrentOperation(turnId, operationId))
            throw new OperationCanceledException(cancellationToken);

        // Wait on runtime StoppingToken (not turn CTS) so normal retirement cannot self-cancel the completion ack.
        ControlVerdict verdict = await _runtime.Control
            .EnqueueAsync(ControlMessage.PlaybackCompleted(turnId, operationId, spokenText, duration), _runtime.StoppingToken)
            .ConfigureAwait(false);
        if (!verdict.Accepted)
            throw new OperationCanceledException(cancellationToken);
    }

    public async ValueTask PublishResponseTerminatedAsync(long turnId, long operationId, bool isFailure)
    {
        if (!_activeTurn.MatchesResponseOperation(turnId, operationId, allowUnattached: true))
            return;

        _ = await _runtime.Control
            .EnqueueAsync(ControlMessage.ResponseTerminated(turnId, operationId), CancellationToken.None)
            .ConfigureAwait(false);
    }
}
