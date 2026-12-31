using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Recognition.Contracts;
using VoiceBox.Assistant.Capabilities.Recognition.Models;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Events;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>识别管线薄适配器：单向桥接识别事件到 <see cref="ControlChannel"/>、<see cref="ActiveTurnHolder"/> 与 <see cref="AssistantEventDispatcher"/>。</summary>
internal sealed class RecognitionRuntimeObserver(
    ControlChannel control,
    ActiveTurnHolder activeTurn,
    AssistantEventDispatcher events) : IRecognitionObserver
{
    private readonly ControlChannel _control = control ?? throw new ArgumentNullException(nameof(control));
    private readonly ActiveTurnHolder _activeTurn = activeTurn ?? throw new ArgumentNullException(nameof(activeTurn));
    private readonly AssistantEventDispatcher _events = events ?? throw new ArgumentNullException(nameof(events));

    public async Task<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string providerSessionId, CancellationToken cancellationToken)
    {
        ControlVerdict verdict = await _control
            .EnqueueAsync(ControlMessage.RecognitionStarted(turnId, providerSessionId), cancellationToken)
            .ConfigureAwait(false);
        return verdict.Accepted;
    }

    public async Task PublishRecognitionFailedAsync(RecognitionOutcome outcome, CancellationToken cancellationToken)
        => _ = await _control.EnqueueAsync(ControlMessage.RecognitionFailed(outcome.TurnId), cancellationToken).ConfigureAwait(false);

    public void OnAudioSnapshotCaptured(long turnId, ReadOnlyMemory<float> samples) => _activeTurn.TryGet(turnId)?.StoreRecognitionAudio(samples);

    public bool TryResolvePreviewSpeaker(long turnId, out AssistantUserIdentity speaker) => _events.TryResolvePreviewSpeaker(turnId, out speaker);

    public void PublishUserSpeaking(long turnId, UserSpeakingEventArgs args)
    {
        try { _events.PublishUserSpeaking(args, turnId); }
        catch (ObjectDisposedException) { }
        catch (InvalidOperationException) { }
    }
}
