using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Composition.Wiring.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Contracts;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Lifecycle.Models;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Runtime.TurnContext;

namespace VoiceBox.Assistant.Runtime;

/// <summary>
/// Narrow facade over the AssistantRuntime Shell. It assembles nothing itself: Composition hands
/// it a finished collaborator set, and it only exposes the runtime lifecycle plus the read-only
/// projections the public API needs. Every conversation responsibility lives in a collaborator.
/// </summary>
internal sealed class AssistantRuntime : IDisposable
{
    private readonly AssistantRuntimeLifecycle _lifecycle;
    private readonly AssistantEventDispatcher _events;
    private readonly ITurnStateView _turnState;
    private readonly SpeechBoundaryIngress _speechIngress;
    private readonly TurnContextStore _turnContexts;
    private readonly DeferredRecognitionLedger _deferredRecognition;
    private readonly IWakeupModule? _wakeup;
    private readonly PlaybackModule _speechPlayback;

    public AssistantRuntime(AssistantRuntimeCompositionServices services)
    {
        ArgumentNullException.ThrowIfNull(services);
        _lifecycle = services.Lifecycle;
        _events = services.Events;
        _turnState = services.TurnState;
        _speechIngress = services.SpeechBoundary;
        _turnContexts = services.TurnContexts;
        _deferredRecognition = services.DeferredRecognition;
        _wakeup = services.Wakeup;
        _speechPlayback = services.SpeechPlayback;
        _lifecycle.Bind(this);
    }

    public AssistantState State
        => _lifecycle.State is AssistantRuntimeLifecycleState.Stopped or AssistantRuntimeLifecycleState.Disposed
            ? AssistantState.Stopped
            : _turnState.ConversationState == AssistantState.Idle && _speechIngress.HasPendingListeningProjection
                ? AssistantState.Listening
                : _turnState.ConversationState;

    public AssistantWakeMode WakeMode => _wakeup?.Mode ?? AssistantWakeMode.Disabled;

    internal int ActiveTurnContextCount => _turnContexts.Count;

    internal int DeferredRecognitionReadyTurnCount => _deferredRecognition.Count;

    public ValueTask<SpeechEnqueueResult> EnqueueSpeechAsync(
        string text,
        SpeechPlaybackQueuePosition queuePosition = SpeechPlaybackQueuePosition.Tail,
        CancellationToken cancellationToken = default)
        => _speechPlayback.EnqueueSpeechAsync(text, queuePosition, cancellationToken);

    public void StopCurrentSpeechPlayback() => _speechPlayback.StopCurrentSpeechPlayback();

    public event EventHandler<AssistantStateChangedEventArgs>? StateChanged
    {
        add => _events.StateChanged += value;
        remove => _events.StateChanged -= value;
    }

    public event EventHandler<AssistantWakeModeChangedEventArgs>? WakeModeChanged
    {
        add => _events.WakeModeChanged += value;
        remove => _events.WakeModeChanged -= value;
    }

    public event EventHandler<AssistantWakeupDetectedEventArgs>? WakeupDetected
    {
        add => _events.WakeupDetected += value;
        remove => _events.WakeupDetected -= value;
    }

    public event EventHandler<UserSpeakingEventArgs>? UserSpeaking
    {
        add => _events.UserSpeaking += value;
        remove => _events.UserSpeaking -= value;
    }

    public event EventHandler<UserSpokeEventArgs>? UserSpoke
    {
        add => _events.UserSpoke += value;
        remove => _events.UserSpoke -= value;
    }

    public event EventHandler<BargeInValidationEventArgs>? BargeInValidation
    {
        add => _events.BargeInValidation += value;
        remove => _events.BargeInValidation -= value;
    }

    public event EventHandler<AssistantFaultedEventArgs>? Faulted
    {
        add => _events.Faulted += value;
        remove => _events.Faulted -= value;
    }

    public event EventHandler<AssistantTextEventArgs>? AssistantText
    {
        add => _events.AssistantText += value;
        remove => _events.AssistantText -= value;
    }

    public event EventHandler<AssistantResponseGeneratedEventArgs>? AssistantResponseGenerated
    {
        add => _events.AssistantResponseGenerated += value;
        remove => _events.AssistantResponseGenerated -= value;
    }

    public event EventHandler<AssistantReplyEventArgs>? AssistantReplied
    {
        add => _events.AssistantReplied += value;
        remove => _events.AssistantReplied -= value;
    }

    public Task StartAsync(CancellationToken ct = default) => _lifecycle.StartAsync(ct);

    public Task StopAsync() => _lifecycle.StopAsync();

    public void Dispose() => _lifecycle.Dispose();
}
