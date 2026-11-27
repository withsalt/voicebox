using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Modules.TurnBoundary.Contracts;
using VoiceBox.Assistant.Modules.Wakeup.Contracts;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Lifecycle.Models;
using VoiceBox.Assistant.Runtime.TurnContext;

namespace VoiceBox.Assistant.Runtime.Control.Handlers;

/// <summary>
/// Control-plane handler for admitted wakeup observations and in-session wake-word interruptions.
/// Drains <see cref="WakeupObservationQueue"/> on the single control consumer and commits wakeup
/// observation and interruption signals linearly via <see cref="TurnCommitPort"/>.
/// </summary>
internal sealed class WakeupHandler
{
    private readonly WakeupObservationQueue _observations;
    private readonly ITurnStateView _turnState;
    private readonly TurnCommitPort _commit;
    private readonly IWakeupModule? _wakeup;
    private readonly ITurnBoundarySource _turnBoundary;
    private readonly TurnCompletionCoordinator _turns;
    private readonly BargeInDataPlaneController _bargeInDataPlane;
    private readonly NearEndDataPlane? _nearEnd;
    private readonly IRecognitionSessionControlPort _recognition;
    private readonly AssistantTaskSupervisor _tasks;
    private readonly InputGate _gate;
    private readonly ILogger _logger;

    public WakeupHandler(
        WakeupObservationQueue observations,
        ITurnStateView turnState,
        TurnCommitPort commit,
        IWakeupModule? wakeup,
        ITurnBoundarySource turnBoundary,
        TurnCompletionCoordinator turns,
        BargeInDataPlaneController bargeInDataPlane,
        NearEndDataPlane? nearEnd,
        IRecognitionSessionControlPort recognition,
        AssistantTaskSupervisor tasks,
        InputGate gate,
        ILogger logger)
    {
        _observations = observations ?? throw new ArgumentNullException(nameof(observations));
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _commit = commit ?? throw new ArgumentNullException(nameof(commit));
        _wakeup = wakeup;
        _turnBoundary = turnBoundary ?? throw new ArgumentNullException(nameof(turnBoundary));
        _turns = turns ?? throw new ArgumentNullException(nameof(turns));
        _bargeInDataPlane = bargeInDataPlane ?? throw new ArgumentNullException(nameof(bargeInDataPlane));
        _nearEnd = nearEnd;
        _recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));
        _tasks = tasks ?? throw new ArgumentNullException(nameof(tasks));
        _gate = gate ?? throw new ArgumentNullException(nameof(gate));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public void HandleWakeupObserved(long operationId)
    {
        if (!_observations.TryTake(operationId, out WakeupAudioDecision decision))
            return;

        TurnSignal observedSignal = TurnSignal.WakeupObserved(
            operationId,
            decision.OldMode,
            decision.NewMode,
            decision.Wakeup is not null,
            decision.Wakeup?.Keyword ?? string.Empty,
            decision.Wakeup?.Score ?? 0,
            decision.Wakeup?.Threshold ?? 0,
            decision.Wakeup?.DurationMs ?? 0,
            decision.Wakeup?.StartTimeMs ?? 0,
            decision.TriggerKind switch
            {
                WakeupTriggerKind.InitialWakeup => KernelWakeupTriggerKind.InitialWakeup,
                WakeupTriggerKind.InSessionWakeup => KernelWakeupTriggerKind.InSessionWakeup,
                _ => KernelWakeupTriggerKind.None,
            });
        KernelCommitResult observedKernel = _commit.CommitRequired(observedSignal, "wakeup-Observed");
        if (!observedKernel.Accepted || decision.TriggerKind != WakeupTriggerKind.InSessionWakeup || decision.Wakeup is null)
            return;

        // Wake word is a high-confidence command to start over, even when regular barge-in is enabled.
        if (!_turns.TryObserveWakeupInterrupt(_turnState.NextTurnOrdinal, out WakeupInterruptDecision interrupt))
            return;

        _logger.LogDebug(
            "会话内唤醒词命中, 以唤醒词打断当前回复: keyword={Keyword}, oldState={OldState}, interruptedTurnId={InterruptedTurnId}, newTurnId={TurnId}.",
            decision.Wakeup.Keyword,
            interrupt.OldState,
            interrupt.InterruptedTurnId,
            interrupt.TurnId);

        KernelCommitResult interruptKernel = _commit.CommitRequired(
            TurnSignal.CancelRequested(interrupt.InterruptedTurnId, interrupt.TurnId, "wakeup-interrupt"),
            "wakeup-Interrupt");
        if (!interruptKernel.Accepted)
            return;

        _wakeup?.MarkUserActivity();
        _turnBoundary.Reset();
        _bargeInDataPlane.ResetAll();
        _nearEnd?.Reset();
        if (decision.ReplayAudio is { Length: > 0 } replay)
            _turnBoundary.Observe(replay);
        if (!_turns.CommitWakeupInterrupt(interrupt))
            throw new InvalidOperationException("Wakeup interruption observation could not be committed after Kernel acceptance.");

        // The physical stop of the interrupted reply was issued by the Kernel's owner-scoped
        // StopPlayback/ClearPlaybackQueue effects during the commit above; only the borrowed
        // response source is cancelled here so the response pipeline unwinds promptly.
        try { interrupt.ResponseToCancel?.Cancel(); }
        catch (ObjectDisposedException) { }
        if (interrupt.AsrSessionIdToCleanup is not null)
        {
            _tasks.Track(
                _recognition.CleanupAbandonedAsrSessionAsync(interrupt.AsrSessionIdToCleanup),
                "recognition.cleanup-abandoned-session",
                interrupt.TurnId,
                AssistantTaskFaultPolicy.ObserveAndLog);
        }

        _gate.Open();
    }
}
