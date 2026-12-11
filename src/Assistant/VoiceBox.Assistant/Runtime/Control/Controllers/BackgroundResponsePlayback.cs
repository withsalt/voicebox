using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle;

namespace VoiceBox.Assistant.Runtime.Control.Controllers;

/// <summary>Admits a completed background result as a fresh, interruptible response turn.</summary>
internal sealed class BackgroundResponsePlayback(
    TurnStateStore snapshots,
    ControlMailbox mailbox,
    ResponseCoordinator responses,
    AssistantLifecycle lifecycle)
{
    public async Task PlayAsync(string text, CancellationToken cancellationToken)
    {
        using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, lifecycle.Token);
        CancellationToken token = cancellation.Token;
        while (true)
        {
            token.ThrowIfCancellationRequested();
            TurnState observed = snapshots.Snapshot;
            if (observed.ConversationState != AssistantState.Idle)
            {
                await snapshots.WaitForChangeAsync(observed, token).ConfigureAwait(false);
                continue;
            }

            long turnId = observed.NextTurnOrdinal;
            long operationId = mailbox.NextOperationId();
            ControlVerdict admission = await mailbox.EnqueueAsync(
                ControlMessage.BackgroundResponseStarted(turnId, operationId),
                CancellationToken.None).ConfigureAwait(false);
            if (!admission.Accepted)
            {
                if (!mailbox.CanAcceptSignals || lifecycle.IsStopping)
                    return;
                if (ReferenceEquals(observed, snapshots.Snapshot))
                    await snapshots.WaitForChangeAsync(observed, token).ConfigureAwait(false);
                continue;
            }

            try
            {
                await responses.RunBackgroundTextTurnAsync(turnId, operationId, text, token).ConfigureAwait(false);
            }
            catch (ResponseCoordinator.ResponseOperationAdmissionRejectedException)
            {
                // A user interruption won before the response attached its CTS.
            }
            finally
            {
                try
                {
                    _ = await mailbox.EnqueueAsync(
                        ControlMessage.TurnCompleted(turnId, endConversationRequested: false),
                        CancellationToken.None).ConfigureAwait(false);
                }
                catch (OperationCanceledException) when (lifecycle.IsStopping || mailbox.HasTerminalFault) { }
                catch (InvalidOperationException) when (lifecycle.IsStopping || mailbox.HasTerminalFault) { }
            }
            return;
        }
    }
}
