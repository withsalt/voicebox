using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle;

namespace VoiceBox.Assistant.Runtime.Control.Controllers;

/// <summary>Admits a completed background result as a fresh, interruptible response turn bound to its owning user.</summary>
internal sealed class BackgroundResponsePlayback(
    TurnStateStore snapshots,
    ControlMailbox mailbox,
    ResponseCoordinator responses,
    AssistantLifecycle lifecycle)
{
    public async Task<BackgroundPlaybackResult> PlayAsync(
        string userId,
        string text,
        bool requireOwnerFocus,
        CancellationToken cancellationToken)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(userId);
        using var cancellation = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, lifecycle.Token);
        CancellationToken token = cancellation.Token;
        while (true)
        {
            token.ThrowIfCancellationRequested();
            TurnState observed = snapshots.Snapshot;
            if (requireOwnerFocus && !IsOwnerEligibleForPrivatePlayback(observed, userId))
                return BackgroundPlaybackResult.HeldByFocusChange;

            if (observed.ConversationState != AssistantState.Idle)
            {
                await snapshots.WaitForChangeAsync(observed, token).ConfigureAwait(false);
                continue;
            }

            long turnId = observed.NextTurnOrdinal;
            long operationId = mailbox.NextOperationId();
            ControlVerdict admission = await mailbox.EnqueueAsync(
                ControlMessage.BackgroundResponseStarted(turnId, operationId, userId, requireOwnerFocus),
                CancellationToken.None).ConfigureAwait(false);
            if (!admission.Accepted)
            {
                if (!mailbox.CanAcceptSignals || lifecycle.IsStopping)
                    return BackgroundPlaybackResult.Cancelled;

                TurnState latest = snapshots.Snapshot;
                if (requireOwnerFocus && !IsOwnerEligibleForPrivatePlayback(latest, userId))
                    return BackgroundPlaybackResult.HeldByFocusChange;

                if (ReferenceEquals(observed, latest))
                    await snapshots.WaitForChangeAsync(observed, token).ConfigureAwait(false);
                continue;
            }

            try
            {
                await responses.RunBackgroundTextTurnAsync(turnId, operationId, userId, text, token).ConfigureAwait(false);
            }
            catch (ResponseCoordinator.ResponseOperationAdmissionRejectedException)
            {
                // A user interruption won before the response attached its CTS.
                TurnState latest = snapshots.Snapshot;
                if (requireOwnerFocus && !IsOwnerEligibleForPrivatePlayback(latest, userId))
                    return BackgroundPlaybackResult.HeldByFocusChange;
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
            return BackgroundPlaybackResult.Played;
        }
    }

    private static bool IsOwnerEligibleForPrivatePlayback(TurnState state, string userId)
    {
        if (state.WakeMode == AssistantWakeMode.WaitingForWakeWord)
            return false;
        if (!string.Equals(state.SessionFocusUserId, userId, StringComparison.Ordinal))
            return false;
        if (state.Authorization == TurnAuthorizationStatus.PendingSpeaker)
            return false;
        return state.ActiveUserId is null || string.Equals(state.ActiveUserId, userId, StringComparison.Ordinal);
    }
}
