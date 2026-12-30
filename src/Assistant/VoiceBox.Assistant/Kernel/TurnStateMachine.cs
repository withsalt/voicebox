using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;

namespace VoiceBox.Assistant.Kernel;

/// <summary>
/// Pure, stateless turn state machine. Enforces all legal conversation state transitions,
/// single-talk authorization gating, single-step atomic playback barge-in, per-turn immutable
/// user binding, and EO-18 per-turn idempotency via <see cref="TurnOnceFlags"/>.
/// Zero I/O, zero mutable state, zero runtime dependencies.
/// </summary>
internal static class TurnStateMachine
{
    public static bool TryWakeModeChanged(TurnState current, AssistantWakeMode toMode, out TurnState next, bool clearSessionFocus = false)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (current.WakeMode == toMode)
        {
            next = current;
            return false;
        }

        next = current with
        {
            WakeMode = toMode,
            SessionFocusUserId = clearSessionFocus ? null : current.SessionFocusUserId,
        };
        return true;
    }

    public static bool TryWakeModeChanged(
        TurnState current,
        AssistantWakeMode expectedFromMode,
        AssistantWakeMode toMode,
        out TurnState next,
        bool clearSessionFocus = false)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (current.WakeMode != expectedFromMode || current.WakeMode == toMode)
        {
            next = current;
            return false;
        }

        next = current with
        {
            WakeMode = toMode,
            SessionFocusUserId = clearSessionFocus ? null : current.SessionFocusUserId,
        };
        return true;
    }

    public static bool TrySetSessionFocus(TurnState current, string? sessionFocusUserId, out TurnState next)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (string.Equals(current.SessionFocusUserId, sessionFocusUserId, StringComparison.Ordinal))
        {
            next = current;
            return false;
        }

        next = current with { SessionFocusUserId = sessionFocusUserId };
        return true;
    }

    public static bool TryStartListening(
        TurnState current,
        long turnId,
        TurnAuthorizationStatus authorization,
        out TurnState next,
        string? activeUserId = null,
        TurnUserAuthSource authSource = TurnUserAuthSource.None)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (current.ConversationState != AssistantState.Idle ||
            turnId <= 0 ||
            turnId != current.NextTurnOrdinal ||
            authorization is not (TurnAuthorizationStatus.NotRequired or TurnAuthorizationStatus.PendingSpeaker or TurnAuthorizationStatus.Authorized))
        {
            next = current;
            return false;
        }

        next = current with
        {
            ConversationState = AssistantState.Listening,
            TurnId = turnId,
            NextTurnOrdinal = checked(turnId + 1),
            ActiveUserId = activeUserId,
            AuthSource = authSource,
            SessionFocusUserId = activeUserId ?? current.SessionFocusUserId,
            Authorization = authorization,
            IsPlaybackBargeIn = false,
            CompletedFlags = TurnOnceFlags.None,
        };
        return true;
    }

    public static bool TryInterruptThinking(
        TurnState current,
        long ownerTurnId,
        long newTurnId,
        out TurnState next,
        string? activeUserId = null,
        TurnUserAuthSource authSource = TurnUserAuthSource.None)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (current.ConversationState != AssistantState.Thinking ||
            ownerTurnId <= 0 ||
            ownerTurnId != current.TurnId ||
            newTurnId <= 0 ||
            newTurnId != current.NextTurnOrdinal)
        {
            next = current;
            return false;
        }

        next = current with
        {
            ConversationState = AssistantState.Listening,
            TurnId = newTurnId,
            NextTurnOrdinal = checked(newTurnId + 1),
            ActiveUserId = activeUserId,
            AuthSource = authSource,
            SessionFocusUserId = activeUserId ?? current.SessionFocusUserId,
            Authorization = TurnAuthorizationStatus.NotRequired,
            IsPlaybackBargeIn = false,
            CompletedFlags = TurnOnceFlags.None,
        };
        return true;
    }

    /// <summary>
    /// Single-step atomic playback barge-in transition: Speaking(ownerTurnId) -> Listening(newTurnId).
    /// Replaces the legacy 3-step ValidationTurn round-trip (EO-14 explicitly retired).
    /// </summary>
    public static bool TryAcceptPlaybackBargeIn(
        TurnState current,
        long ownerTurnId,
        long newTurnId,
        out TurnState next,
        string? activeUserId = null,
        TurnUserAuthSource authSource = TurnUserAuthSource.None)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (current.ConversationState != AssistantState.Speaking ||
            ownerTurnId <= 0 ||
            ownerTurnId != current.TurnId ||
            newTurnId <= 0 ||
            newTurnId != current.NextTurnOrdinal)
        {
            next = current;
            return false;
        }

        next = current with
        {
            ConversationState = AssistantState.Listening,
            TurnId = newTurnId,
            NextTurnOrdinal = checked(newTurnId + 1),
            ActiveUserId = activeUserId,
            AuthSource = authSource,
            SessionFocusUserId = activeUserId ?? current.SessionFocusUserId,
            Authorization = TurnAuthorizationStatus.NotRequired,
            IsPlaybackBargeIn = true,
            CompletedFlags = TurnOnceFlags.None,
        };
        return true;
    }

    public static bool TryRecognitionReady(TurnState current, long turnId, out TurnState next)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (!IsCurrent(current, turnId) ||
            current.ConversationState != AssistantState.Listening ||
            current.CompletedFlags.HasFlag(TurnOnceFlags.RecognitionReady))
        {
            next = current;
            return false;
        }

        next = current with
        {
            ConversationState = AssistantState.Recognizing,
            CompletedFlags = current.CompletedFlags | TurnOnceFlags.RecognitionReady,
        };
        return true;
    }

    public static bool TryResolveSingleTalkAuthorization(
        TurnState current,
        long turnId,
        TurnAuthorizationStatus authorization,
        out TurnState next,
        string? matchedUserId = null)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (!IsCurrent(current, turnId) ||
            current.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing) ||
            current.Authorization != TurnAuthorizationStatus.PendingSpeaker ||
            authorization is not (TurnAuthorizationStatus.Authorized
                or TurnAuthorizationStatus.DeniedMismatch
                or TurnAuthorizationStatus.DeniedInsufficientEvidence
                or TurnAuthorizationStatus.DeniedUnavailable))
        {
            next = current;
            return false;
        }

        bool authorized = authorization == TurnAuthorizationStatus.Authorized;
        next = current with
        {
            Authorization = authorization,
            ActiveUserId = authorized ? (matchedUserId ?? current.ActiveUserId) : null,
            AuthSource = authorized ? TurnUserAuthSource.SingleTalkVoiceprint : current.AuthSource,
            SessionFocusUserId = authorized && matchedUserId is not null ? matchedUserId : current.SessionFocusUserId,
        };
        return true;
    }

    public static bool TryRecognitionCompleted(TurnState current, long turnId, out TurnState next)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (!IsCurrent(current, turnId) ||
            current.ConversationState is not (AssistantState.Listening or AssistantState.Recognizing) ||
            current.CompletedFlags.HasFlag(TurnOnceFlags.RecognitionCompleted) ||
            current.Authorization == TurnAuthorizationStatus.PendingSpeaker ||
            current.IsAuthorizationDenied)
        {
            next = current;
            return false;
        }

        next = current with
        {
            ConversationState = AssistantState.Thinking,
            IsPlaybackBargeIn = false,
            CompletedFlags = current.CompletedFlags | TurnOnceFlags.RecognitionCompleted,
        };
        return true;
    }

    public static bool TryStartWakeupKeywordTurn(
        TurnState current,
        long turnId,
        out TurnState next,
        string? activeUserId = null,
        TurnUserAuthSource authSource = TurnUserAuthSource.None)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (current.ConversationState != AssistantState.Idle ||
            current.WakeMode != AssistantWakeMode.ContinuousConversation ||
            turnId <= 0 ||
            turnId != current.NextTurnOrdinal)
        {
            next = current;
            return false;
        }

        next = current with
        {
            ConversationState = AssistantState.Thinking,
            TurnId = turnId,
            NextTurnOrdinal = checked(turnId + 1),
            ActiveUserId = activeUserId,
            AuthSource = authSource,
            SessionFocusUserId = activeUserId ?? current.SessionFocusUserId,
            Authorization = TurnAuthorizationStatus.NotRequired,
            IsPlaybackBargeIn = false,
            CompletedFlags = TurnOnceFlags.RecognitionCompleted,
        };
        return true;
    }

    public static bool TryStartBackgroundResponse(
        TurnState current,
        long turnId,
        out TurnState next,
        string? userId = null,
        bool requireOwnerFocus = false)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (current.ConversationState != AssistantState.Idle || turnId <= 0 || turnId != current.NextTurnOrdinal)
        {
            next = current;
            return false;
        }

        // EO-25 atomic privacy gate: a private background turn may only enter when its owning user
        // is actively focused and the assistant has not returned to wake-word sleep.
        if (requireOwnerFocus
            && (current.WakeMode == AssistantWakeMode.WaitingForWakeWord
                || !string.Equals(current.SessionFocusUserId, userId, StringComparison.Ordinal)))
        {
            next = current;
            return false;
        }

        // Background playback is NOT voiceprint authentication: bind ActiveUserId for TTS/events
        // while preserving SessionFocusUserId so a Public background turn can never hijack focus
        // or unlock another user's held private inbox.
        next = current with
        {
            ConversationState = AssistantState.Thinking,
            TurnId = turnId,
            NextTurnOrdinal = checked(turnId + 1),
            ActiveUserId = userId,
            AuthSource = userId is not null ? TurnUserAuthSource.BackgroundOwner : TurnUserAuthSource.None,
            SessionFocusUserId = current.SessionFocusUserId,
            Authorization = TurnAuthorizationStatus.NotRequired,
            IsPlaybackBargeIn = false,
            CompletedFlags = TurnOnceFlags.None,
        };
        return true;
    }

    public static bool TryRecordResponseGenerated(TurnState current, long turnId, out TurnState next)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (!IsCurrent(current, turnId) ||
            current.ConversationState is not (AssistantState.Thinking or AssistantState.Speaking) ||
            current.CompletedFlags.HasFlag(TurnOnceFlags.ResponseGenerated))
        {
            next = current;
            return false;
        }

        next = current with { CompletedFlags = current.CompletedFlags | TurnOnceFlags.ResponseGenerated };
        return true;
    }

    public static bool TryPlaybackStarted(TurnState current, long turnId, out TurnState next, out bool stateChanged)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (!IsCurrent(current, turnId) || current.ConversationState is not (AssistantState.Thinking or AssistantState.Speaking))
        {
            next = current;
            stateChanged = false;
            return false;
        }

        stateChanged = current.ConversationState == AssistantState.Thinking;
        TurnOnceFlags flags = current.CompletedFlags | TurnOnceFlags.PlaybackStarted;
        next = stateChanged || flags != current.CompletedFlags
            ? current with
            {
                ConversationState = AssistantState.Speaking,
                CompletedFlags = flags,
            }
            : current;
        return true;
    }

    public static bool TryPlaybackCompleted(TurnState current, long turnId, out TurnState next)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (!IsCurrent(current, turnId) ||
            current.ConversationState != AssistantState.Speaking ||
            current.CompletedFlags.HasFlag(TurnOnceFlags.AssistantReplied))
        {
            next = current;
            return false;
        }

        next = current with
        {
            ConversationState = AssistantState.Idle,
            ActiveUserId = null,
            AuthSource = TurnUserAuthSource.None,
            Authorization = TurnAuthorizationStatus.NotRequired,
            IsPlaybackBargeIn = false,
            CompletedFlags = current.CompletedFlags | TurnOnceFlags.AssistantReplied | TurnOnceFlags.TurnCompleted,
        };
        return true;
    }

    public static bool TryReturnToIdle(TurnState current, long turnId, out TurnState next)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (!IsCurrent(current, turnId) ||
            current.ConversationState == AssistantState.Idle ||
            current.CompletedFlags.HasFlag(TurnOnceFlags.TurnCompleted))
        {
            next = current;
            return false;
        }

        next = current with
        {
            ConversationState = AssistantState.Idle,
            ActiveUserId = null,
            AuthSource = TurnUserAuthSource.None,
            Authorization = TurnAuthorizationStatus.NotRequired,
            IsPlaybackBargeIn = false,
            CompletedFlags = current.CompletedFlags | TurnOnceFlags.TurnCompleted,
        };
        return true;
    }

    public static bool TryWakeupInterrupt(TurnState current, long interruptedTurnId, long nextTurnId, out TurnState next, out bool hadActivePlayback)
    {
        ArgumentNullException.ThrowIfNull(current);
        if (!IsCurrent(current, interruptedTurnId) ||
            current.ConversationState == AssistantState.Idle ||
            nextTurnId <= 0 ||
            nextTurnId != current.NextTurnOrdinal)
        {
            next = current;
            hadActivePlayback = false;
            return false;
        }

        hadActivePlayback = current.ConversationState is AssistantState.Speaking or AssistantState.Thinking;
        next = current with
        {
            ConversationState = AssistantState.Idle,
            ActiveUserId = null,
            AuthSource = TurnUserAuthSource.None,
            NextTurnOrdinal = checked(nextTurnId + 1),
            Authorization = TurnAuthorizationStatus.NotRequired,
            IsPlaybackBargeIn = false,
            CompletedFlags = current.CompletedFlags | TurnOnceFlags.TurnCompleted,
        };
        return true;
    }

    private static bool IsCurrent(TurnState current, long turnId) => turnId > 0 && turnId == current.TurnId;
}
