using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;

namespace VoiceBox.Assistant.Modules.Recognition.State;

/// <summary>
/// Lock-free capture-phase state machine for a single recognition turn.
/// Owned by <see cref="RecognitionTurn"/> and guarded exclusively by <see cref="Controllers.RecognitionModule"/>'s lock.
/// </summary>
internal sealed class RecognitionCaptureState
{
    private readonly Queue<float[]> _pendingAudio = new();

    public string? SessionId { get; private set; }

    public bool IsValidation { get; private set; }

    public bool SpeechEndedBeforeAsrReady { get; private set; }

    public TimeSpan PendingSpeechDuration { get; private set; }

    public int PendingAudioCount => _pendingAudio.Count;

    public void Prepare()
    {
        IsValidation = false;
        ResetRuntimeFields();
    }

    public void SetValidation(bool isValidation) => IsValidation = isValidation;

    public SpeakingDecision ObserveAudio(
        long turnId,
        long activeTurnId,
        AssistantState conversationState,
        ReadOnlySpan<float> audio,
        BargeInValidationCaptureSnapshot validation,
        int capacity)
    {
        if (SessionId is not null)
        {
            bool isValidation = IsValidation;
            return new SpeakingDecision(
                SpeakingDecisionKind.FeedAsr,
                SessionId,
                ResponseToCancel: isValidation ? validation.ResponseCancellation : null,
                InterruptedTurnId: isValidation ? validation.InterruptedTurnId : 0,
                OldState: conversationState,
                TurnId: isValidation ? validation.TurnId : activeTurnId,
                ConfirmedCandidateSamples: 0,
                ConfirmedCandidateRms: 0,
                ConfirmedConfirmationSamples: 0,
                ConfirmedConfirmationRms: 0,
                ConfirmationMinDurationMs: 0,
                ConfirmationMinRms: 0,
                ConfirmationInitialSuppressionMs: 0,
                ConfirmedBargeInDiagnostics: default);
        }

        // Once an endpoint has been observed before ASR admission, later capture belongs to the next
        // utterance and must not be appended to the completed turn. Validation is the exception: its
        // endpoint is allowed to race session startup and buffered tail audio stays with that turn.
        if (!SpeechEndedBeforeAsrReady && (validation.TurnId != 0 || conversationState == AssistantState.Listening))
        {
            if (_pendingAudio.Count >= capacity)
            {
                return new SpeakingDecision(
                    SpeakingDecisionKind.RecognitionQueueOverflow,
                    AsrSessionId: null,
                    ResponseToCancel: null,
                    InterruptedTurnId: validation.InterruptedTurnId,
                    OldState: conversationState,
                    TurnId: turnId,
                    ConfirmedCandidateSamples: 0,
                    ConfirmedCandidateRms: 0,
                    ConfirmedConfirmationSamples: 0,
                    ConfirmedConfirmationRms: 0,
                    ConfirmationMinDurationMs: 0,
                    ConfirmationMinRms: 0,
                    ConfirmationInitialSuppressionMs: 0,
                    ConfirmedBargeInDiagnostics: default);
            }

            _pendingAudio.Enqueue(audio.ToArray());
        }

        return default;
    }

    public SpeechEndedDecision ObserveSpeechEnded(long turnId, long validationTurnId, AssistantState conversationState, TimeSpan duration)
    {
        if (SessionId is not null)
            return new SpeechEndedDecision(SpeechEndedDecisionKind.ReadyForRecognition, SessionId, turnId, duration, 0, 0, 0, 0, default);

        if (conversationState != AssistantState.Listening && validationTurnId == 0)
            return default;

        IsValidation = validationTurnId != 0;
        SpeechEndedBeforeAsrReady = true;
        PendingSpeechDuration = duration;
        return new SpeechEndedDecision(SpeechEndedDecisionKind.WaitingForAsrStart, AsrSessionId: null, turnId, duration, 0, 0, 0, 0, default);
    }

    public void DrainPendingInto(List<float[]> destination)
    {
        while (_pendingAudio.TryDequeue(out float[]? audio))
            destination.Add(audio);
    }

    public void PublishAttachedSession(string sessionId, out bool speechAlreadyEnded, out TimeSpan speechDuration)
    {
        SessionId = sessionId;
        speechAlreadyEnded = SpeechEndedBeforeAsrReady;
        speechDuration = PendingSpeechDuration;
        SpeechEndedBeforeAsrReady = false;
        PendingSpeechDuration = TimeSpan.Zero;
    }

    public bool CanEnterRecognizing(string asrSessionId, AssistantState conversationState, out bool isValidationTurn)
    {
        isValidationTurn = false;
        if (!StringComparer.Ordinal.Equals(SessionId, asrSessionId))
            return false;

        if (IsValidation)
        {
            isValidationTurn = true;
            return true;
        }

        return conversationState is AssistantState.Listening or AssistantState.Recognizing;
    }

    public bool CommitEnterRecognizing(string asrSessionId, bool isValidationTurn)
    {
        if (!StringComparer.Ordinal.Equals(SessionId, asrSessionId) || IsValidation != isValidationTurn)
            return false;

        ResetRuntimeFields();
        return true;
    }

    public void CommitStartFailure() => ResetRuntimeFields();

    public void ClearSessionId() => SessionId = null;

    public string? TakeSessionAndClear()
    {
        string? sessionId = SessionId;
        ResetRuntimeFields();
        return sessionId;
    }

    private void ResetRuntimeFields()
    {
        SessionId = null;
        _pendingAudio.Clear();
        SpeechEndedBeforeAsrReady = false;
        PendingSpeechDuration = TimeSpan.Zero;
    }
}
