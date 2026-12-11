using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;

namespace VoiceBox.Assistant.Modules.Recognition.State;

/// <summary>
/// Lock-free capture-phase state for a single recognition turn, guarded by RecognitionPipeline._lock.
/// </summary>
internal sealed class RecognitionCaptureState
{
    private readonly Queue<float[]> _pendingAudio = new();

    public string? SessionId { get; private set; }

    public bool SpeechEndedBeforeAsrReady { get; private set; }

    public TimeSpan PendingSpeechDuration { get; private set; }

    public void Prepare() => ResetRuntimeFields();

    public SpeakingDecision ObserveAudio(long turnId, AssistantState conversationState, ReadOnlySpan<float> audio, int capacity)
    {
        if (SessionId is not null)
        {
            return new SpeakingDecision(
                SpeakingDecisionKind.FeedAsr,
                SessionId,
                ResponseToCancel: null,
                InterruptedTurnId: 0,
                OldState: conversationState,
                TurnId: turnId,
                0,
                0,
                0,
                0,
                0,
                0,
                0,
                default);
        }

        if (!SpeechEndedBeforeAsrReady && conversationState == AssistantState.Listening)
        {
            if (_pendingAudio.Count >= capacity)
            {
                return new SpeakingDecision(
                    SpeakingDecisionKind.RecognitionQueueOverflow,
                    AsrSessionId: null,
                    ResponseToCancel: null,
                    InterruptedTurnId: 0,
                    OldState: conversationState,
                    TurnId: turnId,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    0,
                    default);
            }

            _pendingAudio.Enqueue(audio.ToArray());
        }

        return default;
    }

    public SpeechEndedDecision ObserveSpeechEnded(long turnId, AssistantState conversationState, TimeSpan duration)
    {
        if (SessionId is not null)
            return new SpeechEndedDecision(SpeechEndedDecisionKind.ReadyForRecognition, SessionId, turnId, duration, 0, 0, 0, 0, default);

        if (conversationState != AssistantState.Listening)
            return default;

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

    public bool CanEnterRecognizing(string asrSessionId, AssistantState conversationState)
        => StringComparer.Ordinal.Equals(SessionId, asrSessionId) && conversationState is AssistantState.Listening or AssistantState.Recognizing;

    public bool CommitEnterRecognizing(string asrSessionId)
    {
        if (!StringComparer.Ordinal.Equals(SessionId, asrSessionId))
            return false;

        ResetRuntimeFields();
        return true;
    }

    public void CommitStartFailure() => ResetRuntimeFields();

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
