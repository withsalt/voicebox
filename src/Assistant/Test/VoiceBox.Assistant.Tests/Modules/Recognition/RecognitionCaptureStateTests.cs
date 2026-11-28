using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Recognition.State;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RecognitionCaptureStateTests
{
    [Fact]
    public void PreSessionAudio_IsBufferedUpToCapacityAndStopsAfterEndpoint()
    {
        var state = new RecognitionCaptureState();
        state.Prepare();

        Assert.Equal(SpeakingDecisionKind.None, state.ObserveAudio(1, 1, AssistantState.Listening, [0.1f], default, capacity: 2).Kind);
        Assert.Equal(SpeakingDecisionKind.None, state.ObserveAudio(1, 1, AssistantState.Listening, [0.2f], default, capacity: 2).Kind);
        SpeakingDecision overflow = state.ObserveAudio(1, 1, AssistantState.Listening, [0.3f], default, capacity: 2);
        Assert.Equal(SpeakingDecisionKind.RecognitionQueueOverflow, overflow.Kind);
        Assert.Equal(1, overflow.TurnId);

        SpeechEndedDecision ended = state.ObserveSpeechEnded(1, validationTurnId: 0, AssistantState.Listening, TimeSpan.FromMilliseconds(350));
        Assert.Equal(SpeechEndedDecisionKind.WaitingForAsrStart, ended.Kind);
        Assert.True(state.SpeechEndedBeforeAsrReady);

        // Once speech ended before ASR admission, later frames are ignored instead of overflowing.
        Assert.Equal(SpeakingDecisionKind.None, state.ObserveAudio(1, 1, AssistantState.Listening, [0.4f], default, capacity: 2).Kind);

        var drained = new List<float[]>();
        state.DrainPendingInto(drained);
        Assert.Equal(2, drained.Count);
        Assert.Equal([0.1f], drained[0]);
        Assert.Equal([0.2f], drained[1]);
        Assert.Equal(0, state.PendingAudioCount);
    }

    [Fact]
    public void PublishAttachedSession_TransfersEndpointStateAndEnablesDirectFeedAndRecognizing()
    {
        var state = new RecognitionCaptureState();
        state.ObserveSpeechEnded(5, validationTurnId: 0, AssistantState.Listening, TimeSpan.FromMilliseconds(420));

        state.PublishAttachedSession("sess-5", out bool speechAlreadyEnded, out TimeSpan duration);
        Assert.True(speechAlreadyEnded);
        Assert.Equal(TimeSpan.FromMilliseconds(420), duration);
        Assert.False(state.SpeechEndedBeforeAsrReady);
        Assert.Equal("sess-5", state.SessionId);

        SpeakingDecision live = state.ObserveAudio(5, 5, AssistantState.Listening, [0.5f], default, capacity: 16);
        Assert.Equal(SpeakingDecisionKind.FeedAsr, live.Kind);
        Assert.Equal("sess-5", live.AsrSessionId);
        Assert.Equal(5, live.TurnId);

        SpeechEndedDecision ready = state.ObserveSpeechEnded(5, validationTurnId: 0, AssistantState.Listening, TimeSpan.FromMilliseconds(500));
        Assert.Equal(SpeechEndedDecisionKind.ReadyForRecognition, ready.Kind);
        Assert.Equal("sess-5", ready.AsrSessionId);

        Assert.False(state.CanEnterRecognizing("other", AssistantState.Listening, out _));
        Assert.False(state.CanEnterRecognizing("sess-5", AssistantState.Idle, out _));
        Assert.True(state.CanEnterRecognizing("sess-5", AssistantState.Listening, out bool isValidation));
        Assert.False(isValidation);

        Assert.False(state.CommitEnterRecognizing("sess-5", isValidationTurn: true));
        Assert.True(state.CommitEnterRecognizing("sess-5", isValidationTurn: false));
        Assert.Null(state.SessionId);
    }

    [Fact]
    public void ValidationCapture_PropagatesCancellationContextAndAllowsRecognizingFromSpeaking()
    {
        using var responseCts = new CancellationTokenSource();
        var validation = new BargeInValidationCaptureSnapshot(TurnId: 9, InterruptedTurnId: 8, ResponseCancellation: responseCts);
        var state = new RecognitionCaptureState();
        state.SetValidation(true);
        state.PublishAttachedSession("val-9", out bool ended, out _);
        Assert.False(ended);

        SpeakingDecision feed = state.ObserveAudio(9, activeTurnId: 8, AssistantState.Speaking, [0.9f], validation, capacity: 16);
        Assert.Equal(SpeakingDecisionKind.FeedAsr, feed.Kind);
        Assert.Equal("val-9", feed.AsrSessionId);
        Assert.Equal(9, feed.TurnId);
        Assert.Equal(8, feed.InterruptedTurnId);
        Assert.Same(responseCts, feed.ResponseToCancel);

        Assert.True(state.CanEnterRecognizing("val-9", AssistantState.Speaking, out bool isValidation));
        Assert.True(isValidation);
        Assert.Equal("val-9", state.TakeSessionAndClear());
        Assert.Null(state.SessionId);
    }

    [Fact]
    public void RecognitionTurn_ReportsEmptyOnlyWhenAllPerTurnStateIsReleased()
    {
        var turn = new RecognitionTurn();
        Assert.True(turn.IsEmpty);

        turn.FeederPending.Enqueue([0.1f]);
        Assert.False(turn.IsEmpty);
        turn.FeederPending.Clear();
        Assert.True(turn.IsEmpty);

        RecognitionCaptureState capture = turn.GetOrCreateCapture();
        capture.Prepare();
        Assert.False(turn.IsEmpty);

        turn.Capture = null;
        Assert.True(turn.IsEmpty);
    }
}
