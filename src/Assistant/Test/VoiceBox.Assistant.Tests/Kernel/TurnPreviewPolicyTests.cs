using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Extensions;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class TurnPreviewPolicyTests
{
    [Theory]
    [InlineData(AssistantState.Listening, "NotRequired", 5, 5, true)]
    [InlineData(AssistantState.Listening, "Authorized", 5, 5, true)]
    [InlineData(AssistantState.Recognizing, "NotRequired", 5, 5, true)]
    [InlineData(AssistantState.Recognizing, "Authorized", 5, 5, true)]
    [InlineData(AssistantState.Listening, "PendingSpeaker", 5, 5, false)]
    [InlineData(AssistantState.Listening, "DeniedMismatch", 5, 5, false)]
    [InlineData(AssistantState.Listening, "DeniedInsufficientEvidence", 5, 5, false)]
    [InlineData(AssistantState.Listening, "DeniedUnavailable", 5, 5, false)]
    [InlineData(AssistantState.Recognizing, "PendingSpeaker", 5, 5, false)]
    [InlineData(AssistantState.Idle, "NotRequired", 5, 5, false)]
    [InlineData(AssistantState.Thinking, "NotRequired", 5, 5, false)]
    [InlineData(AssistantState.Speaking, "NotRequired", 5, 5, false)]
    [InlineData(AssistantState.Stopped, "NotRequired", 5, 5, false)]
    [InlineData(AssistantState.Listening, "NotRequired", 5, 6, false)]
    [InlineData(AssistantState.Listening, "NotRequired", 0, 0, false)]
    public void AllowsSpeakingPreview_EnforcesStateTurnIdAndAuthorization(
        AssistantState state,
        string authorizationName,
        long snapshotTurnId,
        long sessionTurnId,
        bool expected)
    {
        var snapshot = new TurnSnapshot
        {
            ConversationState = state,
            TurnId = snapshotTurnId,
            Authorization = Enum.Parse<TurnAuthorizationStatus>(authorizationName),
        };

        Assert.Equal(expected, snapshot.AllowsSpeakingPreview(sessionTurnId));
    }

    [Fact]
    public async Task OrderedPublicationBoundary_DeliversUserSpeakingInOrderAndIsolatesSubscriberFaults()
    {
        var sender = new object();
        var dispatcher = new AssistantEventDispatcher(sender, NullLogger.Instance);
        var events = new List<string>();
        var senders = new List<object?>();
        dispatcher.UserSpeaking += (_, _) => throw new InvalidOperationException("bad subscriber");
        dispatcher.UserSpeaking += (s, e) =>
        {
            senders.Add(s);
            events.Add($"speaking:{e.Text}|{e.CommittedText}|{e.UncommittedText}|{e.Language}");
        };
        dispatcher.UserSpoke += (s, e) =>
        {
            senders.Add(s);
            events.Add($"spoke:{e.Text}");
        };

        await using var boundary = new OrderedPublicationBoundary(dispatcher);
        var state = new MutableTurnStateView(new TurnSnapshot
        {
            ConversationState = AssistantState.Listening,
            TurnId = 3,
            Authorization = TurnAuthorizationStatus.NotRequired,
        });
        var sink = new RecognitionPreviewSink(state, boundary);

        Assert.True(sink.AllowsPublish(3));
        Assert.False(sink.AllowsPublish(4));

        sink.Publish(new UserSpeakingEventArgs { Text = "你好", CommittedText = "你", UncommittedText = "好", Language = "zh" });
        boundary.RaiseUserSpoke(new UserSpokeEventArgs { Text = "你好世界", SpeechDuration = TimeSpan.FromMilliseconds(300) });
        await boundary.DrainAsync();

        Assert.Equal(["speaking:你好|你|好|zh", "spoke:你好世界"], events);
        Assert.All(senders, actual => Assert.Same(sender, actual));
    }

    [Fact]
    public async Task RecognitionPreviewSink_SwallowsShutdownErrorsAfterBoundaryDisposal()
    {
        var dispatcher = new AssistantEventDispatcher(new object(), NullLogger.Instance);
        var boundary = new OrderedPublicationBoundary(dispatcher);
        var state = new MutableTurnStateView(new TurnSnapshot
        {
            ConversationState = AssistantState.Listening,
            TurnId = 1,
            Authorization = TurnAuthorizationStatus.NotRequired,
        });
        var sink = new RecognitionPreviewSink(state, boundary);
        await boundary.DisposeAsync();

        Exception? error = Record.Exception(() => sink.Publish(new UserSpeakingEventArgs { Text = "late" }));
        Assert.Null(error);
    }

    private sealed class MutableTurnStateView(TurnSnapshot snapshot) : ITurnStateView
    {
        public TurnSnapshot Snapshot { get; set; } = snapshot;

        public AssistantState ConversationState => Snapshot.ConversationState;

        public long TurnId => Snapshot.TurnId;

        public long NextTurnOrdinal => Snapshot.NextTurnOrdinal;

        public long ValidationTurnId => Snapshot.ValidationTurnId;

        public bool IsCurrentTurn(long turnId) => Snapshot.TurnId == turnId;
    }
}
