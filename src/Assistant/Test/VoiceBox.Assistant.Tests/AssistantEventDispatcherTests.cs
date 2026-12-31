using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Events;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class AssistantEventDispatcherTests(ITestOutputHelper output)
{
    [Fact]
    public async Task TurnFence_DropsLateDeltasAndPreviewsForRetiredTurns_AllowsNewerTurn()
    {
        // Arrange (BUG-04: zero-lock FIFO fence inside AssistantEventDispatcher).
        var store = new StateStore();
        await using var dispatcher = new AssistantEventDispatcher(new object(), store, NullLogger.Instance, startWorker: true);
        var deltas = new List<string>();
        var previews = new List<string>();
        dispatcher.ResponseTextDelta += (_, e) => deltas.Add(e.Text);
        dispatcher.UserSpeaking += (_, e) => previews.Add(e.Text);

        // Act
        dispatcher.PublishResponseTextDelta(new ResponseTextDeltaEventArgs { Text = "turn1-before", IsThinking = false }, turnId: 1);
        dispatcher.PublishUserSpeaking(new UserSpeakingEventArgs { Text = "preview1-before" }, turnId: 1);
        dispatcher.PublishTurnFence(retiredTurnId: 1);
        dispatcher.PublishResponseTextDelta(new ResponseTextDeltaEventArgs { Text = "turn1-stale-after-fence", IsThinking = false }, turnId: 1);
        dispatcher.PublishUserSpeaking(new UserSpeakingEventArgs { Text = "preview1-stale-after-fence" }, turnId: 1);
        dispatcher.PublishResponseTextDelta(new ResponseTextDeltaEventArgs { Text = "turn2-fresh", IsThinking = false }, turnId: 2);
        dispatcher.PublishUserSpeaking(new UserSpeakingEventArgs { Text = "preview2-fresh" }, turnId: 2);
        await dispatcher.DrainAsync();

        // Assert
        Assert.Equal(["turn1-before", "turn2-fresh"], deltas);
        Assert.Equal(["preview1-before", "preview2-fresh"], previews);
    }

    [Fact]
    public async Task PublishTerminalStopped_AfterWorkerFault_StillDeliversStoppedOnceWithoutThrowing()
    {
        // Arrange (BUG-11)
        var store = new StateStore();
        await using var dispatcher = new AssistantEventDispatcher(new object(), store, NullLogger.Instance, startWorker: true);
        int stoppedCount = 0;
        AssistantState? fromState = null;
        dispatcher.StateChanged += (_, e) =>
        {
            if (e.To == AssistantState.Stopped)
            {
                Interlocked.Increment(ref stoppedCount);
                fromState = e.From;
            }
        };

        // Act: Simulate worker fault, then publish terminal Stopped twice + non-terminal events.
        dispatcher.ReportFault(new InvalidOperationException("simulated-worker-fault"));
        Assert.True(dispatcher.IsFaulted);

        dispatcher.PublishStateChanged(AssistantState.Listening, AssistantState.Stopped);
        dispatcher.PublishTerminalStopped(AssistantState.Idle);
        dispatcher.PublishWakeModeChanged(AssistantWakeMode.Disabled, AssistantWakeMode.WaitingForWakeWord);
        dispatcher.PublishUserSpoke(new UserSpokeEventArgs { Text = "hi", SpeechDuration = TimeSpan.FromMilliseconds(100) });
        dispatcher.PublishResponseTextDelta(new ResponseTextDeltaEventArgs { Text = "ok", IsThinking = false }, turnId: 1);
        await dispatcher.DrainAsync();

        // Assert: Terminal Stopped delivered exactly once despite faulted worker.
        Assert.Equal(1, Volatile.Read(ref stoppedCount));
        Assert.Equal(AssistantState.Listening, fromState);
    }

    [Fact]
    public async Task PublishTerminalStopped_WhenUnstarted_DeliversStoppedWithoutStartingWorker()
    {
        // Arrange (BUG-17)
        var store = new StateStore();
        await using var dispatcher = new AssistantEventDispatcher(new object(), store, NullLogger.Instance, startWorker: false);
        var received = new List<(AssistantState From, AssistantState To)>();
        dispatcher.StateChanged += (_, e) => received.Add((e.From, e.To));

        // Act
        dispatcher.PublishTerminalStopped(AssistantState.Idle);
        await dispatcher.DrainAsync();

        // Assert
        Assert.False(dispatcher.IsStarted);
        Assert.Single(received);
        Assert.Equal((AssistantState.Idle, AssistantState.Stopped), received[0]);
    }

    [Fact]
    public async Task TryResolvePreviewSpeaker_UsesSingleStateStoreSnapshotAndIdentityLookup()
    {
        // Arrange
        var store = new StateStore();
        var lookup = new StubIdentityLookup(new AssistantUserIdentity("alice", "Alice", "owner", IsAuthenticated: true));
        await using var dispatcher = new AssistantEventDispatcher(new object(), store, NullLogger.Instance, identityLookup: lookup, startWorker: false);

        // Created phase rejects preview.
        Assert.False(dispatcher.TryResolvePreviewSpeaker(turnId: 1, out _));

        // Running + Listening + Authorized resolves alice cleanly.
        Assert.True(store.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(store.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(store.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Listening,
            TurnId = 1,
            ActiveUserId = "alice",
            Authorization = TurnAuthorizationStatus.Authorized,
        }, out _, out AssistantSnapshot listening));

        Assert.True(dispatcher.TryResolvePreviewSpeaker(turnId: 1, out AssistantUserIdentity speaker));
        Assert.Equal("alice", speaker.UserId);
        Assert.Equal("Alice", speaker.DisplayName);
        Assert.True(speaker.IsAuthenticated);

        // Wrong turnId or PendingSpeaker rejects preview.
        Assert.False(dispatcher.TryResolvePreviewSpeaker(turnId: 2, out _));
        Assert.True(store.TryCommitTurnState(listening.TurnVersion, listening.ToTurnState() with
        {
            Authorization = TurnAuthorizationStatus.PendingSpeaker,
        }, out _, out _));
        Assert.False(dispatcher.TryResolvePreviewSpeaker(turnId: 1, out _));
    }

    [Fact]
    public async Task UnsubscribedEvents_40kThroughputAndSubscribedFifoOrdering()
    {
        // Arrange
        var store = new StateStore();
        await using var dispatcher = new AssistantEventDispatcher(new object(), store, NullLogger.Instance, startWorker: true);

        for (int i = 0; i < 100; i++)
        {
            dispatcher.PublishStateChanged(AssistantState.Idle, AssistantState.Listening);
            dispatcher.PublishWakeModeChanged(AssistantWakeMode.WaitingForWakeWord, AssistantWakeMode.ContinuousConversation);
        }
        await dispatcher.DrainAsync();

        // Act
        long startTs = Stopwatch.GetTimestamp();
        for (int i = 0; i < 20_000; i++)
        {
            dispatcher.PublishStateChanged(AssistantState.Idle, AssistantState.Listening);
            dispatcher.PublishWakeModeChanged(AssistantWakeMode.WaitingForWakeWord, AssistantWakeMode.ContinuousConversation);
        }
        await dispatcher.DrainAsync();
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        // Assert subscribed events still deliver exact FIFO payloads.
        var receivedStates = new List<(AssistantState From, AssistantState To)>();
        var receivedModes = new List<(AssistantWakeMode From, AssistantWakeMode To)>();
        dispatcher.StateChanged += (_, e) => receivedStates.Add((e.From, e.To));
        dispatcher.WakeModeChanged += (_, e) => receivedModes.Add((e.From, e.To));
        dispatcher.PublishStateChanged(AssistantState.Listening, AssistantState.Thinking);
        dispatcher.PublishWakeModeChanged(AssistantWakeMode.ContinuousConversation, AssistantWakeMode.WaitingForWakeWord);
        await dispatcher.DrainAsync();

        Assert.Single(receivedStates);
        Assert.Equal((AssistantState.Listening, AssistantState.Thinking), receivedStates[0]);
        Assert.Single(receivedModes);
        Assert.Equal((AssistantWakeMode.ContinuousConversation, AssistantWakeMode.WaitingForWakeWord), receivedModes[0]);
        output.WriteLine($"AssistantEventDispatcher (40k unsubscribed state+wake events): {elapsedMs:F3} ms");
    }

    [Fact]
    public async Task UnstartedDispose_NeverStartsWorkerTask()
    {
        // Arrange
        var store = new StateStore();
        var dispatcher = new AssistantEventDispatcher(new object(), store, NullLogger.Instance, startWorker: false);

        // Act
        await dispatcher.DisposeAsync();

        // Assert
        Assert.False(dispatcher.IsStarted);
        Assert.True(dispatcher.Completion.IsCompletedSuccessfully);
    }

    private sealed class StubIdentityLookup(AssistantUserIdentity identity) : IUserIdentityLookup
    {
        public AssistantUserIdentity Resolve(string? userId) => userId is null ? AssistantUserIdentity.Default : identity;
    }
}
