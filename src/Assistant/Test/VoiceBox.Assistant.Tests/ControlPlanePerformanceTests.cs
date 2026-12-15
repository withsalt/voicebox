using Microsoft.Extensions.Logging.Abstractions;
using System.Diagnostics;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class ControlPlanePerformanceTests(ITestOutputHelper output)
{
    [Fact]
    public async Task ControlMailbox_NormalAndCritical_ThroughputAndSemantics()
    {
        using var mailbox = new ControlMailbox();
        int handled = 0;
        mailbox.Bind(new CountingHandler(() => Interlocked.Increment(ref handled)));
        mailbox.EnsureStarted();

        // Warmup
        for (int i = 0; i < 200; i++)
            _ = await mailbox.EnqueueAsync(ControlMessage.TurnCompleted(i, false));

        long startTs = Stopwatch.GetTimestamp();
        const int normalCount = 10_000;
        for (int i = 0; i < normalCount; i++)
        {
            ControlVerdict v = await mailbox.EnqueueAsync(ControlMessage.TurnCompleted(i, false));
            Assert.True(v.Accepted);
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        // Verify barrier & post-barrier rejection semantics.
        await mailbox.DrainAndCloseIngressAsync();
        Assert.False(mailbox.CanAcceptSignals);
        ControlVerdict afterBarrier = await mailbox.EnqueueAsync(ControlMessage.TurnCompleted(999, false));
        Assert.False(afterBarrier.Accepted);

        mailbox.RequestStop();
        mailbox.WaitForCompletion();
        Assert.Equal(normalCount + 200, Volatile.Read(ref handled));
        output.WriteLine($"ControlMailbox.EnqueueAsync ({normalCount} round-trips): {elapsedMs:F3} ms");
    }

    [Fact]
    public async Task AssistantEventPublisher_UnsubscribedEvents_Benchmarks()
    {
        var stateStore = new TurnStateStore();
        await using var publisher = new AssistantEventPublisher(new object(), stateStore, NullLogger.Instance, startWorker: true);

        // Warmup
        for (int i = 0; i < 100; i++)
        {
            publisher.PublishStateChanged(AssistantState.Idle, AssistantState.Listening);
            publisher.PublishWakeModeChanged(AssistantWakeMode.WaitingForWakeWord, AssistantWakeMode.ContinuousConversation);
        }
        await publisher.DrainAsync();

        long startTs = Stopwatch.GetTimestamp();
        for (int i = 0; i < 20_000; i++)
        {
            publisher.PublishStateChanged(AssistantState.Idle, AssistantState.Listening);
            publisher.PublishWakeModeChanged(AssistantWakeMode.WaitingForWakeWord, AssistantWakeMode.ContinuousConversation);
        }
        await publisher.DrainAsync();
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        // Verify subscribed events still deliver exact payloads in FIFO order.
        var receivedStates = new List<(AssistantState From, AssistantState To)>();
        var receivedModes = new List<(AssistantWakeMode From, AssistantWakeMode To)>();
        publisher.StateChanged += (_, e) => receivedStates.Add((e.From, e.To));
        publisher.WakeModeChanged += (_, e) => receivedModes.Add((e.From, e.To));
        publisher.PublishStateChanged(AssistantState.Listening, AssistantState.Thinking);
        publisher.PublishWakeModeChanged(AssistantWakeMode.ContinuousConversation, AssistantWakeMode.WaitingForWakeWord);
        await publisher.DrainAsync();

        Assert.Single(receivedStates);
        Assert.Equal((AssistantState.Listening, AssistantState.Thinking), receivedStates[0]);
        Assert.Single(receivedModes);
        Assert.Equal((AssistantWakeMode.ContinuousConversation, AssistantWakeMode.WaitingForWakeWord), receivedModes[0]);

        output.WriteLine($"AssistantEventPublisher (40k unsubscribed state+wake events): {elapsedMs:F3} ms");
    }

    private sealed class CountingHandler(Action onHandle) : IControlMailboxHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message)
        {
            onHandle();
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }

        public void HandleTerminalFault(AssistantFailure failure) { }
    }
}
