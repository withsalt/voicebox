using System.Diagnostics;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Tests.Fakes;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class ControlPlaneLatencyAndAllocationTests
{
    [Fact]
    public void CriticalLane_TryEnqueueAndTryRead_SteadyState_IsZeroAllocation()
    {
        using var mailbox = new ControlMailbox();
        ControlMessage message = ControlMessage.SpeechAudioAvailable();

        for (int i = 0; i < 4; i++)
        {
            Assert.True(mailbox.TryEnqueueCritical(in message));
            Assert.True(mailbox.TryReadCriticalForTest(out _));
        }

        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 100; i++)
        {
            Assert.True(mailbox.TryEnqueueCritical(in message));
            Assert.True(mailbox.TryReadCriticalForTest(out _));
        }
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;

        Assert.Equal(0, allocated);
    }

    [Fact]
    public async Task CriticalLane_EnqueueToDispatchLatency_StaysWithinCallbackBudget()
    {
        const int samples = 80;
        using var mailbox = new ControlMailbox();
        var dispatched = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var latenciesMs = new double[samples];
        var enqueueTicks = new long[samples];
        int received = 0;

        mailbox.Bind(new DelegateMailboxHandler(message =>
        {
            int idx = (int)message.TurnId;
            if (idx >= 0 && idx < samples)
            {
                long now = Stopwatch.GetTimestamp();
                latenciesMs[idx] = (now - Volatile.Read(ref enqueueTicks[idx])) * 1000.0 / Stopwatch.Frequency;
                if (Interlocked.Increment(ref received) == samples)
                    dispatched.TrySetResult(true);
            }
            return ValueTask.FromResult(ControlVerdict.Rejected);
        }));
        mailbox.EnsureStarted();

        for (int i = 0; i < samples; i++)
        {
            ControlMessage message = ControlMessage.PlaybackTransportStarted(i);
            Volatile.Write(ref enqueueTicks[i], Stopwatch.GetTimestamp());
            Assert.True(mailbox.TryEnqueueCritical(in message));
            await Task.Delay(1);
        }

        await dispatched.Task.WaitAsync(TimeSpan.FromSeconds(5));
        mailbox.RequestStop();
        mailbox.WaitForCompletion();

        Array.Sort(latenciesMs);
        double p99 = latenciesMs[(int)Math.Floor((samples - 1) * 0.99)];
        double max = latenciesMs[^1];
        Assert.True(p99 <= 20.0, $"Expected p99 <= 20ms (1 callback period), got {p99:F2}ms.");
        Assert.True(max <= 40.0, $"Expected max <= 40ms (2 callback periods), got {max:F2}ms.");
    }

    [Fact]
    public async Task HostEnqueueSpeechAndStopCurrentSpeechPlayback_ReservedPublicApi_WorksEndToEnd()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        SpeechEnqueueResult result = await harness.Assistant.EnqueueSpeechAsync("系统播报测试");
        Assert.True(result.RequestId > 0);
        await result.Completion.WaitAsync(TimeSpan.FromSeconds(5));

        harness.Assistant.StopCurrentSpeechPlayback();
        await harness.Assistant.StopAsync();
    }

    private sealed class DelegateMailboxHandler(Func<ControlMessage, ValueTask<ControlVerdict>> onMessage, Action<AssistantFailure>? onFault = null) : IControlMailboxHandler
    {
        public ValueTask<ControlVerdict> HandleMessageAsync(ControlMessage message, CancellationToken cancellationToken) => onMessage(message);
        public void HandleTerminalFault(AssistantFailure failure) => onFault?.Invoke(failure);
    }
}
