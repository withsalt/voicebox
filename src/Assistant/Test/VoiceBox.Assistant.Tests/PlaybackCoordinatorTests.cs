using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Assistant.Modules.Response.Adapters;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Tests.Fakes;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class PlaybackCoordinatorTests
{
    [Fact]
    public async Task StopOwnedPlayback_RepeatedStopDoesNotClearStartupGuardAgain()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var startupGuard = new PlaybackStartupGuard();
        using var coordinator = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            frontend.Output,
            startupGuard,
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBufferMs = 0, PlaybackPrerollMs = 0 },
            16000,
            1);
        using var runCancellation = new CancellationTokenSource();
        _ = coordinator.Start(runCancellation.Token);

        var streamStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechEnqueueResult submission = await coordinator.EnqueueAsync(ownerTurnId: 1, WaitForCancellationAsync(streamStarted), CancellationToken.None);
        await streamStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.True(coordinator.StopOwnedPlayback(1));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => submission.Completion);
        startupGuard.Start(1000);

        Assert.True(coordinator.StopOwnedPlayback(1));
        Assert.True(startupGuard.RemainingMilliseconds > 0);
    }

    [Fact]
    public async Task StopOwnedPlayback_NeverStopsHostSpeechOrNewerTurn_WhileStopCurrentStopsHostSpeech()
    {
        // Acceptance gate §6.3 #2: owner-scoped StopOwnedPlayback(turnId) must NEVER stop host
        // speech (ownerTurnId == null) or a newer turn, while reserved StopCurrentSpeechPlayback
        // stops whatever is active including host speech.
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var startupGuard = new PlaybackStartupGuard();
        using var coordinator = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            frontend.Output,
            startupGuard,
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBufferMs = 0, PlaybackPrerollMs = 0 },
            16000,
            1);
        using var runCancellation = new CancellationTokenSource();
        _ = coordinator.Start(runCancellation.Token);

        // 1. Active host speech (ownerTurnId == null) must ignore StopOwnedPlayback(turnId).
        var hostStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechEnqueueResult hostSpeech = await coordinator.EnqueueAsync(ownerTurnId: null, WaitForCancellationAsync(hostStarted), CancellationToken.None);
        await hostStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Null(coordinator.ActiveOwnerTurnId);
        Assert.False(coordinator.StopOwnedPlayback(1));
        Assert.Equal(PlaybackStopOutcome.NotOwned, coordinator.TryStopActivePlayback(expectedOwnerTurnId: 1));
        Assert.False(hostSpeech.Completion.IsCompleted);

        // Reserved public StopCurrentSpeechPlayback stops host speech cleanly.
        coordinator.StopCurrentSpeechPlayback();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => hostSpeech.Completion);

        // 2. Turn 2 active: a late StopOwnedPlayback(1) must NEVER kill Turn 2.
        var turn2Started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechEnqueueResult turn2 = await coordinator.EnqueueAsync(ownerTurnId: 2, WaitForCancellationAsync(turn2Started), CancellationToken.None);
        await turn2Started.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(2, coordinator.ActiveOwnerTurnId);
        Assert.False(coordinator.StopOwnedPlayback(1));
        Assert.Equal(PlaybackStopOutcome.NotOwned, coordinator.TryStopActivePlayback(expectedOwnerTurnId: 1));
        Assert.False(turn2.Completion.IsCompleted);

        // Owner-matched StopOwnedPlayback(2) stops Turn 2 cleanly.
        Assert.True(coordinator.StopOwnedPlayback(2));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn2.Completion);
    }

    [Fact]
    public async Task ResponseCoordinator_UnrequestedProviderTimeout_PublishesFailureWhileExplicitCancelPublishesNonFailure()
    {
        var options = new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBufferMs = 0, PlaybackPrerollMs = 0 };
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var startupGuard = new PlaybackStartupGuard();
        using var playback = new SpeechPlaybackCoordinator(new FakeTtsService(), frontend.Output, startupGuard, NullLogger.Instance, options, 16000, 1);
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        var slots = new TurnSlots();
        var inputGate = new InputGate();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        await using var events = new AssistantEventPublisher(this, stateStore, NullLogger.Instance, startWorker: false);
        var faults = new BargeInDataPlaneController(detector: null, mailbox, lifecycle);
        var echoGuard = new PlaybackTextEchoGuard();
        var conversation = new ScriptedConversationSession();
        var adapter = new ConversationResponseAdapter(conversation, 16000, 1);
        using var coordinator = new ResponseCoordinator(
            options,
            bargeInInstalled: false,
            adapter,
            playback,
            mailbox,
            stateStore,
            slots,
            inputGate,
            lifecycle,
            events,
            startupGuard,
            NullLogger.Instance,
            faults,
            echoGuard);

        using var runCts = new CancellationTokenSource();
        _ = playback.Start(runCts.Token);

        var terminated = new List<ControlMessage>();
        mailbox.Bind(new RecordingMailboxHandler(terminated));
        mailbox.EnsureStarted();

        // Turn 1: Unrequested TaskCanceledException from LLM (e.g. HttpClient timeout) must publish isFailure=true (BUG-017).
        Assert.True(TurnStateMachine.TryStartListening(stateStore.Snapshot, 1, TurnAuthorizationStatus.NotRequired, out TurnState listening1));
        Assert.True(TurnStateMachine.TryRecognitionCompleted(listening1, 1, out TurnState thinking1));
        stateStore.Publish(thinking1);
        slots.BeginTurn(1);
        conversation.Mode = ScriptedConversationMode.ThrowUnrequestedTimeout;

        await Assert.ThrowsAsync<TaskCanceledException>(
            () => coordinator.RunRecognizedTextTurnAsync(1, "查一下天气", CancellationToken.None, operationId: 1, runtimeCancellationToken: runCts.Token));
        slots.RetireTurn(1);

        // Turn 2: Explicit cancellation via ResponseCoordinator.Cancel(2) must publish isFailure=false.
        Assert.True(TurnStateMachine.TryReturnToIdle(thinking1, 1, out TurnState idle1));
        Assert.True(TurnStateMachine.TryStartListening(idle1, 2, TurnAuthorizationStatus.NotRequired, out TurnState listening2));
        Assert.True(TurnStateMachine.TryRecognitionCompleted(listening2, 2, out TurnState thinking2));
        stateStore.Publish(thinking2);
        slots.BeginTurn(2);
        conversation.StreamEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        conversation.Mode = ScriptedConversationMode.WaitForCancellation;

        Task turn2Task = coordinator.RunRecognizedTextTurnAsync(2, "取消这个回合", CancellationToken.None, operationId: 2, runtimeCancellationToken: runCts.Token);
        await conversation.StreamEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(coordinator.Cancel(2));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn2Task);
        slots.RetireTurn(2);

        await playback.StopAsync();
        mailbox.RequestStop();
        mailbox.WaitForCompletion();

        lock (terminated)
        {
            Assert.Equal(2, terminated.Count);
            Assert.Equal(1, terminated[0].TurnId);
            Assert.True(terminated[0].Flag);
            Assert.Equal("VBX-RESP-001", terminated[0].Failure.Code);

            Assert.Equal(2, terminated[1].TurnId);
            Assert.False(terminated[1].Flag);
        }
    }

    private enum ScriptedConversationMode
    {
        ThrowUnrequestedTimeout,
        WaitForCancellation,
    }

    private sealed class ScriptedConversationSession : IConversationSession
    {
        public string ConversationId => "conv-test";
        public ScriptedConversationMode Mode { get; set; }
        public TaskCompletionSource? StreamEntered { get; set; }

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            StreamEntered?.TrySetResult();
            if (Mode == ScriptedConversationMode.ThrowUnrequestedTimeout)
                throw new TaskCanceledException("Simulated LLM HTTP timeout.");

            await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
            yield break;
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class RecordingMailboxHandler(List<ControlMessage> terminated) : IControlMailboxHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message)
        {
            if (message.Kind == ControlMessageKind.ResponseTerminated)
            {
                lock (terminated)
                    terminated.Add(message);
            }

            return new ControlVerdict(Accepted: true, StateChanged: false);
        }

        public void HandleTerminalFault(AssistantFailure failure) { }
    }

    private static async IAsyncEnumerable<SpeakableTextDelta> WaitForCancellationAsync(
        TaskCompletionSource started,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        started.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
        yield break;
    }
}
