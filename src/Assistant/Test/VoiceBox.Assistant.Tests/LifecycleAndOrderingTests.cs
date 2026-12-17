using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Tests.Fakes;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class LifecycleAndOrderingTests
{
    [Fact]
    public async Task StartAsync_CalledTwice_ThrowsInvalidOperationException()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        await Assert.ThrowsAsync<InvalidOperationException>(() => harness.Assistant.StartAsync());
        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task StopAsync_BeforeStartAndRepeatedly_IsIdempotent()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StopAsync();
        await harness.Assistant.StartAsync();
        await harness.Assistant.StopAsync();
        await harness.Assistant.StopAsync();
    }

    [Fact]
    public async Task Dispose_DoesNotDisposeBorrowedProviders()
    {
        var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();
        await harness.Assistant.StopAsync();
        harness.Dispose();

        Assert.False(harness.Record.Disposed);
        Assert.False(harness.Play.Disposed);
        Assert.False(harness.Vad.Disposed);
        Assert.False(harness.Asr.Disposed);
        Assert.False(harness.Conversation.Disposed);
        Assert.False(harness.Tts.Disposed);
    }

    [Fact]
    public async Task BasicTurn_EmitsStrictEventOrdering_AndPreviewBeforeUserSpoke()
    {
        using var harness = new TestAssistantHarness();
        var previewSent = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Asr.PreviewSnapshots = ["你好"];
        harness.Asr.StreamPreviewEmitted = previewSent;
        harness.Asr.ResultText = "你好世界";

        bool throwingSubscriberInvoked = false;
        harness.Assistant.StateChanged += (_, args) =>
        {
            if (args.To == AssistantState.Listening)
            {
                throwingSubscriberInvoked = true;
                throw new InvalidOperationException("Subscriber failure must not break runtime publication.");
            }
        };
        await harness.Assistant.StartAsync();

        float[] voiced = new float[4000];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);
        await previewSent.Task.WaitAsync(TimeSpan.FromSeconds(5));
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(250));

        await harness.WaitForIdleAfterReplyAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync();

        IReadOnlyList<string> events = harness.Events;
        int listeningIndex = IndexOf(events, "State:Idle->Listening");
        int userSpeakingIndex = IndexOf(events, "UserSpeaking:你好");
        int recognizingIndex = IndexOf(events, "State:Listening->Recognizing");
        int userSpokeIndex = IndexOf(events, "UserSpoke:你好世界");
        int thinkingIndex = IndexOf(events, "State:Recognizing->Thinking");
        int speakingIndex = IndexOf(events, "State:Thinking->Speaking");
        int assistantTextIndex = IndexOf(events, "AssistantText:你好，");
        int responseGeneratedIndex = IndexOf(events, "AssistantResponseGenerated:你好，我在。");
        int repliedIndex = IndexOf(events, "AssistantReplied:你好，我在。");
        int returnIdleIndex = IndexOf(events, "State:Speaking->Idle");

        Assert.True(listeningIndex >= 0);
        Assert.True(userSpeakingIndex > listeningIndex && userSpeakingIndex < userSpokeIndex);
        Assert.True(recognizingIndex > listeningIndex && recognizingIndex < userSpokeIndex);
        Assert.True(userSpokeIndex < thinkingIndex);
        Assert.True(thinkingIndex < speakingIndex);
        Assert.True(speakingIndex < assistantTextIndex);
        Assert.True(assistantTextIndex < responseGeneratedIndex);
        Assert.True(responseGeneratedIndex < repliedIndex);
        Assert.True(repliedIndex < returnIdleIndex);
        Assert.True(throwingSubscriberInvoked);
    }

    [Fact]
    public void TurnStateMachine_PlaybackBargeIn_IsSingleStepAtomicTransition()
    {
        TurnState speaking = TurnState.Initial with
        {
            ConversationState = AssistantState.Speaking,
            TurnId = 1,
            NextTurnOrdinal = 2,
        };

        Assert.True(TurnStateMachine.TryAcceptPlaybackBargeIn(speaking, ownerTurnId: 1, newTurnId: 2, out TurnState listening));
        Assert.Equal(AssistantState.Listening, listening.ConversationState);
        Assert.Equal(2, listening.TurnId);
        Assert.Equal(3, listening.NextTurnOrdinal);
        Assert.True(listening.IsPlaybackBargeIn);
        Assert.Equal(TurnOnceFlags.None, listening.CompletedFlags);
        Assert.True(listening.AllowsSpeakingPreview(2));

        // Duplicate barge-in on stale ownerTurnId is rejected deterministically.
        Assert.False(TurnStateMachine.TryAcceptPlaybackBargeIn(listening, ownerTurnId: 1, newTurnId: 3, out _));
    }

    [Fact]
    public void TurnStateMachine_Eo18_RejectsDuplicateResponseGeneratedAndPlaybackCompleted()
    {
        TurnState thinking = TurnState.Initial with
        {
            ConversationState = AssistantState.Thinking,
            TurnId = 4,
            NextTurnOrdinal = 5,
        };

        Assert.True(TurnStateMachine.TryRecordResponseGenerated(thinking, 4, out TurnState generatedOnce));
        Assert.True(generatedOnce.CompletedFlags.HasFlag(TurnOnceFlags.ResponseGenerated));
        // Duplicate ResponseGenerated in same turn MUST be rejected (EO-18 / P0-3).
        Assert.False(TurnStateMachine.TryRecordResponseGenerated(generatedOnce, 4, out _));

        Assert.True(TurnStateMachine.TryPlaybackStarted(generatedOnce, 4, out TurnState speaking, out bool changed));
        Assert.True(changed);
        // Duplicate ResponseGenerated even after moving to Speaking MUST still be rejected.
        Assert.False(TurnStateMachine.TryRecordResponseGenerated(speaking, 4, out _));

        Assert.True(TurnStateMachine.TryPlaybackCompleted(speaking, 4, out TurnState idle));
        Assert.Equal(AssistantState.Idle, idle.ConversationState);
        Assert.True(idle.CompletedFlags.HasFlag(TurnOnceFlags.AssistantReplied | TurnOnceFlags.TurnCompleted));
        // Duplicate PlaybackCompleted or ReturnToIdle MUST be rejected.
        Assert.False(TurnStateMachine.TryPlaybackCompleted(idle, 4, out _));
        Assert.False(TurnStateMachine.TryReturnToIdle(idle, 4, out _));
    }

    [Fact]
    public void TurnStateMachine_SingleTalkAuthorization_BlocksRecognitionUntilAuthorized()
    {
        Assert.True(TurnStateMachine.TryStartListening(TurnState.Initial, 1, TurnAuthorizationStatus.PendingSpeaker, out TurnState pending));
        Assert.False(pending.AllowsSpeakingPreview(1));
        Assert.False(TurnStateMachine.TryRecognitionCompleted(pending, 1, out _));

        Assert.True(TurnStateMachine.TryStartListening(TurnState.Initial, 1, TurnAuthorizationStatus.NotRequired, out TurnState notRequired));
        Assert.True(notRequired.AllowsSpeakingPreview(1));

        Assert.True(TurnStateMachine.TryResolveSingleTalkAuthorization(pending, 1, TurnAuthorizationStatus.Authorized, out TurnState authorized));
        Assert.True(authorized.AllowsSpeakingPreview(1));
        Assert.True(TurnStateMachine.TryRecognitionCompleted(authorized, 1, out TurnState thinking));
        Assert.Equal(AssistantState.Thinking, thinking.ConversationState);

        Assert.True(TurnStateMachine.TryResolveSingleTalkAuthorization(pending, 1, TurnAuthorizationStatus.DeniedMismatch, out TurnState deniedMismatch));
        Assert.False(deniedMismatch.AllowsSpeakingPreview(1));
        Assert.False(TurnStateMachine.TryRecognitionCompleted(deniedMismatch, 1, out _));
        Assert.True(TurnStateMachine.TryReturnToIdle(deniedMismatch, 1, out TurnState idle));
        Assert.Equal(AssistantState.Idle, idle.ConversationState);

        Assert.True(TurnStateMachine.TryResolveSingleTalkAuthorization(pending, 1, TurnAuthorizationStatus.DeniedUnavailable, out TurnState deniedUnavailable));
        Assert.False(deniedUnavailable.AllowsSpeakingPreview(1));

        bool insufficientResolved = TurnStateMachine.TryResolveSingleTalkAuthorization(
            pending,
            1,
            TurnAuthorizationStatus.DeniedInsufficientEvidence,
            out TurnState deniedInsufficient);
        Assert.True(insufficientResolved);
        Assert.False(deniedInsufficient.AllowsSpeakingPreview(1));
    }

    [Fact]
    public void TurnStateMachine_BackgroundResponseAndWakeupInterrupt_UpdateStateCleanly()
    {
        Assert.True(TurnStateMachine.TryStartBackgroundResponse(TurnState.Initial, 1, out TurnState thinking));
        Assert.Equal(AssistantState.Thinking, thinking.ConversationState);
        Assert.Equal(1, thinking.TurnId);
        Assert.Equal(2, thinking.NextTurnOrdinal);

        Assert.True(TurnStateMachine.TryWakeupInterrupt(thinking, interruptedTurnId: 1, nextTurnId: 2, out TurnState interrupted, out bool hadPlayback));
        Assert.True(hadPlayback);
        Assert.Equal(AssistantState.Idle, interrupted.ConversationState);
        Assert.Equal(3, interrupted.NextTurnOrdinal);

        Assert.True(TurnStateMachine.TryWakeModeChanged(interrupted, AssistantWakeMode.WaitingForWakeWord, out TurnState wakeWaiting));
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, wakeWaiting.WakeMode);
        Assert.False(TurnStateMachine.TryWakeModeChanged(wakeWaiting, AssistantWakeMode.WaitingForWakeWord, out _));
    }

    [Fact]
    public async Task DisposedAssistant_ThrowsObjectDisposedExceptionWithPublicFacadeName()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();
        harness.Assistant.Dispose();

        ObjectDisposedException startException = await Assert.ThrowsAsync<ObjectDisposedException>(() => harness.Assistant.StartAsync());
        Assert.Contains(nameof(VoiceAssistant), startException.ObjectName, StringComparison.Ordinal);

        ObjectDisposedException enqueueException = await Assert.ThrowsAsync<ObjectDisposedException>(() => harness.Assistant.EnqueueSpeechAsync("测试").AsTask());
        Assert.Contains(nameof(VoiceAssistant), enqueueException.ObjectName, StringComparison.Ordinal);

        ObjectDisposedException stopPlaybackException = Assert.Throws<ObjectDisposedException>(() => harness.Assistant.StopCurrentSpeechPlayback());
        Assert.Contains(nameof(VoiceAssistant), stopPlaybackException.ObjectName, StringComparison.Ordinal);
    }

    [Fact]
    public async Task StopAsync_DuringInFlightStartAsync_RollsBackCleanlyAndRemainsIdempotent()
    {
        using var harness = new TestAssistantHarness();
        var startEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var startGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Record.StartEntered = startEntered;
        harness.Record.StartGate = startGate;

        Task startTask = harness.Assistant.StartAsync();
        await startEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task stopTask = harness.Assistant.StopAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => startTask.WaitAsync(TimeSpan.FromSeconds(5)));
        await stopTask.WaitAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.StopAsync().WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
    }

    [Fact]
    public async Task AssistantEventPublisher_DisposeBeforeStart_CompletesWithoutStartingWorkerThread()
    {
        var snapshots = new TurnStateStore();
        var publisher = new AssistantEventPublisher(new object(), snapshots, NullLogger.Instance, startWorker: false);

        await publisher.DrainAsync().WaitAsync(TimeSpan.FromSeconds(2));
        await publisher.DisposeAsync();

        Assert.False(publisher.IsStarted);
        Assert.True(publisher.Completion.IsCompletedSuccessfully);
    }

    [Fact]
    public async Task Dispose_InsideStateChangedHandler_ReturnsImmediatelyAndStopsAssistant()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var disposeReturned = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.StateChanged += (_, args) =>
        {
            if (args.To != AssistantState.Listening)
                return;

            harness.Assistant.Dispose();
            disposeReturned.TrySetResult();
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);

        await disposeReturned.Task.WaitAsync(TimeSpan.FromSeconds(3));
        await harness.Assistant.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(3));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
        Assert.Throws<ObjectDisposedException>(() => harness.Assistant.StopCurrentSpeechPlayback());
    }

    [Fact]
    public async Task Dispose_InsideAssistantRepliedHandler_ReturnsImmediatelyAndStopsAssistant()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var disposeReturned = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.AssistantReplied += (_, _) =>
        {
            harness.Assistant.Dispose();
            disposeReturned.TrySetResult();
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);
        harness.Vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(256));

        await disposeReturned.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await harness.Assistant.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
    }

    [Fact]
    public async Task Dispose_InsideFaultedHandler_ReturnsImmediatelyAndStopsAssistant()
    {
        using var harness = new TestAssistantHarness(options =>
        {
            options.Listening.MinDurationMs = 0;
            options.Listening.MinRms = 0;
        });
        var startEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var startGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Asr.StartSessionEntered = startEntered;
        harness.Asr.StartSessionGate = startGate;
        await harness.Assistant.StartAsync();

        var disposeReturned = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.Faulted += (_, _) =>
        {
            harness.Assistant.Dispose();
            disposeReturned.TrySetResult();
        };

        // Block ASR startup so incoming speaking chunks deterministically overflow a bounded queue and emit Faulted.
        harness.Vad.EmitSpeechStarted();
        await startEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        float[] chunk = [0.2f];
        for (int i = 0; i < 300; i++)
            harness.Vad.EmitSpeaking(chunk);

        await disposeReturned.Task.WaitAsync(TimeSpan.FromSeconds(5));
        startGate.TrySetResult(true);
        await harness.Assistant.DisposeAsync().AsTask().WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
    }

    [Fact]
    public async Task DisposeAsync_InsideStateChangedHandler_CompletesWithoutDeadlock()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var asyncDisposeCompleted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.StateChanged += async (_, args) =>
        {
            if (args.To != AssistantState.Listening)
                return;

            await harness.Assistant.DisposeAsync();
            asyncDisposeCompleted.TrySetResult();
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);

        await asyncDisposeCompleted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
    }

    [Fact]
    public async Task DisposeAndDisposeAsync_UnstartedAssistant_RemainIdempotentAndNeverStartAudio()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.DisposeAsync();
        harness.Assistant.Dispose();
        await harness.Assistant.DisposeAsync();

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(0, harness.Play.StartCount);
        Assert.Equal(0, harness.Play.StopCount);
        Assert.Throws<ObjectDisposedException>(() => harness.Assistant.StopCurrentSpeechPlayback());
    }

    [Fact]
    public async Task Dispose_FromTaskRunInsideEventHandler_WaitsForFullShutdownOffDispatchThread()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var backgroundDisposeDone = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.StateChanged += (_, args) =>
        {
            if (args.To != AssistantState.Listening)
                return;

            _ = Task.Run(() =>
            {
                harness.Assistant.Dispose();
                backgroundDisposeDone.TrySetResult(harness.Assistant.State == AssistantState.Stopped && harness.Play.StopCount == 1);
            });
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);

        Assert.True(await backgroundDisposeDone.Task.WaitAsync(TimeSpan.FromSeconds(5)));
    }

    [Fact]
    public async Task Dispose_ConcurrentExternalAndReentrantEventHandler_BothCompleteCleanly()
    {
        using var harness = new TestAssistantHarness();
        await harness.Assistant.StartAsync();

        var handlerEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var allowHandlerExit = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var reentrantReturned = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.StateChanged += (_, args) =>
        {
            if (args.To != AssistantState.Listening)
                return;

            handlerEntered.TrySetResult();
            harness.Assistant.Dispose();
            reentrantReturned.TrySetResult();
            allowHandlerExit.Task.GetAwaiter().GetResult();
        };

        float[] voiced = new float[4096];
        Array.Fill(voiced, 0.2f);
        harness.Vad.EmitSpeechStarted();
        harness.Vad.EmitSpeaking(voiced);

        await handlerEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await reentrantReturned.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Task externalDispose = Task.Run(() => harness.Assistant.Dispose());
        allowHandlerExit.TrySetResult();
        await externalDispose.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(AssistantState.Stopped, harness.Assistant.State);
        Assert.Equal(1, harness.Play.StopCount);
    }

    private static int IndexOf(IReadOnlyList<string> events, string value)
    {
        for (int i = 0; i < events.Count; i++)
        {
            if (string.Equals(events[i], value, StringComparison.Ordinal))
                return i;
        }

        return -1;
    }
}
