using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Capabilities.Response.Controllers;
using VoiceBox.Assistant.Capabilities.Response.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Tests.Fakes;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class ResponseCoordinatorTests
{
    [Fact]
    public async Task ResponseCoordinator_UnrequestedProviderTimeout_PublishesFailureWhileExplicitTurnCancelPublishesNonFailure()
    {
        // Arrange
        var conversation = new ScriptedConversationSession();
        var adapter = new ConversationResponseAdapter(conversation, 16000, 1);
        var resolver = new FakeResponseUserResolver(adapter);
        var playback = new FakeSpeechPlaybackRunner();
        var host = new RecordingResponseSessionHost();
        var coordinator = new ResponseCoordinator(TestContextFactory.CreateAssistantContext(), resolver, playback, host, NullLogger.Instance);

        // Act 1: Unrequested TaskCanceledException from LLM must publish isFailure=true with VBX-RESP-001.
        host.CurrentTurnId = 1;
        conversation.StreamHandler = static (_, _) => ThrowTimeoutAsync();
        await Assert.ThrowsAsync<TaskCanceledException>(
            () => coordinator.RunRecognizedTextTurnAsync(1, 1, ConversationUser.DefaultUserId, "查一下天气"));

        // Act 2: Explicit TurnContext cancellation must publish isFailure=false.
        host.CurrentTurnId = 2;
        var streamEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        conversation.StreamHandler = (_, ct) => WaitForCancelAsync(streamEntered, ct);
        Task turn2Task = coordinator.RunRecognizedTextTurnAsync(2, 2, ConversationUser.DefaultUserId, "取消回合");
        await streamEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(host.CancelTurn(2));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn2Task);

        // Assert
        Assert.Equal(2, host.Terminated.Count);
        Assert.Equal(1L, host.Terminated[0].TurnId);
        Assert.True(host.Terminated[0].IsFailure);

        Assert.Equal(2L, host.Terminated[1].TurnId);
        Assert.False(host.Terminated[1].IsFailure);
    }

    [Fact]
    public async Task Bug04_ResponseCoordinator_TurnPreemptedMidStream_DropsStaleSubsequentTextDeltasAndStampsTurnAndOperationId()
    {
        // Arrange: Turn 1 emits delta 1 -> preempted to Turn 2 -> provider ignores cancel & emits delta 2 + Completed -> DROPPED!
        var conversation = new ScriptedConversationSession();
        var adapter = new ConversationResponseAdapter(conversation, 16000, 1);
        var resolver = new FakeResponseUserResolver(adapter);
        var playback = new FakeSpeechPlaybackRunner();
        var host = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var coordinator = new ResponseCoordinator(TestContextFactory.CreateAssistantContext(), resolver, playback, host, NullLogger.Instance);

        var firstDeltaPublished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseStaleDelta = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        conversation.StreamHandler = (_, _) => EmitTwoDeltasIgnoringCancelAsync(firstDeltaPublished, releaseStaleDelta);

        // Act
        Task turn1Task = coordinator.RunRecognizedTextTurnAsync(1, 10, "alice", "讲个故事");
        await firstDeltaPublished.Task.WaitAsync(TimeSpan.FromSeconds(5));
        host.CurrentTurnId = 2;
        releaseStaleDelta.TrySetResult();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn1Task.WaitAsync(TimeSpan.FromSeconds(5)));

        // Assert
        Assert.Single(host.Deltas);
        Assert.Equal((1L, 10L, "第一句。", false), host.Deltas[0]);
        Assert.Empty(host.Generated);
        Assert.Empty(host.Completed);
        Assert.Empty(host.Terminated);
    }

    [Fact]
    public async Task Bug04_ResponseCoordinator_ExplicitTurnCancelWithNonCooperativeProvider_DropsSecondDeltaAndCompletedWhilePublishingNonFailure()
    {
        // Arrange: CurrentTurnId remains 1 after TurnContext.Cancel; non-cooperative provider yields delta 2 + Completed.
        var conversation = new ScriptedConversationSession();
        var adapter = new ConversationResponseAdapter(conversation, 16000, 1);
        var resolver = new FakeResponseUserResolver(adapter);
        var playback = new FakeSpeechPlaybackRunner();
        var host = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var coordinator = new ResponseCoordinator(TestContextFactory.CreateAssistantContext(), resolver, playback, host, NullLogger.Instance);

        var firstDeltaPublished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseSecond = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        conversation.StreamHandler = (_, _) => EmitTwoDeltasIgnoringCancelAsync(firstDeltaPublished, releaseSecond);

        // Act
        Task turn1Task = coordinator.RunRecognizedTextTurnAsync(1, 11, "alice", "继续讲");
        await firstDeltaPublished.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(host.CancelTurn(1));
        releaseSecond.TrySetResult();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn1Task.WaitAsync(TimeSpan.FromSeconds(5)));

        // Assert: Delta 2 and Completed MUST be blocked; non-failure ResponseTerminated emitted exactly once; lease disposed cleanly.
        Assert.Single(host.Deltas);
        Assert.Equal((1L, 11L, "第一句。", false), host.Deltas[0]);
        Assert.Empty(host.Generated);
        Assert.Empty(host.Completed);
        Assert.Single(host.Terminated);
        Assert.Equal(1L, host.Terminated[0].TurnId);
        Assert.Equal(11L, host.Terminated[0].OperationId);
        Assert.False(host.Terminated[0].IsFailure);
        Assert.Equal(1, host.LeaseDisposeCount);
    }

    [Fact]
    public async Task Bug04_ResponseCoordinator_PreemptedDuringAcquireAsync_SkipsPlaybackAndDeltas()
    {
        // Arrange: Turn 1 preempted while awaiting cold user slot AcquireAsync.
        var conversation = new ScriptedConversationSession();
        var adapter = new ConversationResponseAdapter(conversation, 16000, 1);
        var acquireEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseAcquire = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var resolver = new FakeResponseUserResolver(adapter) { AcquireEntered = acquireEntered, ReleaseAcquire = releaseAcquire };
        var playback = new FakeSpeechPlaybackRunner();
        var host = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var coordinator = new ResponseCoordinator(TestContextFactory.CreateAssistantContext(), resolver, playback, host, NullLogger.Instance);

        // Act
        Task turn1Task = coordinator.RunRecognizedTextTurnAsync(1, 21, "alice", "你好");
        await acquireEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        host.CurrentTurnId = 2;
        releaseAcquire.TrySetResult();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn1Task.WaitAsync(TimeSpan.FromSeconds(5)));

        // Assert: Zero playback starts, zero delta/terminal leaks.
        Assert.Empty(playback.PlayedTexts);
        Assert.Empty(host.Deltas);
        Assert.Empty(host.Generated);
        Assert.Empty(host.Completed);
        Assert.Empty(host.Terminated);
    }

    [Fact]
    public async Task Bug04_ResponseCoordinator_HostFenceRejectsDeltaOrAdmission_DisposesLeaseCleanly()
    {
        // Arrange
        var conversation = new ScriptedConversationSession();
        var adapter = new ConversationResponseAdapter(conversation, 16000, 1);
        var resolver = new FakeResponseUserResolver(adapter);
        var playback = new FakeSpeechPlaybackRunner();
        var host = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var coordinator = new ResponseCoordinator(TestContextFactory.CreateAssistantContext(), resolver, playback, host, NullLogger.Instance);

        // 1. TryAcquireOperationToken returns false -> ResponseOperationAdmissionRejectedException.
        host.RejectAcquire = true;
        await Assert.ThrowsAsync<ResponseOperationAdmissionRejectedException>(
            () => coordinator.RunRecognizedTextTurnAsync(1, 31, "alice", "你好"));
        host.RejectAcquire = false;

        // 2. TryAcquireOperationToken throws -> exception propagates without leaking lease.
        host.ThrowOnAcquire = new InvalidOperationException("acquire-boom");
        await Assert.ThrowsAsync<InvalidOperationException>(
            () => coordinator.RunRecognizedTextTurnAsync(1, 32, "alice", "你好"));
        host.ThrowOnAcquire = null;

        // 3. Host TryPublishTextDelta atomic fence rejects delta -> stream aborts immediately without yielding audio.
        host.AllowPublishTextDelta = false;
        conversation.StreamHandler = static (_, _) => EmitThinkingAndTextAsync();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => coordinator.RunRecognizedTextTurnAsync(1, 33, "alice", "你好"));
        Assert.Empty(host.Deltas);
        Assert.Empty(host.Generated);
        Assert.Equal(1, host.LeaseDisposeCount);
        host.AllowPublishTextDelta = true;
    }

    [Fact]
    public async Task ResponseCoordinator_TailCancellationAndBackgroundInterrupt_BehaveCleanly()
    {
        var conversation = new ScriptedConversationSession();
        var adapter = new ConversationResponseAdapter(conversation, 16000, 1);
        var resolver = new FakeResponseUserResolver(adapter);
        var host = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var playback = new TailCancellingPlaybackRunner(() => Assert.True(host.CancelTurn(1)));
        var coordinator = new ResponseCoordinator(TestContextFactory.CreateAssistantContext(), resolver, playback, host, NullLogger.Instance);
        conversation.StreamHandler = static (_, _) => EmitThinkingAndTextAsync();

        // Act 1: Non-cooperative tail cancellation during playback publishes non-failure termination and disposes turn lease.
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => coordinator.RunRecognizedTextTurnAsync(1, 50, "alice", "尾声取消"));

        Assert.Empty(host.Completed);
        Assert.Single(host.Terminated);
        Assert.Equal(1L, host.Terminated[0].TurnId);
        Assert.Equal(50L, host.Terminated[0].OperationId);
        Assert.False(host.Terminated[0].IsFailure);
        Assert.Equal(1, host.LeaseDisposeCount);

        // Act 2: Background turn interrupted by turn cancellation returns InterruptedDuringPlayback without rethrowing.
        var bgPlayback = new FakeSpeechPlaybackRunner { ThrowPlaybackCanceledOnFirstDelta = true };
        var bgHost = new RecordingResponseSessionHost { CurrentTurnId = 3 };
        var bgCoordinator = new ResponseCoordinator(TestContextFactory.CreateAssistantContext(), resolver, bgPlayback, bgHost, NullLogger.Instance);
        BackgroundTurnOutcome outcome = await bgCoordinator.RunBackgroundTextTurnAsync(3, 3, "alice", "后台通知", CancellationToken.None);
        Assert.Equal(BackgroundTurnOutcome.InterruptedDuringPlayback, outcome);
        Assert.Single(bgHost.Terminated);
        Assert.False(bgHost.Terminated[0].IsFailure);

        // Act 3: Pre-cancelled controller token throws OperationCanceledException before acquiring turn token.
        using var preCancelled = new CancellationTokenSource();
        preCancelled.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => bgCoordinator.RunBackgroundTextTurnAsync(4, 4, "alice", "已取消", preCancelled.Token));
    }

    private sealed class TailCancellingPlaybackRunner(Action onPlay) : CoreDomain.Contracts.ISpeechPlaybackRunner
    {
        public Task<string> PlayAsync(
            long turnId,
            IAsyncEnumerable<CoreDomain.Models.SpeakableTextDelta> text,
            CancellationToken cancellationToken,
            Core.Services.TtsService.Models.TtsSynthesisOptions? ttsOptions = null)
        {
            onPlay();
            return Task.FromResult("已播报");
        }
    }

    [Theory]
    [InlineData("delta-after-completed")]
    [InlineData("thinking-after-completed")]
    [InlineData("duplicate-completed")]
    [InlineData("text-mismatch")]
    [InlineData("missing-completed")]
    public async Task ConversationResponseAdapter_ProtocolViolations_ThrowConversationProtocolException(string mode)
    {
        var conversation = new ScriptedConversationSession
        {
            StreamHandler = (_, _) => EmitProtocolViolationAsync(mode),
        };
        var adapter = new ConversationResponseAdapter(conversation, 16000, 1);

        await Assert.ThrowsAsync<ConversationProtocolException>(async () =>
        {
            await foreach (ConversationTurnEvent _ in adapter.StreamAsync("hi", default, CancellationToken.None))
            {
            }
        });
    }

    [Fact]
    public async Task ConversationBackgroundBridge_FiltersForeignAndBlankMessagesAndWaitsForForegroundBoundary()
    {
        // Arrange
        var conversation = new ScriptedConversationSession();
        var adapter = new ConversationResponseAdapter(conversation, 16000, 1);
        var bgOutput = new ScriptedBackgroundOutput();
        var delivery = new RecordingBackgroundDelivery();
        var bridge = new ConversationBackgroundBridge(bgOutput, adapter, delivery, NullLogger.Instance);

        var streamEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseForeground = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        Guid foregroundRequestId = Guid.Empty;
        conversation.StreamHandler = (req, _) =>
        {
            foregroundRequestId = req.RequestId;
            return EmitForegroundBlockedAsync(streamEntered, releaseForeground);
        };

        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        Task bridgeTask = bridge.RunAsync(cts.Token);

        // Act: start foreground stream so boundary is active, then emit blank, foreign, and valid background messages.
        Task foregroundTask = Task.Run(async () =>
        {
            await foreach (ConversationTurnEvent ev in adapter.StreamAsync("hello", default, cts.Token))
            {
                if (ev is ConversationTurnCompleted completed)
                    adapter.ReleaseForegroundBoundary(completed.RequestId);
            }
        });
        await streamEntered.Task.WaitAsync(cts.Token);

        await bgOutput.WriteAsync(new ConversationBackgroundMessage(Guid.NewGuid(), conversation.ConversationId, foregroundRequestId, "   "));
        await bgOutput.WriteAsync(new ConversationBackgroundMessage(Guid.NewGuid(), "other-conv", foregroundRequestId, "foreign"));
        var validMsg = new ConversationBackgroundMessage(Guid.NewGuid(), conversation.ConversationId, foregroundRequestId, "后台完成", "alice");
        await bgOutput.WriteAsync(validMsg);
        bgOutput.Complete();

        // Deterministically wait until bridge reaches WaitForForegroundBoundaryAsync (proves no false-green!).
        await adapter.WaitForBoundaryWaiterAsync(foregroundRequestId, cts.Token);
        Assert.Empty(delivery.Delivered);

        releaseForeground.TrySetResult();
        await foregroundTask.WaitAsync(cts.Token);
        await delivery.FirstDelivered.Task.WaitAsync(cts.Token);
        await bridgeTask.WaitAsync(cts.Token);

        // Assert
        Assert.Single(delivery.Delivered);
        Assert.Equal(validMsg.MessageId, delivery.Delivered[0].MessageId);
        Assert.Equal("后台完成", delivery.Delivered[0].Text);
    }

    private static async IAsyncEnumerable<ConversationEvent> EmitForegroundBlockedAsync(TaskCompletionSource entered, TaskCompletionSource release)
    {
        entered.TrySetResult();
        await release.Task.ConfigureAwait(false);
        yield return new ConversationTextDelta("ok");
        yield return new ConversationCompleted("ok");
    }

    private static async IAsyncEnumerable<ConversationEvent> ThrowTimeoutAsync()
    {
        await Task.Yield();
        if (CancellationToken.None.IsCancellationRequested)
            yield break;
        throw new TaskCanceledException("Simulated LLM HTTP timeout.");
    }

    private static async IAsyncEnumerable<ConversationEvent> WaitForCancelAsync(TaskCompletionSource entered, [EnumeratorCancellation] CancellationToken ct)
    {
        entered.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, ct);
        yield break;
    }

    private static async IAsyncEnumerable<ConversationEvent> EmitTwoDeltasIgnoringCancelAsync(
        TaskCompletionSource firstEmitted,
        TaskCompletionSource releaseSecond)
    {
        yield return new ConversationTextDelta("第一句。");
        firstEmitted.TrySetResult();
        await releaseSecond.Task.ConfigureAwait(false);
        yield return new ConversationTextDelta("绝不能泄漏的过期增量。");
        yield return new ConversationCompleted("第一句。绝不能泄漏的过期增量。");
    }

    private static async IAsyncEnumerable<ConversationEvent> EmitThinkingAndTextAsync()
    {
        await Task.Yield();
        yield return new ConversationThinkingDelta("思考中");
        yield return new ConversationTextDelta("正文");
        yield return new ConversationCompleted("正文");
    }

    private static async IAsyncEnumerable<ConversationEvent> EmitProtocolViolationAsync(string mode)
    {
        await Task.Yield();
        switch (mode)
        {
            case "delta-after-completed":
                yield return new ConversationTextDelta("A");
                yield return new ConversationCompleted("A");
                yield return new ConversationTextDelta("B");
                break;
            case "thinking-after-completed":
                yield return new ConversationTextDelta("A");
                yield return new ConversationCompleted("A");
                yield return new ConversationThinkingDelta("T");
                break;
            case "duplicate-completed":
                yield return new ConversationTextDelta("A");
                yield return new ConversationCompleted("A");
                yield return new ConversationCompleted("A");
                break;
            case "text-mismatch":
                yield return new ConversationTextDelta("A");
                yield return new ConversationCompleted("B");
                break;
            case "missing-completed":
                yield return new ConversationTextDelta("A");
                break;
        }
    }
}
