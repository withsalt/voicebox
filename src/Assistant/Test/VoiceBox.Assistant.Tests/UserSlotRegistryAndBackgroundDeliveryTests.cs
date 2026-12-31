using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Response.Controllers;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Users;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class UserSlotRegistryAndBackgroundDeliveryTests
{
    [Fact]
    public async Task Bug05_UserSlotLease_DoubleAndConcurrentDispose_DecrementsLeaseStrictlyOnce()
    {
        // Arrange (BUG-05(①): reference-type idempotent UserSlotLease + underflow guard)
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var factory = new StubSessionFactory();
        var options = new VoiceAssistantOptions();
        var users = new[] { new AssistantUserProfile("alice", "Alice") };

        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            users,
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);
        await registry.StartAsync(CancellationToken.None);

        UserSlotLease lease1 = await registry.AcquireAdapterLeaseAsync("alice", CancellationToken.None);
        UserSlotLease lease2 = await registry.AcquireAdapterLeaseAsync("alice", CancellationToken.None);
        Assert.Equal(2, registry.GetActiveLeaseCountForTest("alice"));

        // Act: Dispose lease1 repeatedly and concurrently across 8 tasks.
        await Task.WhenAll(Enumerable.Range(0, 8).Select(_ => Task.Run(lease1.Dispose)));

        // Assert: Active lease count dropped strictly by 1 (never underflows or eats lease2's refcount).
        Assert.Equal(1, registry.GetActiveLeaseCountForTest("alice"));
        lease2.Dispose();
        Assert.Equal(0, registry.GetActiveLeaseCountForTest("alice"));
    }

    [Fact]
    public void Bug05_UserSlotRegistry_RejectsCaseCollisionAtLoad_AndEnforcesOrdinalAtRuntime()
    {
        // Arrange (BUG-05(③))
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var factory = new StubSessionFactory();
        var options = new VoiceAssistantOptions();

        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);

        // Act & Assert 1: Load-time case-insensitive collision fails fast.
        Assert.Throws<InvalidOperationException>(() => new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice"), new AssistantUserProfile("Alice", "Alice2")],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance));

        // Act & Assert 2: Runtime lookup is strict StringComparer.Ordinal.
        using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice")],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);

        Assert.True(registry.ContainsUser("alice"));
        Assert.False(registry.ContainsUser("Alice"));
        Assert.Null(registry.TryGetProfile("Alice"));
    }

    [Fact]
    public async Task Bug16_UserSlotRegistry_ActiveUser_ReadsStateStoreAndReturnsNullAfterStopped()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var factory = new StubSessionFactory();
        var options = new VoiceAssistantOptions();

        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice")],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);

        Assert.Null(registry.ActiveUser);

        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Idle,
            SessionFocusUserId = "alice",
        }, out _, out _));

        Assert.Equal("alice", registry.ActiveUser?.UserId);

        // Act: Terminal Stopped clears SessionFocusUserId and sets Phase = Stopped.
        Assert.True(state.TryConvergeTerminal(LifecyclePhase.Stopped, out _, out _));

        // Assert (BUG-16)
        Assert.Null(registry.ActiveUser);
    }

    [Fact]
    public async Task UserSlotRegistry_LruAndIdleTimeoutEviction_ProtectsLeasedSlotsAndUsesVirtualClock()
    {
        // Arrange
        var clock = new SteppingTimeProvider();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out _));
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var factory = new StubSessionFactory(expectedDisposals: 2);
        var options = new VoiceAssistantOptions();
        options.Users.MaxCachedSlots = 1;
        options.Users.SlotIdleTimeout = TimeSpan.FromSeconds(10);

        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice"), new AssistantUserProfile("bob", "Bob")],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);
        await registry.StartAsync(CancellationToken.None);
        await clock.WaitForPendingTimerAsync();

        // Act 1: Activate alice while holding lease -> activating bob cannot evict leased alice.
        UserSlotLease aliceLease = await registry.AcquireAdapterLeaseAsync("alice", CancellationToken.None);
        await clock.AdvanceStepAsync(TimeSpan.FromSeconds(1));
        using (await registry.AcquireAdapterLeaseAsync("bob", CancellationToken.None))
        {
            await tasks.WaitForCompletionAsync();
            Assert.True(registry.IsSlotWarmForTest("alice"));
            Assert.True(registry.IsSlotWarmForTest("bob"));
        }

        // Act 2: Release alice lease and advance virtual clock past SlotIdleTimeout -> idle timer evicts both idle slots.
        aliceLease.Dispose();
        await clock.AdvanceStepAsync(TimeSpan.FromSeconds(15));
        await factory.AllDisposed.WaitAsync(TimeSpan.FromSeconds(5));
        await tasks.WaitForCompletionAsync();

        // Assert
        Assert.False(registry.IsSlotWarmForTest("alice"));
        Assert.False(registry.IsSlotWarmForTest("bob"));
        Assert.Equal(2, factory.DisposedSessions);
    }

    [Fact]
    public async Task UserSlotRegistry_MaxWarmUserSlotsExceeded_EvictsLeastRecentlyUsedInactiveSlotAndRecreatesOnDemand()
    {
        // Arrange: MaxCachedSlots = 2 across 3 enrolled users with long idle timeout so ONLY capacity-based LRU triggers.
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out _));
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var factory = new TrackingSessionFactory(expectedDisposals: 1);
        var options = new VoiceAssistantOptions();
        options.Users.MaxCachedSlots = 2;
        options.Users.SlotIdleTimeout = TimeSpan.FromMinutes(15);

        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice"), new AssistantUserProfile("bob", "Bob"), new AssistantUserProfile("charlie", "Charlie")],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);
        await registry.StartAsync(CancellationToken.None);

        // Act 1: Activate Alice (oldest), Bob, then Charlie (releasing each lease) -> triggers LRU eviction of Alice only.
        using (await registry.AcquireAdapterLeaseAsync("alice", CancellationToken.None)) { }
        clock.Advance(TimeSpan.FromMilliseconds(10));
        using (await registry.AcquireAdapterLeaseAsync("bob", CancellationToken.None)) { }
        clock.Advance(TimeSpan.FromMilliseconds(10));
        using (await registry.AcquireAdapterLeaseAsync("charlie", CancellationToken.None)) { }

        await factory.AllDisposed.WaitAsync(TimeSpan.FromSeconds(5));
        await tasks.WaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));

        // Assert 1: Alice's first session was evicted & disposed, while Bob & Charlie remain warm and undisposed.
        Assert.False(registry.IsSlotWarmForTest("alice"));
        Assert.True(registry.IsSlotWarmForTest("bob"));
        Assert.True(registry.IsSlotWarmForTest("charlie"));
        Assert.Equal(["alice"], factory.DisposedUserIds);
        Assert.Equal(1, factory.CountCreated("alice"));
        Assert.Equal(1, factory.CountCreated("bob"));
        Assert.Equal(1, factory.CountCreated("charlie"));

        // Act 2: Re-activating Alice transparently creates a fresh session on demand via the factory.
        clock.Advance(TimeSpan.FromMilliseconds(10));
        using (await registry.AcquireAdapterLeaseAsync("alice", CancellationToken.None)) { }
        await tasks.WaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));

        // Assert 2: Alice recreated (2nd session) and Bob (now LRU) evicted, while Charlie remains warm.
        Assert.Equal(2, factory.CountCreated("alice"));
        Assert.True(registry.IsSlotWarmForTest("alice"));
        Assert.False(registry.IsSlotWarmForTest("bob"));
        Assert.True(registry.IsSlotWarmForTest("charlie"));
        await registry.StopAsync();
    }

    [Fact]
    public async Task Bug09_BackgroundDeliveryController_DistinguishesAllFourOutcomesAndZeroSpinShutdown()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Idle,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            SessionFocusUserId = "alice",
        }, out _, out _));

        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var options = new VoiceAssistantOptions();
        var factory = new StubSessionFactory();
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice")],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);
        await registry.StartAsync(CancellationToken.None);

        var playback = new FakeSpeechPlaybackRunner();
        var host = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var responses = new ResponseCoordinator(runtime.Assistant, registry, playback, host, NullLogger.Instance);
        var admitter = new FakeBackgroundTurnAdmitter(state, host);

        await using var controller = new BackgroundDeliveryController(
            runtime,
            registry,
            responses,
            options,
            voiceprintMode: true,
            admitter,
            NullLogger.Instance);
        await controller.StartAsync(CancellationToken.None);

        // 1. Played: normal background playback completes cleanly.
        BackgroundDeliveryOutcome played = await controller.PlayAsync("alice", "天气晴朗", requireOwnerFocus: true, CancellationToken.None);
        Assert.Equal(BackgroundDeliveryOutcome.Played, played);

        // 2. HeldForRetry: preempted BEFORE speaking (host rejects admission).
        host.RejectAcquire = true;
        BackgroundDeliveryOutcome preempted = await controller.PlayAsync("alice", "提醒事项", requireOwnerFocus: true, CancellationToken.None);
        Assert.Equal(BackgroundDeliveryOutcome.HeldForRetry, preempted);
        host.RejectAcquire = false;

        // 3. Interrupted: user barged in DURING playback (ResponsePlaybackCanceledException after TryTransitionToSpeakingAsync).
        playback.ThrowPlaybackCanceledOnFirstDelta = true;
        BackgroundDeliveryOutcome interrupted = await controller.PlayAsync("alice", "长播报内容", requireOwnerFocus: true, CancellationToken.None);
        Assert.Equal(BackgroundDeliveryOutcome.Interrupted, interrupted);
        playback.ThrowPlaybackCanceledOnFirstDelta = false;

        // 4. Cancelled with zero spin: assistant is Listening (not Idle) -> PlayAsync waits on StateStore.WaitForChangeAsync
        // and exits immediately with Cancelled when runtime stops.
        AssistantSnapshot beforeBusy = state.Current;
        Assert.True(state.TryCommitTurnState(beforeBusy.TurnVersion, beforeBusy.ToTurnState() with
        {
            ConversationState = AssistantState.Listening,
            TurnId = 99,
        }, out _, out _));

        Task<BackgroundDeliveryOutcome> waitingPlay = controller.PlayAsync("alice", "停机取消测试", requireOwnerFocus: true, CancellationToken.None);
        Assert.False(waitingPlay.IsCompleted);
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Stopping, out _, out _));
        BackgroundDeliveryOutcome cancelled = await waitingPlay.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(BackgroundDeliveryOutcome.Cancelled, cancelled);
        Assert.Equal(3, admitter.AdmitCalls);
    }

    [Fact]
    public async Task Bug05_BackgroundDeliveryController_AtomicActivationBridgeWaitsBeforeSessionDispose()
    {
        // Arrange (BUG-05(②): bridge exits cleanly on SlotToken cancellation BEFORE underlying session is disposed)
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Idle,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            SessionFocusUserId = "alice",
        }, out _, out _));

        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var options = new VoiceAssistantOptions();
        var bgSession = new BackgroundStreamingSession("alice");
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: false,
            [new AssistantUserProfile("alice", "Alice")],
            borrowedDefaultSession: bgSession,
            sessionFactory: null,
            NullLogger.Instance);
        await registry.StartAsync(CancellationToken.None);

        var playback = new FakeSpeechPlaybackRunner();
        var host = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var responses = new ResponseCoordinator(runtime.Assistant, registry, playback, host, NullLogger.Instance);
        var admitter = new FakeBackgroundTurnAdmitter(state, host);

        await using var controller = new BackgroundDeliveryController(
            runtime,
            registry,
            responses,
            options,
            voiceprintMode: false,
            admitter,
            NullLogger.Instance);
        await controller.StartAsync(CancellationToken.None);
        await bgSession.ReaderEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Act: Push a background message, verify delivery, then stop registry and verify bridge exited cleanly.
        bgSession.PushBackground("后台结果到达。");
        await playback.FirstPlayCompleted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await registry.StopAsync();

        // Assert
        Assert.True(bgSession.ReaderExited);
        Assert.Single(playback.PlayedTexts);
        Assert.Equal("后台结果到达。", playback.PlayedTexts[0]);
    }

    [Fact]
    public async Task Bug09_DrainPendingInbox_HeldForRetryWhenAlreadyIdle_AndCancelledMultiMessage_NoLostWakeupOrSpinDrop()
    {
        // Arrange (P1-1: HeldForRetry when state already cycled back to Idle retries immediately; Cancelled stops without spin-dropping remaining items)
        var clock = new ManualTimeProvider();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Idle,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            SessionFocusUserId = "alice",
        }, out _, out _));

        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var options = new VoiceAssistantOptions();
        options.Users.DeferPrivateBackgroundMessages = true;
        var factory = new StubSessionFactory();
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice")],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);
        await registry.StartAsync(CancellationToken.None);

        var playback = new FakeSpeechPlaybackRunner();
        var host = new RecordingResponseSessionHost { CurrentTurnId = 1 };
        var responses = new ResponseCoordinator(runtime.Assistant, registry, playback, host, NullLogger.Instance);
        var admitter = new CycleAndCancelAdmitter(state, host);

        await using var controller = new BackgroundDeliveryController(
            runtime,
            registry,
            responses,
            options,
            voiceprintMode: true,
            admitter,
            NullLogger.Instance);
        await controller.StartAsync(CancellationToken.None);

        PendingBackgroundInbox inbox = registry.TryGetInbox("alice")!;

        // Act 1: First admission fails by cycling Idle -> Thinking -> Idle (so latest is already Idle on HeldForRetry).
        admitter.FailFirstAdmitWithIdleCycle = true;
        inbox.Enqueue(new ConversationBackgroundMessage(Guid.NewGuid(), "conv-alice", Guid.NewGuid(), "私密消息一", "alice", BackgroundMessageSensitivity.Private));
        controller.NotifyUserFocused("alice");
        await playback.FirstPlayCompleted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await tasks.WaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));

        // Assert 1: Zero lost wakeup — retried immediately and delivered without waiting for an external StateStore transition.
        Assert.Equal(["私密消息一"], playback.PlayedTexts);
        Assert.False(inbox.HasPending);

        // Act 2: Two private messages queued while admitter stops accepting signals (without cancelling runCts).
        admitter.ForceCannotAcceptSignals = true;
        inbox.Enqueue(new ConversationBackgroundMessage(Guid.NewGuid(), "conv-alice", Guid.NewGuid(), "私密消息二", "alice", BackgroundMessageSensitivity.Private));
        inbox.Enqueue(new ConversationBackgroundMessage(Guid.NewGuid(), "conv-alice", Guid.NewGuid(), "私密消息三", "alice", BackgroundMessageSensitivity.Private));
        controller.NotifyUserFocused("alice");
        await tasks.WaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));

        // Assert 2: Drain exited on first Cancelled without spin-dropping remaining queued items (message 3 preserved verbatim).
        Assert.Equal(1, inbox.Count);
        Assert.True(inbox.TryDequeue(out ConversationBackgroundMessage? remaining));
        Assert.Equal("私密消息三", remaining!.Text);
        Assert.Single(playback.PlayedTexts);

        // Act 3 (Round-2 P1): Transient focus loss (PendingSpeaker) + concurrent focus restoration & NotifyUserFocused must never strand private messages.
        admitter.ForceCannotAcceptSignals = false;
        const int burstCount = 5;
        for (int i = 1; i <= burstCount; i++)
        {
            Task pendingEntered = admitter.WaitForPendingSpeakerEnteredAsync();
            admitter.TriggerTransientPendingSpeakerOnNextAdmit = true;
            inbox.Enqueue(new ConversationBackgroundMessage(
                Guid.NewGuid(),
                "conv-alice",
                Guid.NewGuid(),
                $"恢复私密-{i}",
                "alice",
                BackgroundMessageSensitivity.Private));
            controller.NotifyUserFocused("alice");
            await pendingEntered.WaitAsync(TimeSpan.FromSeconds(5));

            // Restore Idle focus for alice and invoke NotifyUserFocused concurrently while drain is unwinding from focus loss.
            AssistantSnapshot pendingSnap = state.Current;
            Assert.True(state.TryCommitTurnState(pendingSnap.TurnVersion, pendingSnap.ToTurnState() with
            {
                ConversationState = AssistantState.Idle,
                TurnId = 0,
                ActiveUserId = null,
                Authorization = TurnAuthorizationStatus.NotRequired,
            }, out _, out _));
            controller.NotifyUserFocused("alice");
            await tasks.WaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));
        }

        // Assert 3: All 5 messages delivered in exact FIFO order with empty inbox (zero lost wakeups).
        Assert.False(inbox.HasPending);
        Assert.Equal(
            ["私密消息一", "恢复私密-1", "恢复私密-2", "恢复私密-3", "恢复私密-4", "恢复私密-5"],
            playback.PlayedTexts);
    }

    [Fact]
    public async Task UserSlotRegistry_ActivePublicBackgroundTurn_ProtectsEviction_AndPostStopBorrowedAcquireThrows()
    {
        // Arrange 1 (P1-9): Warm bob slot with 0 leases owning an active Public background turn while alice has focus.
        var clock = new SteppingTimeProvider();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Thinking,
            TurnId = 1,
            NextTurnOrdinal = 2,
            WakeMode = AssistantWakeMode.ContinuousConversation,
            SessionFocusUserId = "alice",
            ActiveUserId = "bob",
            AuthSource = TurnUserAuthSource.BackgroundOwner,
        }, out _, out _));

        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var factory = new StubSessionFactory(expectedDisposals: 1);
        var options = new VoiceAssistantOptions();
        options.Users.MaxCachedSlots = 1;
        options.Users.SlotIdleTimeout = TimeSpan.FromSeconds(10);

        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks),
            state: state);
        await using var registry = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice"), new AssistantUserProfile("bob", "Bob")],
            borrowedDefaultSession: null,
            factory,
            NullLogger.Instance);
        await registry.StartAsync(CancellationToken.None);
        await clock.WaitForPendingTimerAsync();

        using (await registry.AcquireAdapterLeaseAsync("bob", CancellationToken.None)) { }
        Assert.True(registry.IsSlotWarmForTest("bob"));
        Assert.Equal(0, registry.GetActiveLeaseCountForTest("bob"));

        // Act 1: Advance past SlotIdleTimeout while bob still owns ActiveTurn -> bob MUST NOT be evicted.
        await clock.AdvanceStepAsync(TimeSpan.FromSeconds(15));
        await clock.WaitForPendingTimerAsync();
        await tasks.WaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(registry.IsSlotWarmForTest("bob"));
        Assert.Equal(0, factory.DisposedSessions);

        // Act 2: Complete bob's turn (back to Idle, ActiveUserId = null) and advance -> bob is now evicted.
        AssistantSnapshot busy = state.Current;
        Assert.True(state.TryCommitTurnState(busy.TurnVersion, busy.ToTurnState() with
        {
            ConversationState = AssistantState.Idle,
            ActiveUserId = null,
            AuthSource = TurnUserAuthSource.None,
        }, out _, out _));
        await clock.AdvanceStepAsync(TimeSpan.FromSeconds(15));
        await factory.AllDisposed.WaitAsync(TimeSpan.FromSeconds(5));
        await tasks.WaitForCompletionAsync().WaitAsync(TimeSpan.FromSeconds(5));
        Assert.False(registry.IsSlotWarmForTest("bob"));

        // Arrange & Act 3 (P2-C): Borrowed default slot must reject AcquireAdapterLeaseAsync after StopAsync without restarting lifecycle.
        var borrowed = new LifecycleTrackingSession("default");
        await using var borrowedRegistry = new UserSlotRegistry(
            runtime,
            new VoiceAssistantOptions(),
            voiceprintMode: false,
            [new AssistantUserProfile("default", "Default")],
            borrowedDefaultSession: borrowed,
            sessionFactory: null,
            NullLogger.Instance);
        await borrowedRegistry.StartAsync(CancellationToken.None);
        Assert.Equal(1, borrowed.StartCount);
        await borrowedRegistry.StopAsync();
        Assert.Equal(1, borrowed.StopCount);

        await Assert.ThrowsAnyAsync<OperationCanceledException>(
            () => borrowedRegistry.AcquireAdapterLeaseAsync("default", CancellationToken.None).AsTask());
        Assert.Equal(1, borrowed.StartCount);
    }

    private sealed class CycleAndCancelAdmitter(StateStore stateStore, RecordingResponseSessionHost host) : IBackgroundTurnAdmitter
    {
        private long _nextOpId;
        private int _failedOnce;
        private TaskCompletionSource _pendingSpeakerEntered = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public bool FailFirstAdmitWithIdleCycle { get; set; }

        public bool ForceCannotAcceptSignals { get; set; }

        public bool TriggerTransientPendingSpeakerOnNextAdmit { get; set; }

        public bool CanAcceptSignals => !ForceCannotAcceptSignals && stateStore.Current.Phase is LifecyclePhase.Starting or LifecyclePhase.Running;

        public bool HasTerminalFault => stateStore.Current.HasFault;

        public long NextOperationId() => Interlocked.Increment(ref _nextOpId);

        public Task WaitForPendingSpeakerEnteredAsync() => Volatile.Read(ref _pendingSpeakerEntered).Task;

        public ValueTask<ControlVerdict> TryAdmitBackgroundResponseAsync(
            long turnId,
            long operationId,
            string? userId,
            bool requireOwnerFocus,
            CancellationToken cancellationToken = default)
        {
            if (ForceCannotAcceptSignals)
                return ValueTask.FromResult(ControlVerdict.Rejected);

            if (TriggerTransientPendingSpeakerOnNextAdmit)
            {
                TriggerTransientPendingSpeakerOnNextAdmit = false;
                AssistantSnapshot s0 = stateStore.Current;
                Assert.True(stateStore.TryCommitTurnState(s0.TurnVersion, s0.ToTurnState() with
                {
                    ConversationState = AssistantState.Listening,
                    TurnId = turnId,
                    NextTurnOrdinal = turnId + 1,
                    ActiveUserId = null,
                    Authorization = TurnAuthorizationStatus.PendingSpeaker,
                }, out _, out _));
                Volatile.Read(ref _pendingSpeakerEntered).TrySetResult();
                Volatile.Write(ref _pendingSpeakerEntered, new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously));
                return ValueTask.FromResult(ControlVerdict.Rejected);
            }

            if (FailFirstAdmitWithIdleCycle && Interlocked.Exchange(ref _failedOnce, 1) == 0)
            {
                // Simulate a foreground turn preempting admission and already returning to Idle before PlayAsync unwinds.
                AssistantSnapshot s0 = stateStore.Current;
                Assert.True(stateStore.TryCommitTurnState(s0.TurnVersion, s0.ToTurnState() with
                {
                    ConversationState = AssistantState.Thinking,
                    TurnId = turnId,
                    NextTurnOrdinal = turnId + 1,
                }, out _, out AssistantSnapshot s1));
                Assert.True(stateStore.TryCommitTurnState(s1.TurnVersion, s1.ToTurnState() with
                {
                    ConversationState = AssistantState.Idle,
                    ActiveUserId = null,
                }, out _, out _));
                return ValueTask.FromResult(ControlVerdict.Rejected);
            }

            AssistantSnapshot snap = stateStore.Current;
            if (snap.ConversationState != AssistantState.Idle || snap.Phase != LifecyclePhase.Running)
                return ValueTask.FromResult(ControlVerdict.Rejected);

            host.CurrentTurnId = turnId;
            _ = stateStore.TryCommitTurnState(snap.TurnVersion, snap.ToTurnState() with
            {
                ConversationState = AssistantState.Thinking,
                TurnId = turnId,
                NextTurnOrdinal = turnId + 1,
                ActiveUserId = userId,
            }, out _, out _);
            return ValueTask.FromResult(new ControlVerdict(Accepted: true, StateChanged: true));
        }

        public ValueTask<ControlVerdict> CompleteBackgroundTurnAsync(long turnId, CancellationToken cancellationToken = default)
        {
            AssistantSnapshot snap = stateStore.Current;
            if (snap.ActiveTurn.TurnId == turnId)
            {
                _ = stateStore.TryCommitTurnState(snap.TurnVersion, snap.ToTurnState() with
                {
                    ConversationState = AssistantState.Idle,
                    TurnId = 0,
                    ActiveUserId = null,
                }, out _, out _);
            }

            return ValueTask.FromResult(new ControlVerdict(Accepted: true, StateChanged: true));
        }
    }

    private sealed class LifecycleTrackingSession(string id) : IConversationSession, IConversationLifecycle
    {
        public string ConversationId => $"tracked-{id}";
        public int StartCount { get; private set; }
        public int StopCount { get; private set; }

        public Task StartAsync(CancellationToken cancellationToken = default)
        {
            StartCount++;
            return Task.CompletedTask;
        }

        public Task StopAsync()
        {
            StopCount++;
            return Task.CompletedTask;
        }

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.CompletedTask;
            yield return new ConversationCompleted("ok");
        }

        public ValueTask DisposeAsync() => ValueTask.CompletedTask;
    }

    private sealed class TrackingSessionFactory(int expectedDisposals) : IConversationSessionFactory
    {
        private readonly Lock _sync = new();
        private readonly List<string> _created = [];
        private readonly List<string> _disposed = [];
        private readonly TaskCompletionSource _allDisposed = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public Task AllDisposed => _allDisposed.Task;

        public string[] DisposedUserIds
        {
            get { lock (_sync) return _disposed.ToArray(); }
        }

        public int CountCreated(string userId)
        {
            lock (_sync)
                return _created.Count(u => string.Equals(u, userId, StringComparison.Ordinal));
        }

        public ValueTask<IConversationSession> CreateSessionAsync(ConversationUser user, CancellationToken cancellationToken = default)
        {
            lock (_sync)
                _created.Add(user.UserId);
            return ValueTask.FromResult<IConversationSession>(new StubSession(user.UserId, () =>
            {
                bool hitTarget;
                lock (_sync)
                {
                    _disposed.Add(user.UserId);
                    hitTarget = expectedDisposals > 0 && _disposed.Count >= expectedDisposals;
                }

                if (hitTarget)
                    _allDisposed.TrySetResult();
            }));
        }
    }

    private sealed class StubSessionFactory(int expectedDisposals = 0) : IConversationSessionFactory
    {
        private readonly TaskCompletionSource _allDisposed = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private int _disposedSessions;

        public int DisposedSessions => Volatile.Read(ref _disposedSessions);

        public Task AllDisposed => _allDisposed.Task;

        public ValueTask<IConversationSession> CreateSessionAsync(ConversationUser user, CancellationToken cancellationToken = default)
            => ValueTask.FromResult<IConversationSession>(new StubSession(user.UserId, () =>
            {
                if (expectedDisposals > 0 && Interlocked.Increment(ref _disposedSessions) >= expectedDisposals)
                    _allDisposed.TrySetResult();
                else if (expectedDisposals <= 0)
                    Interlocked.Increment(ref _disposedSessions);
            }));
    }

    private sealed class StubSession(string id, Action onDispose) : IConversationSession
    {
        public string ConversationId => $"conv-{id}";

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.CompletedTask;
            yield return new ConversationCompleted("ok");
        }

        public ValueTask DisposeAsync()
        {
            onDispose();
            return ValueTask.CompletedTask;
        }
    }

    private sealed class BackgroundStreamingSession(string userId) : IConversationSession, IConversationBackgroundOutput
    {
        private readonly Channel<ConversationBackgroundMessage> _channel = Channel.CreateUnbounded<ConversationBackgroundMessage>();
        private int _readerExited;

        public string ConversationId => $"bg-{userId}";

        public Task StartAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;

        public Task StopAsync() => Task.CompletedTask;

        public TaskCompletionSource<bool> ReaderEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public bool ReaderExited => Volatile.Read(ref _readerExited) != 0;

        public void PushBackground(string text)
            => _channel.Writer.TryWrite(
                new ConversationBackgroundMessage(Guid.NewGuid(), ConversationId, Guid.NewGuid(), text, userId, BackgroundMessageSensitivity.Public));

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            await Task.CompletedTask;
            yield return new ConversationCompleted("ok");
        }

        public async IAsyncEnumerable<ConversationBackgroundMessage> ReadBackgroundMessagesAsync(
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            ReaderEntered.TrySetResult(true);
            try
            {
                await foreach (ConversationBackgroundMessage msg in _channel.Reader.ReadAllAsync(cancellationToken).ConfigureAwait(false))
                    yield return msg;
            }
            finally
            {
                Volatile.Write(ref _readerExited, 1);
            }
        }

        public ValueTask DisposeAsync()
        {
            _channel.Writer.TryComplete();
            return ValueTask.CompletedTask;
        }
    }

    private sealed class FakeBackgroundTurnAdmitter(StateStore stateStore, RecordingResponseSessionHost host) : IBackgroundTurnAdmitter
    {
        private long _nextOpId;
        private int _admitCalls;

        public int AdmitCalls => Volatile.Read(ref _admitCalls);

        public bool CanAcceptSignals => stateStore.Current.Phase is LifecyclePhase.Starting or LifecyclePhase.Running;

        public bool HasTerminalFault => stateStore.Current.HasFault;

        public long NextOperationId() => Interlocked.Increment(ref _nextOpId);

        public ValueTask<ControlVerdict> TryAdmitBackgroundResponseAsync(
            long turnId,
            long operationId,
            string? userId,
            bool requireOwnerFocus,
            CancellationToken cancellationToken = default)
        {
            Interlocked.Increment(ref _admitCalls);
            AssistantSnapshot snap = stateStore.Current;
            if (snap.ConversationState != AssistantState.Idle || snap.Phase != LifecyclePhase.Running)
                return ValueTask.FromResult(ControlVerdict.Rejected);

            host.CurrentTurnId = turnId;
            _ = stateStore.TryCommitTurnState(snap.TurnVersion, snap.ToTurnState() with
            {
                ConversationState = AssistantState.Thinking,
                TurnId = turnId,
                NextTurnOrdinal = turnId + 1,
                ActiveUserId = userId,
            }, out _, out _);
            return ValueTask.FromResult(new ControlVerdict(Accepted: true, StateChanged: true));
        }

        public ValueTask<ControlVerdict> CompleteBackgroundTurnAsync(long turnId, CancellationToken cancellationToken = default)
        {
            AssistantSnapshot snap = stateStore.Current;
            if (snap.ActiveTurn.TurnId == turnId)
            {
                _ = stateStore.TryCommitTurnState(snap.TurnVersion, snap.ToTurnState() with
                {
                    ConversationState = AssistantState.Idle,
                    TurnId = 0,
                    ActiveUserId = null,
                }, out _, out _);
            }
            return ValueTask.FromResult(new ControlVerdict(Accepted: true, StateChanged: true));
        }
    }
}
