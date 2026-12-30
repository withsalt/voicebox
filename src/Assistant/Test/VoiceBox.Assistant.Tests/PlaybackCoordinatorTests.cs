using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Kernel;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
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
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;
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
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.Zero },
            16000,
            1);
        using var runCancellation = new CancellationTokenSource();
        _ = coordinator.Start(runCancellation.Token);

        var streamStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle submission = await coordinator.EnqueueAsync(ownerTurnId: 1, WaitForCancellationAsync(streamStarted), CancellationToken.None);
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
        // speech (ownerTurnId == null) or a newer turn, while reserved StopCurrentSpeech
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
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.Zero },
            16000,
            1);
        using var runCancellation = new CancellationTokenSource();
        _ = coordinator.Start(runCancellation.Token);

        // 1. Active host speech (ownerTurnId == null) must ignore StopOwnedPlayback(turnId).
        var hostStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle hostSpeech = await coordinator.EnqueueAsync(ownerTurnId: null, WaitForCancellationAsync(hostStarted), CancellationToken.None);
        await hostStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Null(coordinator.ActiveOwnerTurnId);
        Assert.False(coordinator.StopOwnedPlayback(1));
        Assert.Equal(PlaybackStopOutcome.NotOwned, coordinator.TryStopActivePlayback(expectedOwnerTurnId: 1));
        Assert.False(hostSpeech.Completion.IsCompleted);

        // Reserved public StopCurrentSpeech stops host speech cleanly.
        coordinator.StopCurrentSpeech();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => hostSpeech.Completion);

        // 2. Turn 2 active: a late StopOwnedPlayback(1) must NEVER kill Turn 2.
        var turn2Started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle turn2 = await coordinator.EnqueueAsync(ownerTurnId: 2, WaitForCancellationAsync(turn2Started), CancellationToken.None);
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
        var options = new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.Zero };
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
        using var userSlots = new UserSlotManager(
            options,
            voiceprintMode: false,
            [AssistantUserProfile.Default],
            borrowedDefaultSession: conversation,
            sessionFactory: null,
            16000,
            1,
            stateStore,
            tasks,
            NullLogger.Instance);
        using var coordinator = new ResponseCoordinator(
            options,
            bargeInInstalled: false,
            userSlots,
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
            () => coordinator.RunRecognizedTextTurnAsync(1, ConversationUser.DefaultUserId, "查一下天气", CancellationToken.None, operationId: 1, runtimeCancellationToken: runCts.Token));
        slots.RetireTurn(1);

        // Turn 2: Explicit cancellation via ResponseCoordinator.Cancel(2) must publish isFailure=false.
        Assert.True(TurnStateMachine.TryReturnToIdle(thinking1, 1, out TurnState idle1));
        Assert.True(TurnStateMachine.TryStartListening(idle1, 2, TurnAuthorizationStatus.NotRequired, out TurnState listening2));
        Assert.True(TurnStateMachine.TryRecognitionCompleted(listening2, 2, out TurnState thinking2));
        stateStore.Publish(thinking2);
        slots.BeginTurn(2);
        conversation.StreamEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        conversation.Mode = ScriptedConversationMode.WaitForCancellation;

        Task turn2Task = coordinator.RunRecognizedTextTurnAsync(2, ConversationUser.DefaultUserId, "取消这个回合", CancellationToken.None, operationId: 2, runtimeCancellationToken: runCts.Token);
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

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task StopDuringInFlightTryEnqueue_ClearsLateWriteAndPreservesNextRequestFirstFrame(bool testSlowRetryPath)
    {
        var output = new ControllableAudioOutput
        {
            AutoComplete = false,
            RejectFirstEnqueue = testSlowRetryPath,
        };
        output.PauseOnAcceptedAttempt = true;
        var startupGuard = new PlaybackStartupGuard();
        var startedTurns = new List<long>();
        using var coordinator = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            output,
            startupGuard,
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.Zero },
            16000,
            1,
            onPlaybackStarted: turnId => { lock (startedTurns) startedTurns.Add(turnId); });
        using var runCts = new CancellationTokenSource();
        _ = coordinator.Start(runCts.Token);

        SpeechPlaybackHandle first = await coordinator.EnqueueAsync(ownerTurnId: 1, SingleDeltaAsync("第一段播报。"), CancellationToken.None);
        Assert.True(output.PausedInEnqueue.Wait(TimeSpan.FromSeconds(5)));

        // Issue stop while writer is already inside TryEnqueue (before committing to device queue).
        Assert.True(coordinator.StopOwnedPlayback(1));
        Assert.Equal(1, output.ClearQueueCount);

        // Queue a second request before releasing the paused write to prove its first frame is never cleared.
        output.PauseOnAcceptedAttempt = false;
        output.AutoComplete = true;
        SpeechPlaybackHandle second = await coordinator.EnqueueAsync(ownerTurnId: 2, SingleDeltaAsync("第二段正常。"), CancellationToken.None);

        output.ResumeEnqueue.Set();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => first.Completion.WaitAsync(TimeSpan.FromSeconds(5)));
        await second.Completion.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(0, output.QueueSize);
        Assert.False(output.IsPlaying);
        Assert.True(output.ClearQueueCount >= 2);
        // Only the second request (turn 2) should have notified playback started; the stopped first write must not.
        lock (startedTurns)
            Assert.Equal([2L], startedTurns);
        Assert.Equal(1, output.EnqueuedAfterLastClear);
        await coordinator.StopAsync();
    }

    [Theory]
    [InlineData(0)]
    [InlineData(20)]
    public async Task TtsFailureAfterAudioEnqueued_ClearsDeviceQueuePreservesOriginalExceptionAndAllowsNextRequest(int prerollMs)
    {
        var output = new ControllableAudioOutput
        {
            AutoComplete = false,
            ThrowOnNextClear = true,
        };
        var tts = new FaultingTtsService { FailAfterFirstChunk = true };
        var startupGuard = new PlaybackStartupGuard();
        using var coordinator = new SpeechPlaybackCoordinator(
            tts,
            output,
            startupGuard,
            NullLogger.Instance,
            new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.FromMilliseconds(prerollMs) },
            16000,
            1);
        using var runCts = new CancellationTokenSource();
        _ = coordinator.Start(runCts.Token);

        SpeechPlaybackHandle failed = await coordinator.EnqueueAsync(ownerTurnId: 1, SingleDeltaAsync("测试失败。"), CancellationToken.None);
        InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(() => failed.Completion.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal("simulated TTS stream fault", ex.Message);
        Assert.Equal(1, output.ClearQueueCount);

        // Now verify clean queue clearing when ClearQueue succeeds AND subsequent request works cleanly.
        output.ThrowOnNextClear = false;
        SpeechPlaybackHandle failedClean = await coordinator.EnqueueAsync(ownerTurnId: 2, SingleDeltaAsync("第二次失败。"), CancellationToken.None);
        InvalidOperationException ex2 = await Assert.ThrowsAsync<InvalidOperationException>(() => failedClean.Completion.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal("simulated TTS stream fault", ex2.Message);
        Assert.Equal(0, output.QueueSize);
        Assert.False(output.IsPlaying);

        tts.FailAfterFirstChunk = false;
        output.AutoComplete = true;
        SpeechPlaybackHandle recovered = await coordinator.EnqueueAsync(ownerTurnId: 3, SingleDeltaAsync("恢复播报。"), CancellationToken.None);
        await recovered.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(1, output.EnqueuedAfterLastClear);
        await coordinator.StopAsync();
    }

    [Fact]
    public async Task PlaybackDrainWaiter_StallRecoveryAndCancel_EnforceMonotonicTimeoutAndCancellation()
    {
        var output = new ControllableAudioOutput { AutoComplete = false };
        Assert.True(output.TryEnqueue([0.2f, 0.2f], out _));
        var clock = new SteppingTimeProvider();
        var waiter = new PlaybackDrainWaiter(output, NullLogger.Instance, tailBufferMs: 100, clock);

        // 1. Device remains stalled -> must throw TimeoutException based on monotonic clock.
        Task stallTask = waiter.WaitAsync(totalSamples: 320, sampleRate: 16000, CancellationToken.None);
        await clock.AdvanceUntilCompletedAsync(stallTask, step: TimeSpan.FromMilliseconds(50), maxSteps: 200);
        await Assert.ThrowsAsync<TimeoutException>(() => stallTask);

        // 2. Device stalls briefly then recovers before timeout -> completes cleanly including tail buffer.
        Task recoverTask = waiter.WaitAsync(totalSamples: 320, sampleRate: 16000, CancellationToken.None);
        await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(50));
        Assert.False(recoverTask.IsCompleted);
        output.CompletePlayback();
        await clock.AdvanceUntilCompletedAsync(recoverTask, step: TimeSpan.FromMilliseconds(50), maxSteps: 20);
        await recoverTask;

        // 3. Cancellation during poll wait -> throws OperationCanceledException immediately.
        Assert.True(output.TryEnqueue([0.2f], out _));
        using var cts = new CancellationTokenSource();
        Task cancelTask = waiter.WaitAsync(totalSamples: 320, sampleRate: 16000, cts.Token);
        await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(50));
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelTask.WaitAsync(TimeSpan.FromSeconds(2)));

        // 4. Cancellation during tailBufferMs wait -> also propagates OperationCanceledException.
        output.CompletePlayback();
        using var tailCts = new CancellationTokenSource();
        Task tailCancelTask = waiter.WaitAsync(totalSamples: 0, sampleRate: 16000, tailCts.Token);
        await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(50));
        await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(50));
        await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(50));
        tailCts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => tailCancelTask.WaitAsync(TimeSpan.FromSeconds(2)));
    }

    [Fact]
    public async Task DrainStall_FaultsPlaybackClearsQueueAndNeverPublishesAssistantReplied()
    {
        var output = new ControllableAudioOutput { AutoComplete = false };
        var clock = new SteppingTimeProvider();
        var options = new VoiceAssistantOptions { MinSentenceChars = 1, PlaybackTailBuffer = TimeSpan.Zero, PlaybackPreRoll = TimeSpan.Zero };
        var startupGuard = new PlaybackStartupGuard(clock);
        using var playback = new SpeechPlaybackCoordinator(
            new FakeTtsService(),
            output,
            startupGuard,
            NullLogger.Instance,
            options,
            16000,
            1,
            timeProvider: clock);
        using var runCts = new CancellationTokenSource();
        _ = playback.Start(runCts.Token);

        SpeechPlaybackHandle hostSpeech = await playback.EnqueueSpeechAsync("卡住设备。", SpeechQueuePosition.Tail, CancellationToken.None);
        await clock.AdvanceUntilCompletedAsync(hostSpeech.Completion, step: TimeSpan.FromMilliseconds(50), maxSteps: 200);

        await Assert.ThrowsAsync<TimeoutException>(() => hostSpeech.Completion);
        Assert.Equal(0, output.QueueSize);
        Assert.False(output.IsPlaying);
        Assert.Equal(1, output.ClearQueueCount);

        // Also verify conversation ResponseCoordinator path never emits PlaybackCompleted on drain timeout.
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        var slots = new TurnSlots();
        var inputGate = new InputGate();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        await using var events = new AssistantEventPublisher(this, stateStore, NullLogger.Instance, startWorker: true);
        var faults = new BargeInDataPlaneController(detector: null, mailbox, lifecycle);
        var echoGuard = new PlaybackTextEchoGuard();
        var conversation = new FakeConversationSession();
        using var userSlots = new UserSlotManager(
            options,
            voiceprintMode: false,
            [AssistantUserProfile.Default],
            borrowedDefaultSession: conversation,
            sessionFactory: null,
            16000,
            1,
            stateStore,
            tasks,
            NullLogger.Instance);
        using var responseCoordinator = new ResponseCoordinator(
            options,
            bargeInInstalled: false,
            userSlots,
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

        var observedMessages = new List<ControlMessage>();
        mailbox.Bind(new AllMessageRecordingHandler(observedMessages));
        mailbox.EnsureStarted();

        Assert.True(TurnStateMachine.TryStartListening(stateStore.Snapshot, 1, TurnAuthorizationStatus.NotRequired, out TurnState listening));
        Assert.True(TurnStateMachine.TryRecognitionCompleted(listening, 1, out TurnState thinking));
        stateStore.Publish(thinking);
        slots.BeginTurn(1);

        Task turnTask = responseCoordinator.RunRecognizedTextTurnAsync(1, ConversationUser.DefaultUserId, "你好", CancellationToken.None, operationId: 1, runtimeCancellationToken: runCts.Token);
        await clock.AdvanceUntilCompletedAsync(turnTask, step: TimeSpan.FromMilliseconds(50), maxSteps: 200);
        await Assert.ThrowsAsync<TimeoutException>(() => turnTask);
        slots.RetireTurn(1);

        await playback.StopAsync();
        mailbox.RequestStop();
        mailbox.WaitForCompletion();

        Assert.Equal(0, output.QueueSize);
        Assert.False(output.IsPlaying);
        lock (observedMessages)
        {
            Assert.DoesNotContain(observedMessages, static m => m.Kind == ControlMessageKind.PlaybackCompleted);
            Assert.Contains(observedMessages, static m => m.Kind == ControlMessageKind.ResponseTerminated && m.Flag);
        }
    }

    private sealed class ControllableAudioOutput : IAssistantAudioOutput
    {
        private readonly object _lock = new();
        private int _queueSize;
        private bool _isPlaying;
        private int _clearCount;
        private int _enqueuedAfterLastClear;
        private bool _rejectedOnce;

        public uint SampleRate => 16000;
        public uint ChannelCount => 1;
        public SampleFormat SampleFormat => SampleFormat.Float32;
        public AudioServiceState State => AudioServiceState.Active;
        public bool AutoComplete { get; set; } = true;
        public bool RejectFirstEnqueue { get; set; }
        public bool PauseOnAcceptedAttempt { get; set; }
        public bool ThrowOnNextClear { get; set; }
        public ManualResetEventSlim PausedInEnqueue { get; } = new(false);
        public ManualResetEventSlim ResumeEnqueue { get; } = new(false);
        public bool IsPlaying { get { lock (_lock) return _isPlaying; } }
        public int QueueSize { get { lock (_lock) return _queueSize; } }
        public int ClearQueueCount { get { lock (_lock) return _clearCount; } }
        public int EnqueuedAfterLastClear { get { lock (_lock) return _enqueuedAfterLastClear; } }

        public event EventHandler? OnPlaybackCompleted;

        public bool TryEnqueue(ReadOnlySpan<float> samples, out int droppedSamples)
        {
            droppedSamples = 0;
            if (RejectFirstEnqueue && !_rejectedOnce)
            {
                _rejectedOnce = true;
                droppedSamples = samples.Length;
                return false;
            }

            bool autoComplete = AutoComplete;
            if (PauseOnAcceptedAttempt)
            {
                PausedInEnqueue.Set();
                if (!ResumeEnqueue.Wait(TimeSpan.FromSeconds(5)))
                    throw new TimeoutException("Test did not release TryEnqueue pause.");
            }

            lock (_lock)
            {
                _enqueuedAfterLastClear++;
                if (autoComplete)
                {
                    _queueSize = 0;
                    _isPlaying = false;
                }
                else
                {
                    _queueSize++;
                    _isPlaying = true;
                }
            }

            return true;
        }

        public void ClearQueue()
        {
            lock (_lock)
            {
                _clearCount++;
                if (ThrowOnNextClear)
                    throw new InvalidOperationException("simulated ClearQueue failure");

                _queueSize = 0;
                _isPlaying = false;
                _enqueuedAfterLastClear = 0;
            }
        }

        public void CompletePlayback()
        {
            lock (_lock)
            {
                _queueSize = 0;
                _isPlaying = false;
            }

            OnPlaybackCompleted?.Invoke(this, EventArgs.Empty);
        }

        public void SetGain(float gain) { }
    }

    private sealed class FaultingTtsService : IStreamingTtsService
    {
        public bool FailAfterFirstChunk { get; set; }
        public int OutputSampleRate => 16000;
        public int OutputChannels => 1;
        public IReadOnlyList<TtsVoice> ListVoices() => [];
        public TtsVoice? GetDefaultVoice() => null;

        public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
            => Task.FromResult(new TtsResult { Samples = new float[320], SampleRate = OutputSampleRate, Channels = OutputChannels, Voice = "test" });

        public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
            string text,
            TtsSynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            await Task.Yield();
            ct.ThrowIfCancellationRequested();
            yield return new TtsAudioChunk
            {
                Samples = new float[640],
                SampleRate = OutputSampleRate,
                Channels = OutputChannels,
                IsFinal = !FailAfterFirstChunk,
                EmittedSeconds = 0.04,
            };
            if (FailAfterFirstChunk)
                throw new InvalidOperationException("simulated TTS stream fault");
        }

        public void Dispose() { }
    }

    private sealed class AllMessageRecordingHandler(List<ControlMessage> messages) : IControlMailboxHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message)
        {
            lock (messages)
                messages.Add(message);
            return new ControlVerdict(Accepted: true, StateChanged: false);
        }

        public void HandleTerminalFault(AssistantFailure failure) { }
    }

    private sealed class SteppingTimeProvider : TimeProvider
    {
        private readonly object _lock = new();
        private readonly List<ManualTimer> _timers = [];
        private long _elapsedTicks;

        public override long TimestampFrequency => TimeSpan.TicksPerSecond;

        public override long GetTimestamp() => Volatile.Read(ref _elapsedTicks);

        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            var timer = new ManualTimer(this, callback, state);
            timer.Change(dueTime, period);
            return timer;
        }

        public async Task AdvanceStepAsync(TimeSpan step)
        {
            List<ManualTimer>? ready = null;
            lock (_lock)
            {
                long next = _elapsedTicks + step.Ticks;
                Volatile.Write(ref _elapsedTicks, next);
                for (int i = _timers.Count - 1; i >= 0; i--)
                {
                    ManualTimer timer = _timers[i];
                    if (timer.DueTicks <= next)
                    {
                        _timers.RemoveAt(i);
                        (ready ??= []).Add(timer);
                    }
                }
            }

            if (ready is not null)
            {
                for (int i = 0; i < ready.Count; i++)
                    ready[i].Fire();
            }

            await Task.Yield();
        }

        public async Task AdvanceUntilCompletedAsync(Task target, TimeSpan step, int maxSteps)
        {
            for (int i = 0; i < maxSteps && !target.IsCompleted; i++)
            {
                await AdvanceStepAsync(step);
                for (int spin = 0; spin < 10 && !target.IsCompleted && !HasPendingTimers(); spin++)
                    await Task.Delay(5);
            }
        }

        private bool HasPendingTimers()
        {
            lock (_lock)
                return _timers.Count > 0;
        }

        private void Schedule(ManualTimer timer, TimeSpan dueTime)
        {
            lock (_lock)
            {
                _timers.Remove(timer);
                if (dueTime == Timeout.InfiniteTimeSpan)
                    return;

                timer.DueTicks = _elapsedTicks + Math.Max(0, dueTime.Ticks);
                _timers.Add(timer);
            }
        }

        private void Remove(ManualTimer timer)
        {
            lock (_lock)
                _timers.Remove(timer);
        }

        private sealed class ManualTimer(SteppingTimeProvider owner, TimerCallback callback, object? state) : ITimer
        {
            private int _disposed;

            public long DueTicks { get; set; }

            public bool Change(TimeSpan dueTime, TimeSpan period)
            {
                if (Volatile.Read(ref _disposed) != 0)
                    return false;
                owner.Schedule(this, dueTime);
                return true;
            }

            public void Fire()
            {
                if (Volatile.Read(ref _disposed) == 0)
                    callback(state);
            }

            public void Dispose()
            {
                if (Interlocked.Exchange(ref _disposed, 1) == 0)
                    owner.Remove(this);
            }

            public ValueTask DisposeAsync()
            {
                Dispose();
                return ValueTask.CompletedTask;
            }
        }
    }

    private static async IAsyncEnumerable<SpeakableTextDelta> SingleDeltaAsync(
        string text,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        yield return new SpeakableTextDelta(text);
        await Task.CompletedTask;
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
