using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.Playback.Buffering;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.TtsService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class PlaybackCoordinatorTests
{
    private static readonly PcmFormat Format16kMono = new(16000, 1);

    [Fact]
    public async Task StopOwnedPlayback_RepeatedStopDoesNotClearStartupGuardAgain()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play, clock);
        var startupGuard = new PlaybackStartupGuard(clock);
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1);
        await using var coordinator = new PlaybackCoordinator(
            TestContextFactory.CreateAssistantContext(time: clock),
            config,
            new FakeTtsService(),
            frontend.Output,
            startupGuard,
            logger: NullLogger.Instance);
        using var runCancellation = new CancellationTokenSource();
        await coordinator.StartAsync(runCancellation.Token);

        var streamStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle submission = await coordinator.EnqueueAsync(ownerTurnId: 1, WaitForCancellationAsync(streamStarted), CancellationToken.None);
        await streamStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Act
        bool firstStop = coordinator.StopOwnedPlayback(1);
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => submission.Completion);
        startupGuard.Start(1000);
        bool repeatedStop = coordinator.StopOwnedPlayback(1);

        // Assert
        Assert.True(firstStop);
        Assert.True(repeatedStop);
        Assert.True(startupGuard.RemainingMilliseconds > 0);
    }

    [Fact]
    public async Task StopOwnedPlayback_NeverStopsHostSpeechOrNewerTurn_WhileStopCurrentStopsHostSpeech()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play, clock);
        var startupGuard = new PlaybackStartupGuard(clock);
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1);
        await using var coordinator = new PlaybackCoordinator(
            TestContextFactory.CreateAssistantContext(time: clock),
            config,
            new FakeTtsService(),
            frontend.Output,
            startupGuard,
            logger: NullLogger.Instance);
        using var runCancellation = new CancellationTokenSource();
        await coordinator.StartAsync(runCancellation.Token);

        // Act & Assert 1: Active host speech ignores StopOwnedPlayback(1), stops on StopCurrentSpeech.
        var hostStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle hostSpeech = await coordinator.EnqueueAsync(ownerTurnId: null, WaitForCancellationAsync(hostStarted), CancellationToken.None);
        await hostStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Null(coordinator.ActiveOwnerTurnId);
        Assert.True(coordinator.IsUnownedPlaybackActive);
        Assert.False(coordinator.StopOwnedPlayback(1));
        Assert.Equal(PlaybackStopOutcome.NotOwned, coordinator.TryStopActivePlayback(expectedOwnerTurnId: 1));
        Assert.False(hostSpeech.Completion.IsCompleted);

        coordinator.StopCurrentSpeech();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => hostSpeech.Completion);

        // Act & Assert 2: Turn 2 ignores stale StopOwnedPlayback(1), stops on StopOwnedPlayback(2).
        var turn2Started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle turn2 = await coordinator.EnqueueAsync(ownerTurnId: 2, WaitForCancellationAsync(turn2Started), CancellationToken.None);
        await turn2Started.Task.WaitAsync(TimeSpan.FromSeconds(5));

        Assert.Equal(2, coordinator.ActiveOwnerTurnId);
        Assert.False(coordinator.StopOwnedPlayback(1));
        Assert.Equal(PlaybackStopOutcome.NotOwned, coordinator.TryStopActivePlayback(expectedOwnerTurnId: 1));
        Assert.False(turn2.Completion.IsCompleted);

        Assert.True(coordinator.StopOwnedPlayback(2));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn2.Completion);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public async Task StopDuringInFlightTryEnqueue_ClearsLateWriteAndPreservesNextRequestFirstFrame(bool testSlowRetryPath)
    {
        // Arrange
        var output = new ControllableAudioOutput
        {
            AutoComplete = false,
            RejectFirstEnqueue = testSlowRetryPath,
            PauseOnAcceptedAttempt = true,
        };
        var clock = new SteppingTimeProvider();
        var startupGuard = new PlaybackStartupGuard(clock);
        var observer = new RecordingPlaybackObserver(startupGuard);
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, startupGuardMs: 250);
        await using var coordinator = new PlaybackCoordinator(
            TestContextFactory.CreateAssistantContext(time: clock),
            config,
            new FakeTtsService(),
            output,
            startupGuard,
            observer,
            logger: NullLogger.Instance);
        using var runCts = new CancellationTokenSource();
        await coordinator.StartAsync(runCts.Token);

        // Act
        SpeechPlaybackHandle first = await coordinator.EnqueueAsync(ownerTurnId: 1, SingleDeltaAsync("第一段播报。"), CancellationToken.None);
        if (testSlowRetryPath)
        {
            await clock.WaitForPendingTimerAsync();
            await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(20));
        }

        Assert.True(output.PausedInEnqueue.Wait(TimeSpan.FromSeconds(5)));

        Assert.True(coordinator.StopOwnedPlayback(1));
        Assert.Equal(1, output.ClearQueueCount);

        output.PauseOnAcceptedAttempt = false;
        output.AutoComplete = true;
        SpeechPlaybackHandle second = await coordinator.EnqueueAsync(ownerTurnId: 2, SingleDeltaAsync("第二段正常。"), CancellationToken.None);
        output.ResumeEnqueue.Set();

        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => first.Completion.WaitAsync(TimeSpan.FromSeconds(5)));
        await clock.AdvanceUntilCompletedAsync(second.Completion, TimeSpan.FromMilliseconds(50), maxSteps: 20);
        await second.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        await coordinator.StopAsync();

        // Assert
        Assert.Equal(0, output.QueueSize);
        Assert.False(output.IsPlaying);
        Assert.True(output.ClearQueueCount >= 2);
        Assert.Equal([2L], observer.CommittedTurns);
        Assert.Contains(1L, observer.AbortedTurns);
        Assert.Equal(1, output.EnqueuedAfterLastClear);
    }

    [Theory]
    [InlineData(0)]
    [InlineData(20)]
    public async Task TtsFailureAfterAudioEnqueued_ClearsDeviceQueuePreservesOriginalExceptionAndAllowsNextRequest(int prerollMs)
    {
        // Arrange
        var output = new ControllableAudioOutput
        {
            AutoComplete = false,
            ThrowOnNextClear = true,
        };
        var tts = new FakeTtsService { FailAfterFirstChunk = true };
        var clock = new SteppingTimeProvider();
        var startupGuard = new PlaybackStartupGuard(clock);
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, preRollMs: prerollMs);
        await using var coordinator = new PlaybackCoordinator(
            TestContextFactory.CreateAssistantContext(time: clock),
            config,
            tts,
            output,
            startupGuard,
            logger: NullLogger.Instance);
        using var runCts = new CancellationTokenSource();
        await coordinator.StartAsync(runCts.Token);

        // Act & Assert 1: Preserve original TTS fault even when ClearQueue throws.
        SpeechPlaybackHandle failed = await coordinator.EnqueueAsync(ownerTurnId: 1, SingleDeltaAsync("测试失败。"), CancellationToken.None);
        InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(() => failed.Completion.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal("simulated TTS stream fault", ex.Message);
        Assert.Equal(1, output.ClearQueueCount);

        // Act & Assert 2: Clean queue clear when ClearQueue succeeds, then next request recovers.
        output.ThrowOnNextClear = false;
        SpeechPlaybackHandle failedClean = await coordinator.EnqueueAsync(ownerTurnId: 2, SingleDeltaAsync("第二次失败。"), CancellationToken.None);
        InvalidOperationException ex2 = await Assert.ThrowsAsync<InvalidOperationException>(() => failedClean.Completion.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal("simulated TTS stream fault", ex2.Message);
        Assert.Equal(0, output.QueueSize);
        Assert.False(output.IsPlaying);

        tts.FailAfterFirstChunk = false;
        output.AutoComplete = true;
        SpeechPlaybackHandle recovered = await coordinator.EnqueueAsync(ownerTurnId: 3, SingleDeltaAsync("恢复播报。"), CancellationToken.None);
        await clock.AdvanceUntilCompletedAsync(recovered.Completion, TimeSpan.FromMilliseconds(50), maxSteps: 20);
        await recovered.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(1, output.EnqueuedAfterLastClear);
        await coordinator.StopAsync();
    }

    [Fact]
    public async Task PlaybackDrainWaiter_StallRecoveryAndCancel_EnforceMonotonicTimeoutAndCancellation()
    {
        // Arrange
        var output = new ControllableAudioOutput { AutoComplete = false };
        Assert.True(output.TryEnqueue([0.2f, 0.2f], out _));
        var clock = new SteppingTimeProvider();
        var waiter = new PlaybackDrainWaiter(output, NullLogger.Instance, tailBufferMs: 100, clock);

        // Act & Assert 1: Stalled device throws TimeoutException based on monotonic clock.
        Task stallTask = waiter.WaitAsync(totalSamples: 320, sampleRate: 16000, CancellationToken.None);
        await clock.AdvanceUntilCompletedAsync(stallTask, step: TimeSpan.FromMilliseconds(50), maxSteps: 200);
        await Assert.ThrowsAsync<TimeoutException>(() => stallTask);

        // Act & Assert 2: Brief stall recovers before timeout and honors tailBufferMs.
        Task recoverTask = waiter.WaitAsync(totalSamples: 320, sampleRate: 16000, CancellationToken.None);
        await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(50));
        Assert.False(recoverTask.IsCompleted);
        output.CompletePlayback();
        await clock.AdvanceUntilCompletedAsync(recoverTask, step: TimeSpan.FromMilliseconds(50), maxSteps: 20);
        await recoverTask;

        // Act & Assert 3: Cancellation during poll wait.
        Assert.True(output.TryEnqueue([0.2f], out _));
        using var cts = new CancellationTokenSource();
        Task cancelTask = waiter.WaitAsync(totalSamples: 320, sampleRate: 16000, cts.Token);
        await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(50));
        cts.Cancel();
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => cancelTask.WaitAsync(TimeSpan.FromSeconds(2)));

        // Act & Assert 4: Cancellation during tailBufferMs wait.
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
    public async Task DrainStall_FaultsHostPlaybackClearsQueueAndNotifiesPlaybackStopped()
    {
        // Arrange
        var output = new ControllableAudioOutput { AutoComplete = false };
        var clock = new SteppingTimeProvider();
        var startupGuard = new PlaybackStartupGuard(clock);
        var observer = new RecordingPlaybackObserver(startupGuard);
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1);
        await using var coordinator = new PlaybackCoordinator(
            TestContextFactory.CreateAssistantContext(time: clock),
            config,
            new FakeTtsService(),
            output,
            startupGuard,
            observer,
            logger: NullLogger.Instance);
        using var runCts = new CancellationTokenSource();
        await coordinator.StartAsync(runCts.Token);

        // Act
        SpeechPlaybackHandle hostSpeech = await coordinator.EnqueueSpeechAsync("卡住设备。", SpeechQueuePosition.Tail, CancellationToken.None);
        await clock.AdvanceUntilCompletedAsync(hostSpeech.Completion, step: TimeSpan.FromMilliseconds(50), maxSteps: 200);

        // Assert
        await Assert.ThrowsAsync<TimeoutException>(() => hostSpeech.Completion);
        Assert.Equal(0, output.QueueSize);
        Assert.False(output.IsPlaying);
        Assert.Equal(1, output.ClearQueueCount);
        Assert.Equal(1, observer.StoppedCount);
    }

    [Fact]
    public async Task TtsPlaybackPump_SameFormatBypass_SkipsResamplerAndPreservesSamplesBitExact()
    {
        // Arrange
        float[] expected = [0.1f, -0.25f, 0.5f, 0.75f, -0.9f, 0.0f];
        var tts = new FakeTtsService
        {
            OutputSampleRate = 16000,
            OutputChannels = 1,
            ScriptedChunks = [new TtsAudioChunk { Samples = expected, SampleRate = 16000, Channels = 1, IsFinal = true }],
        };
        var output = new ControllableAudioOutput { AutoComplete = true };
        using var resampler = new SpyAudioResampleService(targetSampleRate: 16000, targetChannels: 1);
        var clock = new SteppingTimeProvider();
        var observer = new RecordingPlaybackObserver();
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1);
        var pump = new TtsPlaybackPump(config, tts, ttsOptions: null, output, resampler, clock, NullLogger.Instance, ownerTurnId: 7, observer);

        // Act
        Task<string> runTask = pump.RunAsync(SingleDeltaAsync("同格式直通。"), CancellationToken.None);
        await clock.AdvanceUntilCompletedAsync(runTask, step: TimeSpan.FromMilliseconds(50), maxSteps: 20);
        string text = await runTask;

        // Assert
        Assert.Equal("同格式直通。", text);
        Assert.Equal(0, resampler.ResetCallCount);
        Assert.Equal(0, resampler.ConvertCallCount);
        Assert.Equal(0, resampler.FlushCallCount);
        Assert.Equal(expected, output.SnapshotEnqueuedSamples());
        Assert.Equal([(7L, "同格式直通。")], observer.Sentences);
    }

    [Fact]
    public async Task TtsPlaybackPump_FormatMismatchAndMidSentenceSwitch_ResamplesAndFlushesCleanly()
    {
        // Arrange: Chunk 1 is 24kHz/1ch (needs resample), Chunk 2 switches to 16kHz/1ch (must flush resampler then bypass).
        var chunk24k = new float[2400];
        for (int i = 0; i < chunk24k.Length; i++)
            chunk24k[i] = MathF.Sin(2f * MathF.PI * 440f * i / 24000f) * 0.4f;
        float[] chunk16kTail = [0.123f, -0.456f, 0.789f, -0.321f];

        var tts = new FakeTtsService
        {
            OutputSampleRate = 24000,
            OutputChannels = 1,
            ScriptedChunks =
            [
                new TtsAudioChunk { Samples = chunk24k, SampleRate = 24000, Channels = 1, IsFinal = false },
                new TtsAudioChunk { Samples = chunk16kTail, SampleRate = 16000, Channels = 1, IsFinal = true },
            ],
        };
        var output = new ControllableAudioOutput { AutoComplete = true };
        using var resampler = new SpyAudioResampleService(targetSampleRate: 16000, targetChannels: 1);
        var clock = new SteppingTimeProvider();
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1);
        var pump = new TtsPlaybackPump(config, tts, ttsOptions: null, output, resampler, clock, NullLogger.Instance, ownerTurnId: 8);

        // Act
        Task<string> runTask = pump.RunAsync(SingleDeltaAsync("异格式重采样。"), CancellationToken.None);
        await clock.AdvanceUntilCompletedAsync(runTask, step: TimeSpan.FromMilliseconds(50), maxSteps: 20);
        await runTask;
        float[] allSamples = output.SnapshotEnqueuedSamples();

        // Assert: Resampler ran once for 24k chunk, flushed before switching to 16k bypass, and tail matches bit-exact.
        Assert.Equal(1, resampler.ResetCallCount);
        Assert.Equal(1, resampler.ConvertCallCount);
        Assert.Equal(1, resampler.FlushCallCount);
        Assert.True(allSamples.Length > 1500 && allSamples.Length < 1700, $"Unexpected resampled length {allSamples.Length}.");
        Assert.Equal(chunk16kTail, allSamples[^chunk16kTail.Length..]);
    }

    [Fact]
    public async Task BoundedPlaybackWriter_Bug19_SoleFirstWriteGuardAndSymmetricRollback()
    {
        // Arrange 1: Happy path — guard armed BEFORE first write via observer (BUG-19), committed ONCE, second write does not re-arm or re-fire.
        var clock = new SteppingTimeProvider();
        var guard = new PlaybackStartupGuard(clock);
        var observer = new RecordingPlaybackObserver(guard);
        var output = new ControllableAudioOutput { AutoComplete = true };
        var writer = new BoundedPlaybackWriter(output, NullLogger.Instance, clock, ownerTurnId: 11, observer, startupGuardMs: 300);

        // Act 1
        await writer.EnqueueAsync(new float[160], CancellationToken.None);
        await clock.AdvanceStepAsync(TimeSpan.FromMilliseconds(400));
        Assert.False(guard.IsActive);
        await writer.EnqueueAsync(new float[160], CancellationToken.None);

        // Assert 1
        Assert.True(observer.GuardActiveDuringBeforeWrite);
        Assert.Equal(300, observer.GuardRemainingMsDuringBeforeWrite);
        Assert.False(guard.IsActive);
        Assert.Equal(["Before:11:300", "Committed:11"], observer.Events);

        // Arrange 2: QueueFull first attempt -> aborts guard & fires Aborted -> retry succeeds -> Before + Committed.
        var retryOutput = new ControllableAudioOutput { AutoComplete = true, RejectFirstEnqueue = true };
        var retryGuard = new PlaybackStartupGuard(clock);
        var retryObserver = new RecordingPlaybackObserver(retryGuard);
        var retryWriter = new BoundedPlaybackWriter(
            retryOutput,
            NullLogger.Instance,
            clock,
            ownerTurnId: 12,
            retryObserver,
            startupGuardMs: 200);

        // Act 2
        Task retryTask = retryWriter.EnqueueAsync(new float[160], CancellationToken.None).AsTask();
        await clock.AdvanceUntilCompletedAsync(retryTask, step: TimeSpan.FromMilliseconds(20), maxSteps: 10);
        await retryTask;

        // Assert 2
        Assert.True(retryGuard.IsActive);
        Assert.Equal(["Before:12:200", "Aborted:12", "Before:12:200", "Committed:12"], retryObserver.Events);

        // Arrange 3: Hardware TryEnqueue throws -> clears guard, fires Aborted, preserves original exception.
        var faultOutput = new ControllableAudioOutput { ThrowOnTryEnqueue = true };
        var faultGuard = new PlaybackStartupGuard(clock);
        var faultObserver = new RecordingPlaybackObserver(faultGuard);
        var faultWriter = new BoundedPlaybackWriter(
            faultOutput,
            NullLogger.Instance,
            clock,
            ownerTurnId: 13,
            faultObserver,
            startupGuardMs: 200);

        // Act & Assert 3
        InvalidOperationException ex = await Assert.ThrowsAsync<InvalidOperationException>(
            () => faultWriter.EnqueueAsync(new float[160], CancellationToken.None).AsTask());
        Assert.Equal("simulated TryEnqueue fault", ex.Message);
        Assert.False(faultGuard.IsActive);
        Assert.Equal(["Before:13:200", "Aborted:13"], faultObserver.Events);
    }

    [Fact]
    public async Task PlaybackCoordinator_DuckerObserverAndLifecycle_WorkEndToEnd()
    {
        // Arrange
        var clock = new SteppingTimeProvider();
        var output = new ControllableAudioOutput { AutoComplete = true };
        var tts = new FakeTtsService { OutputSampleRate = 16000, OutputChannels = 1 };
        using var spyResampler = new SpyAudioResampleService(16000, 1);
        var guard = new PlaybackStartupGuard(clock);
        var observer = new RecordingPlaybackObserver(guard);
        var config = PlaybackConfig.Create(
            Format16kMono,
            minSentenceChars: 1,
            startupGuardMs: 180,
            defaultTtsOptions: new TtsSynthesisOptions { Voice = "voice-a" });
        await using var coordinator = new PlaybackCoordinator(
            TestContextFactory.CreateAssistantContext(time: clock),
            config,
            tts,
            output,
            guard,
            observer,
            spyResampler,
            NullLogger.Instance);

        // Assert initial lifecycle & idle snapshot
        Assert.Equal("Playback", ((ILifecycleParticipant)coordinator).Name);
        Assert.Equal(PlaybackActivitySnapshot.Inactive, coordinator.Activity);

        using var runCts = new CancellationTokenSource();
        await coordinator.StartAsync(runCts.Token);

        // Act 1: Owned turn streaming + TryDuck + Restore + auto-restore when stopped while ducked.
        var turn1Started = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle turn1 = await coordinator.EnqueueAsync(ownerTurnId: 10, WaitForCancellationAsync(turn1Started), CancellationToken.None);
        await turn1Started.Task.WaitAsync(TimeSpan.FromSeconds(5));

        PlaybackActivitySnapshot ownedSnap = coordinator.Activity;
        Assert.True(ownedSnap.IsActive);
        Assert.True(ownedSnap.IsOwnedByTurn);
        Assert.False(ownedSnap.IsUnownedActive);
        Assert.Equal(10, ownedSnap.OwnerTurnId);
        Assert.Equal(1.0f, ownedSnap.Gain);

        Assert.False(coordinator.TryDuck(ownerTurnId: 99, targetGain: 0.25f, out _));
        Assert.True(coordinator.TryDuck(ownerTurnId: 10, targetGain: 0.25f, out float prevGain));
        Assert.Equal(1.0f, prevGain);
        Assert.Equal(0.25f, output.CurrentGain);
        Assert.Equal(0.25f, coordinator.Activity.Gain);

        // Idempotent second duck returns original previousGain without overwriting RestoreGain.
        Assert.True(coordinator.TryDuck(ownerTurnId: 10, targetGain: 0.1f, out float prevGainAgain));
        Assert.Equal(1.0f, prevGainAgain);
        Assert.Equal(0.25f, output.CurrentGain);

        // Restore brings gain back to 1.0f, then re-duck and cancel to verify automatic restore on abort.
        Assert.True(coordinator.Restore(ownerTurnId: 10, restoreGain: prevGain));
        Assert.Equal(1.0f, output.CurrentGain);
        Assert.True(coordinator.TryDuck(ownerTurnId: 10, targetGain: 0.3f, out _));
        Assert.Equal(0.3f, output.CurrentGain);

        Assert.True(coordinator.StopOwnedPlayback(10));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => turn1.Completion.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.Equal(1.0f, output.CurrentGain);
        Assert.Equal(PlaybackActivitySnapshot.Inactive, coordinator.Activity);

        // Act 2: Voice change triggers OnTtsVoiceChanged once; same voice does not re-fire; same-format bypasses resampler.
        Task<string> turn2Task = coordinator.PlayAsync(
            turnId: 11,
            SingleDeltaAsync("新音色播报。"),
            CancellationToken.None,
            new TtsSynthesisOptions { Voice = "voice-b" });
        await clock.AdvanceUntilCompletedAsync(turn2Task, step: TimeSpan.FromMilliseconds(50), maxSteps: 20);
        Assert.Equal("新音色播报。", await turn2Task);

        Task<string> turn3Task = coordinator.PlayAsync(
            turnId: 12,
            SingleDeltaAsync("同音色播报。"),
            CancellationToken.None,
            new TtsSynthesisOptions { Voice = "voice-b" });
        await clock.AdvanceUntilCompletedAsync(turn3Task, step: TimeSpan.FromMilliseconds(50), maxSteps: 20);
        Assert.Equal("同音色播报。", await turn3Task);

        await coordinator.StopAsync();

        // Assert
        Assert.Equal(["voice-b"], observer.VoiceChanges);
        Assert.Equal([11L, 12L], observer.CommittedTurns);
        Assert.Equal(3, observer.StoppedCount);
        Assert.Equal(0, spyResampler.ConvertCallCount);
        Assert.False(spyResampler.IsDisposed);
    }

    [Theory]
    [InlineData(0, 1, 8, 200, 0, 0, 0)]
    [InlineData(16000, 0, 8, 200, 0, 0, 0)]
    [InlineData(16000, 1, 0, 200, 0, 0, 0)]
    [InlineData(16000, 1, 10, 5, 0, 0, 0)]
    [InlineData(16000, 1, 8, 200, -1, 0, 0)]
    [InlineData(16000, 1, 8, 200, 0, -1, 0)]
    [InlineData(16000, 1, 8, 200, 0, 0, -1)]
    public void PlaybackConfig_InvalidArguments_FailFast(int rate, int ch, int minChars, int maxChars, int preRollMs, int tailMs, int guardMs)
    {
        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(
            () => PlaybackConfig.Create(new PcmFormat(rate, ch), minChars, maxChars, preRollMs, tailMs, guardMs));
    }

    [Fact]
    public async Task BoundedPlaybackWriter_ConcurrentCloseDuringWriteAndThrowingCommitObserver_PreserveBug19Symmetry()
    {
        // Arrange 1: Direct writer close during in-flight TryEnqueue (without coordinator clearing guard externally).
        var clock = new SteppingTimeProvider();
        var guard = new PlaybackStartupGuard(clock);
        var observer = new RecordingPlaybackObserver(guard);
        var output = new ControllableAudioOutput { AutoComplete = false, PauseOnAcceptedAttempt = true };
        using var request = new SpeechPlaybackRequest(1, 21, SingleDeltaAsync("测试"), CancellationToken.None, CancellationToken.None);
        var writer = new BoundedPlaybackWriter(output, NullLogger.Instance, clock, ownerTurnId: 21, observer, request, startupGuardMs: 300);

        // Act 1
        Task writeTask = Task.Run(() => writer.EnqueueAsync(new float[160], CancellationToken.None).AsTask());
        Assert.True(output.PausedInEnqueue.Wait(TimeSpan.FromSeconds(5)));
        Assert.True(guard.IsActive);
        request.CloseWrites();
        output.ResumeEnqueue.Set();

        // Assert 1: Writer itself clears startup guard via observer, clears device queue, fires Aborted, never fires Committed.
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => writeTask.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.False(guard.IsActive);
        Assert.Equal(1, output.ClearQueueCount);
        Assert.Equal(["Before:21:300", "Aborted:21"], observer.Events);

        // Arrange 2: Throwing OnFirstHardwareWriteCommitted must be isolated and not fail committed enqueue.
        var throwObserver = new RecordingPlaybackObserver(guard) { ThrowOnFirstWriteCommitted = true };
        var okOutput = new ControllableAudioOutput { AutoComplete = true };
        var okWriter = new BoundedPlaybackWriter(okOutput, NullLogger.Instance, clock, ownerTurnId: 22, throwObserver, startupGuardMs: 250);

        // Act & Assert 2
        await okWriter.EnqueueAsync(new float[160], CancellationToken.None);
        Assert.True(guard.IsActive);
        Assert.Equal([22L], throwObserver.CommittedTurns);
    }

    [Fact]
    public async Task PlaybackCoordinator_StartupTokenCancelConcurrentStopAndGuardClear_MaintainCleanLifecycle()
    {
        // Arrange
        var clock = new SteppingTimeProvider();
        var output = new ControllableAudioOutput { AutoComplete = false };
        var guard = new PlaybackStartupGuard(clock);
        var observer = new RecordingPlaybackObserver(guard);
        var config = PlaybackConfig.Create(Format16kMono, minSentenceChars: 1, startupGuardMs: 400);
        await using var coordinator = new PlaybackCoordinator(
            TestContextFactory.CreateAssistantContext(time: clock),
            config,
            new FakeTtsService(),
            output,
            guard,
            observer,
            logger: NullLogger.Instance);

        // Act 1: Cancelling startupToken AFTER StartAsync returned must NOT kill the playback worker.
        using var startupCts = new CancellationTokenSource();
        await coordinator.StartAsync(startupCts.Token);
        startupCts.Cancel();

        SpeechPlaybackHandle active = await coordinator.EnqueueAsync(ownerTurnId: 30, SingleDeltaAsync("启动后继续播报。"), CancellationToken.None);
        await clock.WaitForPendingTimerAsync();
        Assert.True(guard.IsActive);

        // Act 2: Concurrent StopAsync calls share a single-flight barrier — awaiting ONLY stop2 guarantees cleanup completed before StartAsync!
        Task stop1 = coordinator.StopAsync();
        Task stop2 = coordinator.StopAsync();
        await stop2.WaitAsync(TimeSpan.FromSeconds(5));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => active.Completion.WaitAsync(TimeSpan.FromSeconds(5)));
        Assert.False(guard.IsActive);

        // Act 3: Restart immediately after awaiting stop2 (even without awaiting stop1 first) and complete a fresh request.
        output.AutoComplete = true;
        await coordinator.StartAsync(CancellationToken.None);
        await stop1.WaitAsync(TimeSpan.FromSeconds(5));
        Task<string> afterRestart = coordinator.PlayAsync(31, SingleDeltaAsync("重启后正常。"), CancellationToken.None);
        await clock.AdvanceUntilCompletedAsync(afterRestart, TimeSpan.FromMilliseconds(50), maxSteps: 20);
        Assert.Equal("重启后正常。", await afterRestart);
        await coordinator.StopAsync();
    }

    [Fact]
    public async Task BoundedPlaybackQueue_DequeueAndDispose_HandlesDisposalWithoutThrowingOrLeaking()
    {
        // Arrange
        using var queue = new BoundedPlaybackQueue(capacity: 2);
        queue.Open();
        SpeechPlaybackRequest queued = await queue.EnqueueAsync(
            ownerTurnId: 40,
            SingleDeltaAsync("队列项"),
            CancellationToken.None,
            CancellationToken.None,
            SpeechQueuePosition.Tail);

        // Act
        SpeechPlaybackRequest? dequeued = await queue.DequeueAsync(CancellationToken.None);
        queue.Dispose();

        // Assert
        Assert.Same(queued, dequeued);
        dequeued!.Dispose();
        await Assert.ThrowsAsync<ObjectDisposedException>(() => queue
            .EnqueueAsync(41, SingleDeltaAsync("已释放"), CancellationToken.None, CancellationToken.None, SpeechQueuePosition.Tail)
            .AsTask());
    }

    private static async IAsyncEnumerable<SpeakableTextDelta> SingleDeltaAsync(
        string text,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        cancellationToken.ThrowIfCancellationRequested();
        yield return new SpeakableTextDelta(text);
        await Task.CompletedTask;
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
