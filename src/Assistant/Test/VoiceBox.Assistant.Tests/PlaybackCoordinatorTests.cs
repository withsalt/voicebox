using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Playback.Models;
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

    private static async IAsyncEnumerable<SpeakableTextDelta> WaitForCancellationAsync(
        TaskCompletionSource started,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        started.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
        yield break;
    }
}
