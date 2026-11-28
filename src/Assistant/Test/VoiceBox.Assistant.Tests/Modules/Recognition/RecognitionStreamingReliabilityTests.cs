using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Models;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RecognitionStreamingReliabilityTests
{
    [Theory]
    [InlineData("cancelled-after-start")]
    [InlineData("rejected-by-control")]
    [InlineData("control-throws")]
    [InlineData("attach-rejected")]
    public async Task PrepareAsync_AllFourAbortExitPaths_InvokeCancelAndNeverFinish(string scenario)
    {
        var provider = new ScriptedStreamProvider();
        var control = new ScriptedSignalPublisher();
        var module = new RecognitionModule(provider, control, NullLogger.Instance);
        using var prepareCts = new CancellationTokenSource();

        switch (scenario)
        {
            case "cancelled-after-start":
                provider.OnStart = () =>
                {
                    prepareCts.Cancel();
                    return Task.FromResult("sess-cancel");
                };
                break;
            case "rejected-by-control":
                provider.OnStart = () => Task.FromResult("sess-reject");
                control.OnStarted = (_, _, _) => ValueTask.FromResult(false);
                break;
            case "control-throws":
                provider.OnStart = () => Task.FromResult("sess-throw");
                control.OnStarted = (_, _, _) => throw new InvalidOperationException("control boom");
                break;
            case "attach-rejected":
                var startEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                var startRelease = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
                provider.OnStart = () =>
                {
                    startEntered.TrySetResult();
                    return startRelease.Task;
                };
                Task prepareTask = module.PrepareAsync(7, 1, CancellationToken.None);
                await startEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));
                // Force session terminal before StartSessionAsync returns so AttachProviderSession returns false.
                module.ResetAudio(7);
                var session = GetSessionForTurn(module, 7);
                session.MarkTerminal();
                startRelease.SetResult("sess-attach-fail");
                await prepareTask.WaitAsync(TimeSpan.FromSeconds(2));
                Assert.Equal(1, provider.CancelCount);
                Assert.Equal(0, provider.FinishCount);
                Assert.Equal(0, CountPrivateCollection(module, "_turns"));
                Assert.Equal(0, CountPrivateCollection(module, "_sessionsByProviderId"));
                return;
        }

        await module.PrepareAsync(7, 1, prepareCts.Token).WaitAsync(TimeSpan.FromSeconds(2));

        Assert.Equal(1, provider.CancelCount);
        Assert.Equal(0, provider.FinishCount);
        Assert.Equal(0, CountPrivateCollection(module, "_turns"));
        Assert.Equal(0, CountPrivateCollection(module, "_sessionsByProviderId"));
        if (scenario == "control-throws")
            Assert.Single(control.Failed);
    }

    [Theory]
    [InlineData(true)]
    [InlineData(false)]
    public async Task StreamReader_OceOrOdeAfterCancel_SilentlyExitsWithoutPublishingFailure(bool throwObjectDisposed)
    {
        var readerEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var readerExited = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var provider = new ScriptedStreamProvider
        {
            OnStart = () => Task.FromResult("sess-ode"),
            OnReadStream = (sessionId, ct) => StreamThrowingAfterCancelAsync(readerEntered, readerExited, throwObjectDisposed, ct),
        };
        var control = new ScriptedSignalPublisher();
        var module = new RecognitionModule(provider, control, NullLogger.Instance);

        await module.PrepareAsync(3, 1, CancellationToken.None);
        await readerEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        await module.CancelSessionAsync("sess-ode").WaitAsync(TimeSpan.FromSeconds(2));
        await readerExited.Task.WaitAsync(TimeSpan.FromSeconds(2));

        Assert.Equal(1, provider.CancelCount);
        Assert.Equal(0, provider.FinishCount);
        Assert.Empty(control.Failed);
    }

    [Fact]
    public async Task StreamFaultRacingFinish_DoesNotSelfDeadlockAndReportsSingleOutcome()
    {
        var streamGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var finishEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var finishRelease = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var readerStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var provider = new ScriptedStreamProvider
        {
            OnStart = () => Task.FromResult("sess-dual"),
            OnReadStream = (_, ct) => StreamFaultOnGateAsync(readerStarted, streamGate.Task, ct),
            OnFinish = async (_, _) =>
            {
                finishEntered.TrySetResult();
                await finishRelease.Task;
                throw new InvalidOperationException("dual-channel finish fault");
            },
        };
        var control = new ScriptedSignalPublisher();
        var module = new RecognitionModule(provider, control, NullLogger.Instance);

        await module.PrepareAsync(5, 1, CancellationToken.None);
        await readerStarted.Task.WaitAsync(TimeSpan.FromSeconds(2));

        Task<RecognitionOutcome> finishTask = module.FinishAsync(5, "sess-dual", TimeSpan.FromMilliseconds(200), CancellationToken.None);
        await finishEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        // Fault the stream reader while FinishAsync already owns the terminal operation.
        // The reader must NOT await finishTask (which would self-deadlock when Finish joins the reader).
        streamGate.SetResult();
        finishRelease.SetResult();

        RecognitionOutcome outcome = await finishTask.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.Equal(RecognitionOutcomeKind.Failed, outcome.Kind);
        Assert.False(outcome.AlreadyPublished);
        Assert.Empty(control.Failed);
    }

    [Fact]
    public async Task MidUtteranceStreamFault_ClaimsTerminalOnceAndMarksOutcomeAlreadyPublished()
    {
        var readerStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var faultGate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var failedPublished = new TaskCompletionSource<RecognitionOutcome>(TaskCreationOptions.RunContinuationsAsynchronously);
        var provider = new ScriptedStreamProvider
        {
            OnStart = () => Task.FromResult("sess-mid-fault"),
            OnReadStream = (_, ct) => StreamFaultOnGateAsync(readerStarted, faultGate.Task, ct),
        };
        var control = new ScriptedSignalPublisher { OnFailed = outcome => failedPublished.TrySetResult(outcome) };
        var module = new RecognitionModule(provider, control, NullLogger.Instance);

        await module.PrepareAsync(8, 1, CancellationToken.None);
        await readerStarted.Task.WaitAsync(TimeSpan.FromSeconds(2));

        faultGate.SetResult();
        RecognitionOutcome published = await failedPublished.Task.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.Equal(RecognitionOutcomeKind.Failed, published.Kind);
        Assert.True(published.AlreadyPublished);
        Assert.Equal("stream-failed", published.Failure.MessageKey);
        Assert.Equal(1, provider.CancelCount);
        Assert.Equal(0, provider.FinishCount);

        // Late FinishAsync receives the deduplicated AlreadyPublished outcome without re-invoking provider.
        RecognitionOutcome lateFinish = await module.FinishAsync(8, "sess-mid-fault", TimeSpan.FromMilliseconds(100), CancellationToken.None);
        Assert.Equal(published, lateFinish);
        Assert.True(lateFinish.AlreadyPublished);
        Assert.Equal(1, provider.CancelCount);
        Assert.Equal(0, provider.FinishCount);
    }

    [Fact]
    public async Task RejectedRecognitionSessionReady_NeverEmitsUserSpeakingEvenAfterAttach()
    {
        var firstItemYielded = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var provider = new ScriptedStreamProvider
        {
            OnStart = () => Task.FromResult("sess-rejected"),
            OnReadStream = (_, ct) => YieldThenWaitAsync(firstItemYielded, ct),
        };
        var previewSink = new RecordingPreviewSink { Allow = true };
        var control = new ScriptedSignalPublisher();
        RecognitionModule? module = null;
        control.OnStarted = async (turnId, operationId, sessionId) =>
        {
            // Simulate RecognitionHandler attaching the session before Kernel rejects RecognitionSessionReady.
            Assert.True(module!.TryAttachCaptureSession(turnId, sessionId, isValidationTurn: false, bootstrapAudio: [], out _, out _));
            await firstItemYielded.Task.WaitAsync(TimeSpan.FromSeconds(2));
            return false;
        };
        module = new RecognitionModule(provider, control, NullLogger.Instance, previewSink: previewSink);

        await module.PrepareAsync(11, 1, CancellationToken.None).WaitAsync(TimeSpan.FromSeconds(2));

        Assert.Empty(previewSink.Published);
        Assert.Equal(1, provider.CancelCount);
        Assert.Equal(0, provider.FinishCount);
    }

    [Fact]
    public async Task StreamJoinTimeoutAndLateSnapshot_NeverPublishesPreviewAfterFinish()
    {
        var firstPublished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseLateSnapshot = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var lateSnapshotConsumed = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var provider = new ScriptedStreamProvider
        {
            OnStart = () => Task.FromResult("sess-hung-stream"),
            OnReadStream = (_, _) => UncooperativeStreamWithLateItemAsync(releaseLateSnapshot.Task, lateSnapshotConsumed),
        };
        var previewSink = new RecordingPreviewSink
        {
            Allow = true,
            OnPublished = _ => firstPublished.TrySetResult(),
        };
        var control = new ScriptedSignalPublisher();
        var module = new RecognitionModule(provider, control, NullLogger.Instance, previewSink: previewSink)
        {
            CleanupTimeout = TimeSpan.FromMilliseconds(50),
        };

        await module.PrepareAsync(12, 1, CancellationToken.None);
        module.OpenPreview(12, "sess-hung-stream");
        await firstPublished.Task.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.Single(previewSink.Published);
        Assert.Equal("你好", previewSink.Published[0].Text);

        // FinishSessionAsync completes while the uncooperative provider stream ignores cancellation and times out join.
        RecognitionOutcome outcome = await module.FinishAsync(12, "sess-hung-stream", TimeSpan.FromMilliseconds(100), CancellationToken.None)
            .WaitAsync(TimeSpan.FromSeconds(2));
        Assert.Equal(RecognitionOutcomeKind.Completed, outcome.Kind);

        // A late snapshot emitted AFTER Finish completed must NEVER publish UserSpeaking (strict EO-20).
        releaseLateSnapshot.SetResult();
        await lateSnapshotConsumed.Task.WaitAsync(TimeSpan.FromSeconds(2));
        await Task.Delay(30);

        Assert.Single(previewSink.Published);
        Assert.Equal("你好", previewSink.Published[0].Text);
    }

    [Fact]
    public async Task PreviewPublishing_SanitizesDeduplicatesAndPreservesSnapshotFields()
    {
        var channel = Channel.CreateUnbounded<RecognitionTranscriptSnapshot>();
        var thirdPublished = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var provider = new ScriptedStreamProvider
        {
            OnStart = () => Task.FromResult("sess-dedup"),
            OnReadStream = (_, ct) => channel.Reader.ReadAllAsync(ct),
        };
        var previewSink = new RecordingPreviewSink
        {
            Allow = true,
            OnPublished = list =>
            {
                if (list.Count >= 3)
                    thirdPublished.TrySetResult();
            },
        };
        var module = new RecognitionModule(provider, new ScriptedSignalPublisher(), NullLogger.Instance, previewSink: previewSink);

        await module.PrepareAsync(15, 1, CancellationToken.None);
        module.OpenPreview(15, "sess-dedup");

        channel.Writer.TryWrite(new RecognitionTranscriptSnapshot("   ", null, null, "zh"));
        channel.Writer.TryWrite(new RecognitionTranscriptSnapshot("  你好 ", null, null, "zh"));
        channel.Writer.TryWrite(new RecognitionTranscriptSnapshot("你好", null, null, "zh"));
        channel.Writer.TryWrite(new RecognitionTranscriptSnapshot("你好", "你", "好", "zh"));
        channel.Writer.TryWrite(new RecognitionTranscriptSnapshot("你好", "你", "好", "zh"));
        channel.Writer.TryWrite(new RecognitionTranscriptSnapshot("你好世界", "你好", "世界", "zh"));
        channel.Writer.Complete();

        await thirdPublished.Task.WaitAsync(TimeSpan.FromSeconds(2));
        await module.FinishAsync(15, "sess-dedup", TimeSpan.FromMilliseconds(80), CancellationToken.None);

        Assert.Equal(3, previewSink.Published.Count);
        Assert.Equal(("你好", (string?)null, (string?)null, "zh"),
            (previewSink.Published[0].Text, previewSink.Published[0].CommittedText, previewSink.Published[0].UncommittedText, previewSink.Published[0].Language));
        Assert.Equal(("你好", "你", "好", "zh"),
            (previewSink.Published[1].Text, previewSink.Published[1].CommittedText, previewSink.Published[1].UncommittedText, previewSink.Published[1].Language));
        Assert.Equal(("你好世界", "你好", "世界", "zh"),
            (previewSink.Published[2].Text, previewSink.Published[2].CommittedText, previewSink.Published[2].UncommittedText, previewSink.Published[2].Language));
    }

    private static async IAsyncEnumerable<RecognitionTranscriptSnapshot> YieldThenWaitAsync(
        TaskCompletionSource yielded,
        [EnumeratorCancellation] CancellationToken ct)
    {
        yield return new RecognitionTranscriptSnapshot("你", null, null, "zh");
        yield return new RecognitionTranscriptSnapshot("你好", null, null, "zh");
        yielded.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, ct);
    }

    private static async IAsyncEnumerable<RecognitionTranscriptSnapshot> UncooperativeStreamWithLateItemAsync(
        Task releaseLateItem,
        TaskCompletionSource lateConsumed)
    {
        try
        {
            yield return new RecognitionTranscriptSnapshot("你好", null, null, "zh");
            // Deliberately ignore CancellationToken to test join-timeout safety.
            await releaseLateItem;
            yield return new RecognitionTranscriptSnapshot("你好世界", null, null, "zh");
        }
        finally
        {
            lateConsumed.TrySetResult();
        }
    }

    private static async IAsyncEnumerable<RecognitionTranscriptSnapshot> StreamThrowingAfterCancelAsync(
        TaskCompletionSource entered,
        TaskCompletionSource exited,
        bool throwObjectDisposed,
        [EnumeratorCancellation] CancellationToken ct)
    {
        entered.TrySetResult();
        try
        {
            await Task.Delay(Timeout.InfiniteTimeSpan, ct);
        }
        catch (OperationCanceledException) when (throwObjectDisposed)
        {
            exited.TrySetResult();
            throw new ObjectDisposedException("linked-cts");
        }
        catch (OperationCanceledException)
        {
            exited.TrySetResult();
            throw;
        }
        yield break;
    }

    private static async IAsyncEnumerable<RecognitionTranscriptSnapshot> StreamFaultOnGateAsync(
        TaskCompletionSource started,
        Task gate,
        [EnumeratorCancellation] CancellationToken ct)
    {
        started.TrySetResult();
        await gate.WaitAsync(ct);
        throw new IOException("injected-stream-fault");
#pragma warning disable CS0162
        yield break;
#pragma warning restore CS0162
    }

    private static RecognitionSession GetSessionForTurn(RecognitionModule module, long turnId)
    {
        object turns = typeof(RecognitionModule)
            .GetField("_turns", System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!
            .GetValue(module)!;
        object turn = turns.GetType().GetProperty("Item")!.GetValue(turns, [turnId])!;
        return (RecognitionSession)turn.GetType().GetProperty("Session")!.GetValue(turn)!;
    }

    private static int CountPrivateCollection(object owner, string fieldName)
    {
        object value = owner.GetType().GetField(fieldName, System.Reflection.BindingFlags.Instance | System.Reflection.BindingFlags.NonPublic)!.GetValue(owner)!;
        return (int)value.GetType().GetProperty("Count")!.GetValue(value)!;
    }

    private sealed class ScriptedStreamProvider : IRecognitionProviderAdapter
    {
        public int FinishCount { get; private set; }
        public int CancelCount { get; private set; }
        public Func<Task<string>>? OnStart { get; set; }
        public Func<string, CancellationToken, IAsyncEnumerable<RecognitionTranscriptSnapshot>>? OnReadStream { get; set; }
        public Func<string, CancellationToken, Task<RecognitionTranscriptSnapshot?>>? OnFinish { get; set; }

        public Task<string> StartSessionAsync(CancellationToken cancellationToken) => OnStart is not null ? OnStart() : Task.FromResult("sess-default");

        public void FeedAudio(string sessionId, ReadOnlySpan<float> audio) { }

        public IAsyncEnumerable<RecognitionTranscriptSnapshot> ReadStreamResultsAsync(string sessionId, CancellationToken cancellationToken)
            => OnReadStream?.Invoke(sessionId, cancellationToken) ?? EmptyAsync();

        public Task<RecognitionTranscriptSnapshot?> FinishSessionAsync(string sessionId, CancellationToken cancellationToken)
        {
            FinishCount++;
            return OnFinish is not null
                ? OnFinish(sessionId, cancellationToken)
                : Task.FromResult<RecognitionTranscriptSnapshot?>(new RecognitionTranscriptSnapshot("ok", null, null, string.Empty));
        }

        public Task CancelSessionAsync(string sessionId, CancellationToken cancellationToken)
        {
            CancelCount++;
            return Task.CompletedTask;
        }

        private static async IAsyncEnumerable<RecognitionTranscriptSnapshot> EmptyAsync()
        {
            await Task.CompletedTask;
            yield break;
        }
    }

    private sealed class ScriptedSignalPublisher : IRecognitionSignalPublisher
    {
        public List<RecognitionOutcome> Failed { get; } = [];
        public Func<long, long, string, ValueTask<bool>>? OnStarted { get; set; }
        public Action<RecognitionOutcome>? OnFailed { get; set; }

        public ValueTask<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string sessionId, CancellationToken cancellationToken)
            => OnStarted?.Invoke(turnId, operationId, sessionId) ?? ValueTask.FromResult(true);

        public ValueTask PublishRecognitionFailedAsync(RecognitionOutcome outcome, CancellationToken cancellationToken)
        {
            Failed.Add(outcome);
            OnFailed?.Invoke(outcome);
            return ValueTask.CompletedTask;
        }
    }

    private sealed class RecordingPreviewSink : IRecognitionPreviewSink
    {
        private readonly object _lock = new();
        private readonly List<UserSpeakingEventArgs> _published = [];

        public bool Allow { get; set; }

        public Action<IReadOnlyList<UserSpeakingEventArgs>>? OnPublished { get; set; }

        public IReadOnlyList<UserSpeakingEventArgs> Published
        {
            get { lock (_lock) return _published.ToArray(); }
        }

        public bool AllowsPublish(long turnId) => Allow;

        public void Publish(UserSpeakingEventArgs args)
        {
            IReadOnlyList<UserSpeakingEventArgs> snapshot;
            lock (_lock)
            {
                _published.Add(args);
                snapshot = _published.ToArray();
            }

            OnPublished?.Invoke(snapshot);
        }
    }
}
