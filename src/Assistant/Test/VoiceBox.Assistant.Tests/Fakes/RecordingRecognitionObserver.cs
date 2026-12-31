using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Recognition.Contracts;
using VoiceBox.Assistant.Capabilities.Recognition.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingRecognitionObserver : IRecognitionObserver
{
    private readonly Lock _sync = new();
    private readonly List<RecognitionOutcome> _failures = [];
    private readonly List<string> _orderedEvents = [];
    private readonly Dictionary<long, float[]> _snapshots = [];
    private TaskCompletionSource<RecognitionOutcome>? _failureWaiter;

    public Action<long, string>? OnStarted { get; set; }

    public bool ThrowOnFailurePublish { get; set; }

    public int FailureCount { get { lock (_sync) return _failures.Count; } }

    public IReadOnlyList<string> OrderedEvents { get { lock (_sync) return [.. _orderedEvents]; } }

    public float[]? GetSnapshot(long turnId)
    {
        lock (_sync)
            return _snapshots.TryGetValue(turnId, out float[]? data) ? data : null;
    }

    public void RecordSpoke(string text)
    {
        lock (_sync)
            _orderedEvents.Add($"Spoke:{text}");
    }

    public Task<RecognitionOutcome> WaitForFailureAsync(TimeSpan timeout)
    {
        Task<RecognitionOutcome> task;
        lock (_sync)
        {
            if (_failures.Count > 0)
                return Task.FromResult(_failures[0]);
            _failureWaiter ??= new TaskCompletionSource<RecognitionOutcome>(TaskCreationOptions.RunContinuationsAsynchronously);
            task = _failureWaiter.Task;
        }

        return task.WaitAsync(timeout);
    }

    public Task<bool> PublishRecognitionStartedAsync(long turnId, long operationId, string providerSessionId, CancellationToken cancellationToken)
    {
        OnStarted?.Invoke(turnId, providerSessionId);
        return Task.FromResult(true);
    }

    public Task PublishRecognitionFailedAsync(RecognitionOutcome outcome, CancellationToken cancellationToken)
    {
        if (ThrowOnFailurePublish)
            throw new InvalidOperationException("Simulated publish recognition failed error.");

        TaskCompletionSource<RecognitionOutcome>? waiter;
        lock (_sync)
        {
            _failures.Add(outcome);
            waiter = _failureWaiter;
            _failureWaiter = null;
        }

        waiter?.TrySetResult(outcome);
        return Task.CompletedTask;
    }

    public void OnAudioSnapshotCaptured(long turnId, ReadOnlyMemory<float> samples)
    {
        lock (_sync)
            _snapshots[turnId] = samples.ToArray();
    }

    public bool TryResolvePreviewSpeaker(long turnId, out AssistantUserIdentity speaker)
    {
        speaker = AssistantUserIdentity.Default;
        return true;
    }

    public void PublishUserSpeaking(long turnId, UserSpeakingEventArgs args)
    {
        lock (_sync)
            _orderedEvents.Add($"Speaking:{turnId}:{args.Text}");
    }
}
