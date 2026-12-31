using System.Collections.Concurrent;
using VoiceBox.Assistant.CoreDomain.Context;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class TrackingRuntimeTaskTracker : IRuntimeTaskTracker
{
    private readonly ConcurrentQueue<Task> _tasks = new();

    public bool ThrowOnTrack { get; set; }

    public void Track(Task task, string operationName, long? ownerTurnId = null)
    {
        _tasks.Enqueue(task);
        if (ThrowOnTrack)
            throw new InvalidOperationException("simulated task tracker fault");
    }

    public async Task DrainAllAsync(TimeSpan timeout)
    {
        var pending = new List<Task>();
        while (_tasks.TryDequeue(out Task? t))
            pending.Add(t);
        if (pending.Count > 0)
            await Task.WhenAll(pending).WaitAsync(timeout).ConfigureAwait(false);
    }
}
