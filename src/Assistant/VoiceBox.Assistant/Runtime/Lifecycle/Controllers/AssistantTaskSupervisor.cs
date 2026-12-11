using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Runtime.Contracts;

namespace VoiceBox.Assistant.Runtime.Lifecycle.Controllers;

/// <summary>
/// Supervises every fire-and-forget runtime task so shutdown can await a named, owned,
/// fault-observed set instead of racing background continuations.
/// </summary>
internal sealed class AssistantTaskSupervisor : IRuntimeTaskTracker
{
    private readonly object _lock = new();
    private readonly Dictionary<Task, TaskRegistration> _tasks = new();
    private readonly ILogger _logger;

    public AssistantTaskSupervisor(ILogger logger) => _logger = logger ?? throw new ArgumentNullException(nameof(logger));

    public int ActiveTaskCount
    {
        get
        {
            lock (_lock)
                return _tasks.Count;
        }
    }

    public Task Track(Task task, string taskName, long? ownerTurnId, bool awaitOnStop = true)
    {
        ArgumentNullException.ThrowIfNull(task);
        ArgumentException.ThrowIfNullOrWhiteSpace(taskName);

        var registration = new TaskRegistration(taskName, ownerTurnId);
        if (awaitOnStop)
        {
            bool added;
            lock (_lock)
                added = _tasks.TryAdd(task, registration);

            if (!added)
                return task;

            _ = task.ContinueWith(
                static (completed, state) => ((AssistantTaskSupervisor)state!).Untrack(completed),
                this,
                CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }
        else
        {
            _ = task.ContinueWith(
                completed =>
                {
                    if (!completed.IsFaulted)
                        return;

                    _logger.LogWarning(
                        completed.Exception?.Flatten(),
                        "VoiceAssistant background task {TaskName} for turn {OwnerTurnId} faulted.",
                        taskName,
                        ownerTurnId);
                },
                CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
        }

        return task;
    }

    public void Schedule(string taskName, long ownerTurnId, Func<Task> work) => Track(Task.Run(work), taskName, ownerTurnId);

    void IRuntimeTaskTracker.Track(Task task, string taskName, long? ownerTurnId) => _ = Track(task, taskName, ownerTurnId);

    public async Task WaitForCompletionAsync()
    {
        while (true)
        {
            Task[] tasks = SnapshotPending();
            if (tasks.Length == 0)
                return;

            try
            {
                await Task.WhenAll(tasks).ConfigureAwait(false);
            }
            catch (OperationCanceledException)
            {
            }
            catch (Exception)
            {
                // Each fault is observed and logged by Untrack.
            }
        }
    }

    private Task[] SnapshotPending()
    {
        List<Task>? pending = null;
        lock (_lock)
        {
            if (_tasks.Count == 0)
                return [];

            foreach (Task task in _tasks.Keys)
            {
                if (!task.IsCompleted)
                    (pending ??= new List<Task>(_tasks.Count)).Add(task);
            }
        }

        return pending is null ? [] : [.. pending];
    }

    private void Untrack(Task task)
    {
        AggregateException? exception = task.IsFaulted ? task.Exception?.Flatten() : null;
        TaskRegistration registration;
        lock (_lock)
        {
            if (!_tasks.Remove(task, out registration))
                return;
        }

        if (exception is not null)
        {
            _logger.LogWarning(
                exception,
                "VoiceAssistant background task {TaskName} for turn {OwnerTurnId} faulted.",
                registration.Name,
                registration.OwnerTurnId);
        }
    }

    private readonly record struct TaskRegistration(string Name, long? OwnerTurnId);
}
