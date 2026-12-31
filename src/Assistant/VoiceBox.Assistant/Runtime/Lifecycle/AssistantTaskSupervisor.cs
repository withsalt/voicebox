using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.CoreDomain.Context;

namespace VoiceBox.Assistant.Runtime.Lifecycle;

/// <summary>
/// 托管运行期所有后台异步任务，维护停机关闭栅栏（<c>_closed</c>）：
/// 进入停机后拒绝新任务入册并强制观测其异常，杜绝停机后游离任务逃逸（修复 BUG-20）。
/// </summary>
internal sealed class AssistantTaskSupervisor : IRuntimeTaskTracker
{
    private readonly Lock _sync = new();
    private readonly Dictionary<Task, TaskRegistration> _tasks = [];
    private readonly ILogger _logger;
    private bool _closed;

    public AssistantTaskSupervisor(ILogger logger)
    {
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public bool IsClosed
    {
        get { lock (_sync) return _closed; }
    }

    public int PendingCount
    {
        get { lock (_sync) return _tasks.Count; }
    }

    public bool TryTrack(Task task, string taskName, long? ownerTurnId = null, bool awaitOnStop = true)
    {
        ArgumentNullException.ThrowIfNull(task);
        ArgumentException.ThrowIfNullOrWhiteSpace(taskName);
        if (task.IsCompletedSuccessfully)
            return !IsClosed;

        var registration = new TaskRegistration(taskName, ownerTurnId);
        if (awaitOnStop)
        {
            bool accepted;
            bool closed;
            lock (_sync)
            {
                closed = _closed;
                accepted = !closed && _tasks.TryAdd(task, registration);
            }

            if (closed)
            {
                _logger.LogDebug("Task supervisor closed; observing late background task {TaskName} without registering.", taskName);
                ObserveFaultOnly(task, taskName, ownerTurnId);
                return false;
            }

            if (!accepted)
                return true;

            _ = task.ContinueWith(
                static (completed, state) => ((AssistantTaskSupervisor)state!).Untrack(completed),
                this,
                CancellationToken.None,
                TaskContinuationOptions.ExecuteSynchronously,
                TaskScheduler.Default);
            return true;
        }

        ObserveFaultOnly(task, taskName, ownerTurnId);
        return true;
    }

    public Task Track(Task task, string taskName, long? ownerTurnId = null, bool awaitOnStop = true)
    {
        _ = TryTrack(task, taskName, ownerTurnId, awaitOnStop);
        return task;
    }

    void IRuntimeTaskTracker.Track(Task task, string taskName, long? ownerTurnId) => _ = TryTrack(task, taskName, ownerTurnId, awaitOnStop: true);

    /// <summary>原子封闭任务入册栅栏并等待此前全部已注册任务完成（修复 BUG-20）。</summary>
    public async Task CloseAndWaitForCompletionAsync()
    {
        lock (_sync)
            _closed = true;

        await WaitForCompletionAsync().ConfigureAwait(false);
    }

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
                // Individual task faults are observed and logged by Untrack.
            }
        }
    }

    private void ObserveFaultOnly(Task task, string taskName, long? ownerTurnId)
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

    private Task[] SnapshotPending()
    {
        List<Task>? pending = null;
        lock (_sync)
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
        lock (_sync)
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
