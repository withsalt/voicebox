using System.Runtime.CompilerServices;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AsrService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ControlledAsrService : IStreamingAsrService
{
    private readonly Lock _lock = new();
    private readonly Dictionary<string, List<float[]>> _fedBySession = new(StringComparer.Ordinal);
    private readonly Dictionary<string, TaskCompletionSource<bool>> _cancelWaiters = new(StringComparer.Ordinal);
    private readonly Dictionary<string, (int TargetSamples, TaskCompletionSource Waiter)> _sampleWaiters = new(StringComparer.Ordinal);
    private readonly HashSet<string> _cancelledSessions = new(StringComparer.Ordinal);
    private int _nextSession;
    private int _cancelCount;

    public string FinishText { get; set; } = "识别成功";

    public string? ThrowOnReadStreamForSession { get; set; }

    public string? ThrowOnFeedForSession { get; set; }

    public string? ThrowOnFinishForSession { get; set; }

    public Func<Exception>? FinishExceptionFactory { get; set; }

    public Action<string>? OnFeedAudio { get; set; }

    public TaskCompletionSource? FinishEntered { get; set; }

    public TaskCompletionSource? AllowFinish { get; set; }

    public int StartCount => Volatile.Read(ref _nextSession);

    public int CancelCount => Volatile.Read(ref _cancelCount);

    public Task<SessionInfo> StartSessionAsync(CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        string id = $"session-{Interlocked.Increment(ref _nextSession)}";
        return Task.FromResult(new SessionInfo(id));
    }

    public void FeedAudio(ReadOnlySpan<float> samples, string sessionId)
    {
        if (StringComparer.Ordinal.Equals(sessionId, ThrowOnFeedForSession))
            throw new InvalidOperationException("Simulated audio feed failure.");

        OnFeedAudio?.Invoke(sessionId);

        TaskCompletionSource? sampleWaiterToComplete = null;
        lock (_lock)
        {
            if (!_fedBySession.TryGetValue(sessionId, out List<float[]>? list))
            {
                list = [];
                _fedBySession[sessionId] = list;
            }

            list.Add(samples.ToArray());
            if (_sampleWaiters.TryGetValue(sessionId, out (int TargetSamples, TaskCompletionSource Waiter) waiter))
            {
                int total = 0;
                for (int i = 0; i < list.Count; i++)
                    total += list[i].Length;
                if (total >= waiter.TargetSamples)
                {
                    sampleWaiterToComplete = waiter.Waiter;
                    _sampleWaiters.Remove(sessionId);
                }
            }
        }

        sampleWaiterToComplete?.TrySetResult();
    }

    public async IAsyncEnumerable<AsrResult> StreamResultsAsync(string sessionId, [EnumeratorCancellation] CancellationToken ct = default)
    {
        if (StringComparer.Ordinal.Equals(sessionId, ThrowOnReadStreamForSession))
            throw new InvalidOperationException("Simulated ASR stream failure.");

        await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
        yield break;
    }

    public async Task<AsrResult?> FinishSessionAsync(string sessionId, CancellationToken ct = default)
    {
        ct.ThrowIfCancellationRequested();
        FinishEntered?.TrySetResult();
        if (AllowFinish is { } gate)
            await gate.Task.WaitAsync(ct).ConfigureAwait(false);

        if (StringComparer.Ordinal.Equals(sessionId, ThrowOnFinishForSession))
            throw FinishExceptionFactory?.Invoke() ?? new InvalidOperationException("Simulated ASR finish failure.");

        return new AsrResult { Text = FinishText };
    }

    public Task CancelSessionAsync(string sessionId, CancellationToken ct = default)
    {
        Interlocked.Increment(ref _cancelCount);
        TaskCompletionSource<bool>? waiter = null;
        lock (_lock)
        {
            _cancelledSessions.Add(sessionId);
            _cancelWaiters.Remove(sessionId, out waiter);
        }

        waiter?.TrySetResult(true);
        return Task.CompletedTask;
    }

    public Task<AsrResult> RecognizeAsync(ReadOnlySpan<float> audio, CancellationToken ct = default)
        => Task.FromResult(new AsrResult { Text = FinishText });

    public IReadOnlyList<float[]> GetFedAudio(string sessionId)
    {
        lock (_lock)
            return _fedBySession.TryGetValue(sessionId, out List<float[]>? list) ? [.. list] : [];
    }

    public float[] GetAllSamples(string sessionId)
    {
        IReadOnlyList<float[]> chunks = GetFedAudio(sessionId);
        int total = 0;
        for (int i = 0; i < chunks.Count; i++)
            total += chunks[i].Length;
        var result = new float[total];
        int offset = 0;
        for (int i = 0; i < chunks.Count; i++)
        {
            chunks[i].CopyTo(result, offset);
            offset += chunks[i].Length;
        }

        return result;
    }

    public Task WaitForSamplesAsync(string sessionId, int targetSamples, TimeSpan timeout)
    {
        TaskCompletionSource waiter;
        lock (_lock)
        {
            if (_fedBySession.TryGetValue(sessionId, out List<float[]>? list))
            {
                int total = 0;
                for (int i = 0; i < list.Count; i++)
                    total += list[i].Length;
                if (total >= targetSamples)
                    return Task.CompletedTask;
            }

            waiter = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            _sampleWaiters[sessionId] = (targetSamples, waiter);
        }

        return waiter.Task.WaitAsync(timeout);
    }

    public Task WaitForCancelAsync(string sessionId, TimeSpan timeout)
    {
        TaskCompletionSource<bool> waiter;
        lock (_lock)
        {
            if (_cancelledSessions.Contains(sessionId))
                return Task.CompletedTask;

            if (!_cancelWaiters.TryGetValue(sessionId, out waiter!))
            {
                waiter = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
                _cancelWaiters[sessionId] = waiter;
            }
        }

        return waiter.Task.WaitAsync(timeout);
    }

    public void Dispose() { }
}
