using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Evidence;

/// <summary>
/// Normalized embedding cache keyed by <c>(streamEpoch, start, end, mode)</c>. Embeddings are
/// extracted once per key and scored lazily on read so live competitor updates and embedding fusion
/// never re-run the model.
/// </summary>
internal sealed class SpeakerEvidenceCache
{
    private readonly object _lock = new();
    private readonly Dictionary<WindowKey, SpeakerWindowEvidence> _entries = new();
    private readonly HashSet<WindowKey> _inFlight = new();
    private readonly List<WindowKey> _trimScratch = [];
    private TaskCompletionSource<bool>? _updateSignal;
    private TaskCompletionSource<bool>? _audioSignal;
    private long _audioWaitEpoch;
    private long _audioWaitTargetEnd = long.MaxValue;
    private int _hasAudioWaiter;
    private long _minCachedStart = long.MaxValue;
    private long _minCachedEpoch;
    private long _clearGeneration;
    private bool _singleEpoch = true;

    public long ClearGeneration => Volatile.Read(ref _clearGeneration);

    public bool TryGet(long streamEpoch, long start, long end, out SpeakerWindowEvidence evidence, SpeakerInferenceMode mode = SpeakerInferenceMode.RawWindow)
    {
        lock (_lock)
            return _entries.TryGetValue(new WindowKey(streamEpoch, start, end, mode), out evidence!);
    }

    /// <summary>Looks up a contiguous sequence of raw hop-aligned windows under one lock acquisition.</summary>
    public void LookupRawWindows(
        long streamEpoch,
        long earliestStart,
        int hopSamples,
        int windowSamples,
        Span<SpeakerWindowEvidence?> results,
        SpeakerInferenceMode mode = SpeakerInferenceMode.RawWindow)
    {
        if (results.IsEmpty)
            return;

        lock (_lock)
        {
            if (_entries.Count == 0)
            {
                results.Clear();
                return;
            }

            for (int i = 0; i < results.Length; i++)
            {
                long start = checked(earliestStart + (long)i * hopSamples);
                long end = checked(start + windowSamples);
                var key = new WindowKey(streamEpoch, start, end, mode);
                results[i] = _entries.TryGetValue(key, out SpeakerWindowEvidence? found) ? found : null;
            }
        }
    }

    public bool IsInFlight(long streamEpoch, long start, long end, SpeakerInferenceMode mode = SpeakerInferenceMode.RawWindow)
    {
        lock (_lock)
            return _inFlight.Contains(new WindowKey(streamEpoch, start, end, mode));
    }

    /// <summary>Reserves a window or compacted segment for inference. False when cached or already in flight.</summary>
    public bool TryReserve(long streamEpoch, long start, long end, SpeakerInferenceMode mode = SpeakerInferenceMode.RawWindow)
    {
        lock (_lock)
        {
            var key = new WindowKey(streamEpoch, start, end, mode);
            if (_entries.ContainsKey(key) || _inFlight.Contains(key))
                return false;
            _inFlight.Add(key);
            return true;
        }
    }

    public void Release(long streamEpoch, long start, long end, bool notify = true, SpeakerInferenceMode mode = SpeakerInferenceMode.RawWindow)
    {
        lock (_lock)
        {
            _inFlight.Remove(new WindowKey(streamEpoch, start, end, mode));
            if (notify)
                PulseLocked();
        }
    }

    public void Release(
        long streamEpoch,
        long start,
        long end,
        long expectedClearGeneration,
        bool notify = true,
        SpeakerInferenceMode mode = SpeakerInferenceMode.RawWindow)
    {
        lock (_lock)
        {
            if (_clearGeneration != expectedClearGeneration)
                return;
            _inFlight.Remove(new WindowKey(streamEpoch, start, end, mode));
            if (notify)
                PulseLocked();
        }
    }

    public void Store(SpeakerWindowEvidence evidence)
    {
        ArgumentNullException.ThrowIfNull(evidence);
        lock (_lock)
            StoreLocked(evidence);
    }

    public bool TryStore(SpeakerWindowEvidence evidence, long expectedClearGeneration)
    {
        ArgumentNullException.ThrowIfNull(evidence);
        lock (_lock)
        {
            if (_clearGeneration != expectedClearGeneration)
                return false;
            StoreLocked(evidence);
            return true;
        }
    }

    private void StoreLocked(SpeakerWindowEvidence evidence)
    {
        var key = new WindowKey(evidence.StreamEpoch, evidence.StartSample, evidence.EndSampleExclusive, evidence.Mode);
        bool wasEmpty = _entries.Count == 0;
        _entries[key] = evidence;
        if (wasEmpty)
        {
            _singleEpoch = true;
            _minCachedEpoch = evidence.StreamEpoch;
            _minCachedStart = evidence.StartSample;
        }
        else if (_singleEpoch && evidence.StreamEpoch == _minCachedEpoch)
        {
            if (evidence.StartSample < _minCachedStart)
                _minCachedStart = evidence.StartSample;
        }
        else
        {
            _singleEpoch = false;
        }
        _inFlight.Remove(key);
        PulseLocked();
    }

    /// <summary>Drops entries no longer covered by the ring or belonging to another stream.</summary>
    public void Trim(long streamEpoch, long retainedStart)
    {
        lock (_lock)
        {
            if (_entries.Count == 0)
                return;
            if (_singleEpoch && _minCachedEpoch == streamEpoch && _minCachedStart >= retainedStart)
                return;

            _trimScratch.Clear();
            long nextMinStart = long.MaxValue;
            foreach (WindowKey key in _entries.Keys)
            {
                if (key.StreamEpoch != streamEpoch || key.Start < retainedStart)
                    _trimScratch.Add(key);
                else if (key.Start < nextMinStart)
                    nextMinStart = key.Start;
            }

            for (int i = 0; i < _trimScratch.Count; i++)
                _entries.Remove(_trimScratch[i]);
            _trimScratch.Clear();

            _singleEpoch = true;
            _minCachedEpoch = _entries.Count > 0 ? streamEpoch : 0;
            _minCachedStart = nextMinStart;
        }
    }

    public void Clear()
    {
        lock (_lock)
        {
            Volatile.Write(ref _clearGeneration, checked(_clearGeneration + 1));
            _entries.Clear();
            _inFlight.Clear();
            _singleEpoch = true;
            _minCachedEpoch = 0;
            _minCachedStart = long.MaxValue;
            PulseLocked();
            PulseAudioWaiterLocked();
        }
    }

    public int Count
    {
        get { lock (_lock) return _entries.Count; }
    }

    /// <summary>Task completed on the next cache change; captured atomically with a read.</summary>
    public Task UpdateSignal
    {
        get
        {
            lock (_lock)
            {
                TaskCompletionSource<bool>? signal = _updateSignal;
                if (signal is null)
                {
                    signal = NewSignal();
                    Volatile.Write(ref _updateSignal, signal);
                }
                return signal.Task;
            }
        }
    }

    /// <summary>
    /// Registers a threshold-gated audio waiter that only wakes when timeline capture reaches
    /// <paramref name="targetEndSample"/> (or switches stream epoch / clears), preventing 100 Hz
    /// spurious wakeups while waiting for worker inference.
    /// </summary>
    public Task WaitForAudioTarget(long streamEpoch, long targetEndSample)
    {
        lock (_lock)
        {
            TaskCompletionSource<bool>? signal = _audioSignal;
            if (signal is null)
            {
                signal = NewSignal();
                Volatile.Write(ref _audioSignal, signal);
                _audioWaitEpoch = streamEpoch;
                _audioWaitTargetEnd = targetEndSample;
            }
            else if (streamEpoch != _audioWaitEpoch || targetEndSample < _audioWaitTargetEnd)
            {
                _audioWaitEpoch = streamEpoch;
                _audioWaitTargetEnd = targetEndSample;
            }

            Volatile.Write(ref _hasAudioWaiter, 1);
            return signal.Task;
        }
    }

    public void NotifyAudioProgress(long streamEpoch, long endSampleExclusive)
    {
        if (Volatile.Read(ref _hasAudioWaiter) == 0)
            return;

        lock (_lock)
        {
            if (_audioSignal is null)
                return;
            if (streamEpoch != _audioWaitEpoch || endSampleExclusive >= _audioWaitTargetEnd)
                PulseAudioWaiterLocked();
        }
    }

    public void NotifyAudioAvailable() => Pulse();

    public void Pulse()
    {
        Interlocked.MemoryBarrier();
        if (Volatile.Read(ref _updateSignal) is null)
            return;

        lock (_lock)
            PulseLocked();
    }

    private void PulseLocked()
    {
        TaskCompletionSource<bool>? previous = _updateSignal;
        if (previous is null)
            return;
        Volatile.Write(ref _updateSignal, null);
        previous.TrySetResult(true);
    }

    private void PulseAudioWaiterLocked()
    {
        TaskCompletionSource<bool>? previous = _audioSignal;
        Volatile.Write(ref _hasAudioWaiter, 0);
        if (previous is null)
            return;
        Volatile.Write(ref _audioSignal, null);
        _audioWaitEpoch = 0;
        _audioWaitTargetEnd = long.MaxValue;
        previous.TrySetResult(true);
    }

    private static TaskCompletionSource<bool> NewSignal() => new(TaskCreationOptions.RunContinuationsAsynchronously);

    private readonly record struct WindowKey(long StreamEpoch, long Start, long End, SpeakerInferenceMode Mode);
}
