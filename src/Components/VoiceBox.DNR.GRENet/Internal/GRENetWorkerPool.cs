using System.Runtime.InteropServices;

namespace VoiceBox.DNR.GRENet.Internal;

/// <summary>
/// Lightweight, zero-allocation fork-join worker pool dedicated to a single GRE-Net runner instance.
/// Workers spin briefly while a frame is actively executing (sub-microsecond fork-join latency)
/// and park on kernel wait handles between frames so idle CPU usage stays at zero.
/// Uses explicit cache-line isolation between read-mostly dispatch state and worker-written completion counters,
/// and 32-bit <see cref="Volatile.Read"/> polling to avoid bus-locked cache-line bouncing across cores.
/// </summary>
internal sealed class GRENetWorkerPool : IDisposable
{
    private const int ParkedStride = 16; // 64 bytes per worker to avoid false sharing

    [StructLayout(LayoutKind.Explicit, Size = 192)]
    private struct PaddedSyncState
    {
        // Cache line 1 (offset 64): written only by the main thread, read-shared by all workers.
        [FieldOffset(64)]
        public int DispatchState; // (generation << 8) | active

        [FieldOffset(68)]
        public int FrameActive;

        [FieldOffset(72)]
        public int Disposed;

        // Cache line 2 (offset 128): atomically decremented by workers on task completion.
        [FieldOffset(128)]
        public int Remaining;
    }

    private readonly Thread[] _workers;
    private readonly AutoResetEvent[] _wakeEvents;
    private readonly int[] _parked;
    private readonly int _workerCount;
    private PaddedSyncState _sync;
    private Action<int, int>? _dispatchAction;
    private int _generation;
    private Exception? _workerException;

    public GRENetWorkerPool(int threads)
    {
        Threads = Math.Clamp(threads, 1, 255);
        _workerCount = Threads - 1;
        _workers = new Thread[_workerCount];
        _wakeEvents = new AutoResetEvent[_workerCount];
        _parked = new int[_workerCount * ParkedStride];
        try
        {
            for (int i = 0; i < _workerCount; i++)
            {
                int workerIndex = i;
                _wakeEvents[i] = new AutoResetEvent(false);
                var thread = new Thread(() => WorkerLoop(workerIndex))
                {
                    IsBackground = true,
                    Name = $"VoiceBox.GRENet.Worker.{i}",
                };
                thread.Start();
                _workers[i] = thread;
            }
        }
        catch
        {
            Dispose();
            throw;
        }
    }

    public int Threads { get; }

    public void BeginFrame()
    {
        if (_workerCount == 0)
        {
            return;
        }

        Volatile.Write(ref _sync.FrameActive, 1);
        // Full fence pairs with worker Dekker publish of _parked[i] = 1 so no wakeup can be lost.
        Interlocked.MemoryBarrier();
        for (int i = 0; i < _workerCount; i++)
        {
            if (Volatile.Read(ref _parked[i * ParkedStride]) != 0)
            {
                _wakeEvents[i].Set();
            }
        }
    }

    public void EndFrame()
    {
        if (_workerCount == 0)
        {
            return;
        }

        Volatile.Write(ref _sync.FrameActive, 0);
    }

    /// <summary>
    /// Executes a pre-allocated delegate <paramref name="body"/> across up to
    /// <paramref name="maxConcurrency"/> threads (including the calling thread).
    /// Callers pass cached instance delegates and store per-call parameters in fields to avoid allocations.
    /// </summary>
    public void Execute(int maxConcurrency, Action<int, int> body)
    {
        int active = Math.Min(Threads, maxConcurrency);
        if (active <= 1)
        {
            body(0, 1);
            return;
        }

        if (Volatile.Read(ref _sync.FrameActive) == 0)
        {
            BeginFrame();
        }

        _dispatchAction = body;
        _workerException = null;
        Volatile.Write(ref _sync.Remaining, active - 1);
        int nextGen = unchecked(++_generation) & 0x00FFFFFF;
        if (nextGen == 0)
        {
            nextGen = 1;
            _generation = 1;
        }

        // Atomically publish (generation, active) with release fence after writing _dispatchAction and Remaining.
        int nextState = (nextGen << 8) | active;
        Interlocked.Exchange(ref _sync.DispatchState, nextState);

        Exception? mainException = null;
        try
        {
            body(0, active);
        }
        catch (Exception ex)
        {
            mainException = ex;
        }

        int spin = 0;
        while (Volatile.Read(ref _sync.Remaining) > 0)
        {
            if (spin < 128)
            {
                Thread.SpinWait(1);
                spin++;
            }
            else
            {
                Thread.Yield();
            }
        }

        _dispatchAction = null;
        if (mainException is not null)
        {
            throw mainException;
        }

        Exception? workerEx = _workerException;
        if (workerEx is not null)
        {
            throw new AggregateException("GRE-Net worker thread failed.", workerEx);
        }
    }

    private void WorkerLoop(int workerIndex)
    {
        int threadId = workerIndex + 1;
        int parkedIdx = workerIndex * ParkedStride;
        int seenGen = 0;
        AutoResetEvent wake = _wakeEvents[workerIndex];

        while (Volatile.Read(ref _sync.Disposed) == 0)
        {
            int state = Volatile.Read(ref _sync.DispatchState);
            int gen = state >>> 8;
            if (Volatile.Read(ref _sync.FrameActive) == 0 && gen == seenGen)
            {
                Volatile.Write(ref _parked[parkedIdx], 1);
                Interlocked.MemoryBarrier();
                state = Volatile.Read(ref _sync.DispatchState);
                gen = state >>> 8;
                if (Volatile.Read(ref _sync.FrameActive) == 0 && gen == seenGen && Volatile.Read(ref _sync.Disposed) == 0)
                {
                    wake.WaitOne();
                }

                Volatile.Write(ref _parked[parkedIdx], 0);
                if (Volatile.Read(ref _sync.Disposed) != 0)
                {
                    break;
                }
            }

            int spinCount = 0;
            while (true)
            {
                state = Volatile.Read(ref _sync.DispatchState);
                gen = state >>> 8;
                if (gen != seenGen)
                {
                    break;
                }

                if (Volatile.Read(ref _sync.Disposed) != 0)
                {
                    return;
                }

                if (Volatile.Read(ref _sync.FrameActive) == 0)
                {
                    break;
                }

                if (spinCount < 128)
                {
                    Thread.SpinWait(1);
                    spinCount++;
                }
                else
                {
                    Thread.Yield();
                }
            }

            if (gen == seenGen)
            {
                continue;
            }

            seenGen = gen;
            int active = state & 0xFF;
            if (threadId < active)
            {
                try
                {
                    _dispatchAction!(threadId, active);
                }
                catch (Exception ex)
                {
                    Interlocked.CompareExchange(ref _workerException, ex, null);
                }
                finally
                {
                    Interlocked.Decrement(ref _sync.Remaining);
                }
            }
        }
    }

    public void Dispose()
    {
        if (Interlocked.Exchange(ref _sync.Disposed, 1) != 0)
        {
            return;
        }

        Volatile.Write(ref _sync.FrameActive, 0);
        Interlocked.MemoryBarrier();
        for (int i = 0; i < _workerCount; i++)
        {
            _wakeEvents[i]?.Set();
        }

        for (int i = 0; i < _workerCount; i++)
        {
            _workers[i]?.Join();
            _wakeEvents[i]?.Dispose();
        }
    }
}
