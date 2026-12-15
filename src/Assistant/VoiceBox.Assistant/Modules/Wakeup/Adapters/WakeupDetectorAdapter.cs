using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Modules.Wakeup.Adapters;

/// <summary>
/// Wake detector service adapter. Owns its own gate-active latch (decoupled from
/// <c>WakeupSessionGate._lock</c> to prevent lock-order inversion), records lifecycle intent under
/// <see cref="_stateLock"/>, and serializes provider calls outside that lock via <see cref="_providerGate"/>.
/// </summary>
internal sealed class WakeupDetectorAdapter
{
    private readonly IWakeupService _wakeup;
    private readonly object _stateLock = new();
    private readonly SemaphoreSlim _providerGate = new(1, 1);

    private long _transitionVersion;
    private bool _requestedActive;
    private bool _providerRunning;
    private bool _disposed;
    private long _gateState;
    private int _providerThreadId;

    public WakeupDetectorAdapter(IWakeupService wakeup) => _wakeup = wakeup ?? throw new ArgumentNullException(nameof(wakeup));

    private bool IsGateActive => (Volatile.Read(ref _gateState) & 1L) != 0;

    private long GateEpoch => Volatile.Read(ref _gateState) >> 1;

    public void Subscribe(EventHandler<WakeupEventArgs> handler) => _wakeup.OnWakeup += handler;

    public void Unsubscribe(EventHandler<WakeupEventArgs> handler) => _wakeup.OnWakeup -= handler;

    /// <summary>Updates the lock-free gate epoch and active latch without acquiring <see cref="_stateLock"/>.</summary>
    public void SetGateState(long epoch, bool active) => Volatile.Write(ref _gateState, (epoch << 1) | (active ? 1L : 0L));

    public void StartIfCurrent(long epoch) => RunTransition(epoch, active: true, requireGateState: true, stopBeforeStartIfRunning: false);

    public void EnsureStartedFreshIfCurrent(long epoch) => RunTransition(epoch, active: true, requireGateState: true, stopBeforeStartIfRunning: true);

    public void StopIfCurrent(long epoch, bool requireGateState) => RunTransition(epoch, active: false, requireGateState, stopBeforeStartIfRunning: false);

    public void FeedIfActive(ReadOnlySpan<float> audio)
    {
        bool enteredGate = EnterProviderGate();
        try
        {
            lock (_stateLock)
            {
                if (_disposed || !_requestedActive || !IsGateActive)
                    return;
            }

            _wakeup.FeedAudio(audio);
        }
        finally
        {
            ExitProviderGate(enteredGate);
        }
    }

    public void RestartIfCurrent(long epoch)
    {
        long version;
        lock (_stateLock)
        {
            if (_disposed || !IsGateActive || GateEpoch != epoch)
                return;

            _requestedActive = true;
            version = ++_transitionVersion;
        }

        bool enteredGate = EnterProviderGate();
        try
        {
            if (!IsCurrentTransition(version, epoch, active: true, requireGateState: true))
                return;

            _wakeup.Stop();
            _providerRunning = false;

            if (IsCurrentTransition(version, epoch, active: true, requireGateState: true))
            {
                _wakeup.Start();
                _providerRunning = true;
            }
        }
        finally
        {
            ExitProviderGate(enteredGate);
        }
    }

    public void Dispose()
    {
        Volatile.Write(ref _gateState, 0);
        lock (_stateLock)
        {
            if (_disposed)
                return;

            _disposed = true;
            _requestedActive = false;
            ++_transitionVersion;
        }

        bool enteredGate = EnterProviderGate();
        ExitProviderGate(enteredGate);
    }

    private void RunTransition(long epoch, bool active, bool requireGateState, bool stopBeforeStartIfRunning)
    {
        long version;
        lock (_stateLock)
        {
            if (_disposed || IsGateActive != requireGateState || GateEpoch != epoch)
                return;

            _requestedActive = active;
            version = ++_transitionVersion;
        }

        bool enteredGate = EnterProviderGate();
        try
        {
            if (!IsCurrentTransition(version, epoch, active, requireGateState))
                return;

            if (active)
            {
                if (stopBeforeStartIfRunning && _providerRunning)
                {
                    _wakeup.Stop();
                    _providerRunning = false;
                    if (!IsCurrentTransition(version, epoch, active, requireGateState))
                        return;
                }

                _wakeup.Start();
                _providerRunning = true;
            }
            else
            {
                _wakeup.Stop();
                _providerRunning = false;
            }
        }
        finally
        {
            ExitProviderGate(enteredGate);
        }
    }

    private bool IsCurrentTransition(long version, long epoch, bool active, bool requireGateState)
    {
        lock (_stateLock)
            return !_disposed && _transitionVersion == version && _requestedActive == active && IsGateActive == requireGateState && GateEpoch == epoch;
    }

    private bool EnterProviderGate()
    {
        if (Volatile.Read(ref _providerThreadId) == Environment.CurrentManagedThreadId)
            return false;

        _providerGate.Wait();
        Volatile.Write(ref _providerThreadId, Environment.CurrentManagedThreadId);
        return true;
    }

    private void ExitProviderGate(bool enteredGate)
    {
        if (!enteredGate)
            return;

        Volatile.Write(ref _providerThreadId, 0);
        _providerGate.Release();
    }
}
