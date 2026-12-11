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
    private bool _disposed;
    private int _gateActive;
    private int _providerThreadId;

    public WakeupDetectorAdapter(IWakeupService wakeup)
        => _wakeup = wakeup ?? throw new ArgumentNullException(nameof(wakeup));

    private bool IsGateActive => Volatile.Read(ref _gateActive) != 0;

    public void Subscribe(EventHandler<WakeupEventArgs> handler) => _wakeup.OnWakeup += handler;

    public void Unsubscribe(EventHandler<WakeupEventArgs> handler) => _wakeup.OnWakeup -= handler;

    /// <summary>Updates the lock-free gate-active latch without acquiring <see cref="_stateLock"/>.</summary>
    public void SetGateActive(bool active) => Volatile.Write(ref _gateActive, active ? 1 : 0);

    public void StartIfActive() => RunTransition(active: true, requireGateState: true);

    public void StopIfInactive() => RunTransition(active: false, requireGateState: false);

    public void StopIfActive() => RunTransition(active: false, requireGateState: true);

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

    public void RestartIfActive()
    {
        long version;
        lock (_stateLock)
        {
            if (_disposed || !IsGateActive)
                return;

            _requestedActive = true;
            version = ++_transitionVersion;
        }

        bool enteredGate = EnterProviderGate();
        try
        {
            if (!IsCurrentTransition(version, active: true, requireGateState: true))
                return;

            _wakeup.Stop();

            if (IsCurrentTransition(version, active: true, requireGateState: true))
                _wakeup.Start();
        }
        finally
        {
            ExitProviderGate(enteredGate);
        }
    }

    public void Dispose()
    {
        Volatile.Write(ref _gateActive, 0);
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
        _providerGate.Dispose();
    }

    private void RunTransition(bool active, bool requireGateState)
    {
        long version;
        lock (_stateLock)
        {
            if (_disposed || IsGateActive != requireGateState)
                return;

            _requestedActive = active;
            version = ++_transitionVersion;
        }

        bool enteredGate = EnterProviderGate();
        try
        {
            if (!IsCurrentTransition(version, active, requireGateState))
                return;

            if (active)
                _wakeup.Start();
            else
                _wakeup.Stop();
        }
        finally
        {
            ExitProviderGate(enteredGate);
        }
    }

    private bool IsCurrentTransition(long version, bool active, bool requireGateState)
    {
        lock (_stateLock)
            return !_disposed && _transitionVersion == version && _requestedActive == active && IsGateActive == requireGateState;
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
