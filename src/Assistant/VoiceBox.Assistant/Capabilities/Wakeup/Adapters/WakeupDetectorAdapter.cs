using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Capabilities.Wakeup.Adapters;

/// <summary>
/// 唤醒检测服务适配器。独立维护单次原子读写的无锁 <c>_gateState</c>（<c>(epoch &lt;&lt; 1) | active</c>），
/// 在 <c>_stateLock</c> 下记录生命周期意图并在锁外经 <c>_providerGate</c> 串行化底层调用，避免同步唤醒回调引发锁序反转死锁。
/// </summary>
internal sealed class WakeupDetectorAdapter : IDisposable
{
    private readonly IWakeupService _wakeup;
    private readonly Lock _stateLock = new();
    private readonly Lock _providerGate = new();

    private long _transitionVersion;
    private volatile bool _requestedActive;
    private bool _providerRunning;
    private long _startedProviderEpoch;
    private volatile bool _disposed;
    private long _gateState;

    public WakeupDetectorAdapter(IWakeupService wakeup) => _wakeup = wakeup ?? throw new ArgumentNullException(nameof(wakeup));

    public long StartedEpoch => Volatile.Read(ref _startedProviderEpoch);

    public void Subscribe(EventHandler<WakeupEventArgs> handler) => _wakeup.WakeupDetected += handler;

    public void Unsubscribe(EventHandler<WakeupEventArgs> handler) => _wakeup.WakeupDetected -= handler;

    /// <summary>无锁更新门控代次与激活位，供 <c>WakeupSessionGate._lock</c> 内安全调用。</summary>
    public void SetGateState(long epoch, bool active) => Volatile.Write(ref _gateState, (epoch << 1) | (active ? 1L : 0L));

    public void StartIfCurrent(long epoch) => RunTransition(epoch, active: true, requireGateState: true, stopBeforeStartIfRunning: false);

    public void EnsureStartedFreshIfCurrent(long epoch) => RunTransition(epoch, active: true, requireGateState: true, stopBeforeStartIfRunning: true);

    public void StopIfCurrent(long epoch, bool requireGateState) => RunTransition(epoch, active: false, requireGateState, stopBeforeStartIfRunning: false);

    public void FeedIfActive(ReadOnlySpan<float> audio, long? expectedEpoch = null)
    {
        if (_disposed || !_requestedActive || !MatchesActiveGate(Volatile.Read(ref _gateState), expectedEpoch))
            return;
        if (expectedEpoch is long fastEpoch && Volatile.Read(ref _startedProviderEpoch) != fastEpoch)
            return;

        // 单锁串行化非线程安全原生 KWS FeedAudio/Start/Stop（稳态无额外 _stateLock，全链路 2 锁/帧）。
        lock (_providerGate)
        {
            if (_disposed
                || !_requestedActive
                || !_providerRunning
                || !MatchesActiveGate(Volatile.Read(ref _gateState), expectedEpoch)
                || (expectedEpoch is long epoch && Volatile.Read(ref _startedProviderEpoch) != epoch))
            {
                return;
            }

            _wakeup.FeedAudio(audio);
        }
    }

    public void RestartIfCurrent(long epoch)
    {
        long version;
        lock (_stateLock)
        {
            if (_disposed || !MatchesGate(Volatile.Read(ref _gateState), epoch, expectedActive: true))
                return;

            _requestedActive = true;
            version = ++_transitionVersion;
        }

        lock (_providerGate)
        {
            if (!IsCurrentTransition(version, epoch, active: true, requireGateState: true))
                return;

            Volatile.Write(ref _startedProviderEpoch, 0);
            _wakeup.Stop();
            _providerRunning = false;

            if (IsCurrentTransition(version, epoch, active: true, requireGateState: true))
            {
                _wakeup.Start();
                _providerRunning = true;
                Volatile.Write(ref _startedProviderEpoch, epoch);
            }
        }
    }

    public void Dispose()
    {
        Volatile.Write(ref _gateState, 0);
        Volatile.Write(ref _startedProviderEpoch, 0);
        lock (_stateLock)
        {
            if (_disposed)
                return;

            _disposed = true;
            _requestedActive = false;
            ++_transitionVersion;
        }

        lock (_providerGate)
        {
            Volatile.Write(ref _startedProviderEpoch, 0);
            if (_providerRunning)
            {
                _wakeup.Stop();
                _providerRunning = false;
            }
        }
    }

    private void RunTransition(long epoch, bool active, bool requireGateState, bool stopBeforeStartIfRunning)
    {
        long version;
        lock (_stateLock)
        {
            if (_disposed || !MatchesGate(Volatile.Read(ref _gateState), epoch, requireGateState))
                return;

            _requestedActive = active;
            version = ++_transitionVersion;
        }

        lock (_providerGate)
        {
            if (!IsCurrentTransition(version, epoch, active, requireGateState))
                return;

            if (active)
            {
                if (stopBeforeStartIfRunning && _providerRunning)
                {
                    Volatile.Write(ref _startedProviderEpoch, 0);
                    _wakeup.Stop();
                    _providerRunning = false;
                    if (!IsCurrentTransition(version, epoch, active, requireGateState))
                        return;
                }

                _wakeup.Start();
                _providerRunning = true;
                Volatile.Write(ref _startedProviderEpoch, epoch);
            }
            else
            {
                Volatile.Write(ref _startedProviderEpoch, 0);
                _wakeup.Stop();
                _providerRunning = false;
            }
        }
    }

    private bool IsCurrentTransition(long version, long epoch, bool active, bool requireGateState)
    {
        lock (_stateLock)
        {
            return !_disposed
                && _transitionVersion == version
                && _requestedActive == active
                && MatchesGate(Volatile.Read(ref _gateState), epoch, requireGateState);
        }
    }

    private static bool MatchesGate(long gateState, long expectedEpoch, bool expectedActive)
        => ((gateState & 1L) != 0) == expectedActive && (gateState >> 1) == expectedEpoch;

    private static bool MatchesActiveGate(long gateState, long? expectedEpoch)
        => (gateState & 1L) != 0 && (expectedEpoch is not long epoch || (gateState >> 1) == epoch);
}
