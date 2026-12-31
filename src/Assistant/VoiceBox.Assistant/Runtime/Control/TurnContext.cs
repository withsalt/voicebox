using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 单回合生命周期上下文（第三层上下文）：每回合由 <see cref="TurnCoordinator"/> 创建并独占活跃引用，随回合生灭。
/// 封装回合号、唯一回合 <see cref="CancellationTokenSource"/>（自动联动停机令牌，单点取消 ASR/LLM/TTS）、
/// 回合元数据（触发类型、是否播放期打断、唤醒随访）与演进产物（活跃用户、录制音频、响应操作号）。
/// 绝不向下透传给任何 <c>Capabilities/*</c> 模块，向下仅传递窄参数 <c>(TurnId, CancellationToken)</c>。
/// </summary>
internal sealed class TurnContext : IDisposable
{
    private readonly Lock _sync = new();
    private readonly CancellationTokenSource _cts;
    private readonly CancellationToken _token;
    private string? _activeUserId;
    private long _responseOperationId;
    private ReadOnlyMemory<float> _recognitionAudio;
    private int _leaseCount;
    private int _activeCancelCalls;
    private bool _retired;
    private bool _ctsDisposed;

    public TurnContext(
        long turnId,
        CancellationToken stoppingToken,
        string? activeUserId = null,
        ConversationTurnTriggerKind triggerKind = ConversationTurnTriggerKind.Normal,
        bool isPlaybackBargeIn = false,
        WakeupFollowUp? wakeupFollowUp = null,
        long responseOperationId = 0)
    {
        if (turnId <= 0)
            throw new ArgumentOutOfRangeException(nameof(turnId));
        if (responseOperationId < 0)
            throw new ArgumentOutOfRangeException(nameof(responseOperationId));

        TurnId = turnId;
        TriggerKind = triggerKind;
        IsPlaybackBargeIn = isPlaybackBargeIn;
        WakeupFollowUp = wakeupFollowUp;
        _activeUserId = activeUserId;
        _responseOperationId = responseOperationId;
        _cts = stoppingToken.CanBeCanceled ? CancellationTokenSource.CreateLinkedTokenSource(stoppingToken) : new CancellationTokenSource();
        _token = _cts.Token;
    }

    public long TurnId { get; }

    public ConversationTurnTriggerKind TriggerKind { get; }

    public bool IsPlaybackBargeIn { get; }

    public WakeupFollowUp? WakeupFollowUp { get; }

    public string? ActiveUserId
    {
        get { lock (_sync) return _activeUserId; }
    }

    public long ResponseOperationId
    {
        get { lock (_sync) return _responseOperationId; }
    }

    public bool IsRetired
    {
        get { lock (_sync) return _retired; }
    }

    public bool IsCancellationRequested => _token.IsCancellationRequested;

    public void SetActiveUser(string? userId)
    {
        lock (_sync)
        {
            if (!_retired)
                _activeUserId = userId;
        }
    }

    public bool TrySetResponseOperation(long operationId)
    {
        if (operationId <= 0)
            return false;

        lock (_sync)
        {
            if (_retired || _responseOperationId != 0)
                return false;

            _responseOperationId = operationId;
            return true;
        }
    }

    public bool MatchesResponseOperation(long operationId, bool allowUnattached = false)
    {
        lock (_sync)
        {
            if (_retired)
                return false;
            if (operationId <= 0)
                return allowUnattached && _responseOperationId == 0;

            return _responseOperationId == operationId;
        }
    }

    public void StoreRecognitionAudio(ReadOnlyMemory<float> audio)
    {
        lock (_sync)
        {
            if (!_retired)
                _recognitionAudio = audio;
        }
    }

    public ReadOnlyMemory<float> TakeRecognitionAudio()
    {
        lock (_sync)
        {
            ReadOnlyMemory<float> audio = _recognitionAudio;
            _recognitionAudio = default;
            return audio;
        }
    }

    /// <summary>
    /// 签发回合令牌租约。若回合已退役或底层 CTS 已释放，返回预取消租约；否则在租约释放前保证底层 CTS 存活。
    /// </summary>
    public TurnTokenLease AcquireTokenLease()
    {
        lock (_sync)
        {
            if (_retired || _ctsDisposed)
                return TurnTokenLease.Canceled;

            _leaseCount++;
            return new TurnTokenLease(this, _token);
        }
    }

    /// <summary>幂等取消本回合唯一 CTS（同步取消 ASR、LLM 与 TTS，异常受保护且与 Dispose 互斥）。</summary>
    public void Cancel()
    {
        lock (_sync)
        {
            if (_ctsDisposed)
                return;

            _activeCancelCalls++;
        }

        try
        {
            CancelSafely(_cts);
        }
        finally
        {
            FinishCancel();
        }
    }

    /// <summary>
    /// 幂等退役本回合：标记退役，按需取消回合 CTS，并在所有 <see cref="TurnTokenLease"/> 归还且无在途取消后释放 CTS（零连接注册泄露）。
    /// </summary>
    public void Retire(bool cancel)
    {
        bool shouldCancel = false;
        bool shouldDispose = false;
        lock (_sync)
        {
            _retired = true;
            _recognitionAudio = default;
            if (cancel && !_ctsDisposed)
            {
                _activeCancelCalls++;
                shouldCancel = true;
            }
            else if (!_ctsDisposed && _leaseCount == 0 && _activeCancelCalls == 0)
            {
                _ctsDisposed = true;
                shouldDispose = true;
            }
        }

        if (shouldCancel)
        {
            try
            {
                CancelSafely(_cts);
            }
            finally
            {
                FinishCancel();
            }
        }
        else if (shouldDispose)
        {
            _cts.Dispose();
        }
    }

    public void Dispose() => Retire(cancel: true);

    internal void ReleaseTokenLease()
    {
        bool shouldDispose = false;
        lock (_sync)
        {
            if (_leaseCount > 0)
                _leaseCount--;

            if (_retired && !_ctsDisposed && _leaseCount == 0 && _activeCancelCalls == 0)
            {
                _ctsDisposed = true;
                shouldDispose = true;
            }
        }

        if (shouldDispose)
            _cts.Dispose();
    }

    private void FinishCancel()
    {
        bool shouldDispose = false;
        lock (_sync)
        {
            if (_activeCancelCalls > 0)
                _activeCancelCalls--;

            if (_retired && !_ctsDisposed && _leaseCount == 0 && _activeCancelCalls == 0)
            {
                _ctsDisposed = true;
                shouldDispose = true;
            }
        }

        if (shouldDispose)
            _cts.Dispose();
    }

    private static void CancelSafely(CancellationTokenSource cts)
    {
        try { cts.Cancel(throwOnFirstException: false); }
        catch (ObjectDisposedException) { }
        catch (AggregateException) { }
    }
}
