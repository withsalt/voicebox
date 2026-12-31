namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>
/// 回合取消令牌的幂等引用计数租约：持有期间确保所属 <see cref="TurnContext"/> 底层
/// <see cref="CancellationTokenSource"/> 绝不被提前释放，杜绝并发链接时的 <see cref="ObjectDisposedException"/>。
/// </summary>
internal sealed class TurnTokenLease : IDisposable
{
    public static TurnTokenLease Canceled { get; } = new(owner: null, new CancellationToken(canceled: true));

    private readonly TurnContext? _owner;
    private int _disposed;

    internal TurnTokenLease(TurnContext? owner, CancellationToken token)
    {
        _owner = owner;
        Token = token;
    }

    public CancellationToken Token { get; }

    public void Dispose()
    {
        if (_owner is null || Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        _owner.ReleaseTokenLease();
    }
}
