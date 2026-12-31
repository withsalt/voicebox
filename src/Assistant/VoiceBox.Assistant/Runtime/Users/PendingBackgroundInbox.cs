using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Runtime.Users;

/// <summary>单用户有界暂存后台消息双端队列（FIFO 入队 + 队首重试回塞 + 单飞排空互斥）。</summary>
internal sealed class PendingBackgroundInbox
{
    private readonly Lock _sync = new();
    private readonly LinkedList<ConversationBackgroundMessage> _items = [];
    private readonly int _capacity;
    private int _drainActive;

    public PendingBackgroundInbox(int capacity)
    {
        _capacity = Math.Max(1, capacity);
    }

    public bool HasPending
    {
        get { lock (_sync) return _items.Count > 0; }
    }

    public int Count
    {
        get { lock (_sync) return _items.Count; }
    }

    public bool IsDrainActive => Volatile.Read(ref _drainActive) != 0;

    public void Enqueue(ConversationBackgroundMessage message)
    {
        ArgumentNullException.ThrowIfNull(message);
        lock (_sync)
        {
            while (_items.Count >= _capacity)
                _items.RemoveFirst();
            _items.AddLast(message);
        }
    }

    public void RequeueFront(ConversationBackgroundMessage message)
    {
        ArgumentNullException.ThrowIfNull(message);
        lock (_sync)
        {
            while (_items.Count >= _capacity)
                _items.RemoveLast();
            _items.AddFirst(message);
        }
    }

    public bool TryDequeue(out ConversationBackgroundMessage? message)
    {
        lock (_sync)
        {
            if (_items.First is null)
            {
                message = null;
                return false;
            }

            message = _items.First.Value;
            _items.RemoveFirst();
            return true;
        }
    }

    public void Clear()
    {
        lock (_sync)
            _items.Clear();
    }

    public bool TryStartDrain() => Interlocked.CompareExchange(ref _drainActive, 1, 0) == 0;

    public void EndDrain() => Interlocked.Exchange(ref _drainActive, 0);
}
