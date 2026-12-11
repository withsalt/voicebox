using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control;

namespace VoiceBox.Assistant.Runtime.Control.Queues;

/// <summary>
/// A bounded side queue that carries the payload of a data-plane observation next to its
/// correlated control signal.
/// </summary>
internal sealed class CorrelatedObservationQueue<T>
{
    private readonly BoundedMpscQueue<Entry> _entries;
    private readonly ControlMailbox _mailbox;
    private readonly string _component;
    private readonly string _overflowCode;
    private readonly string _mismatchCode;
    private readonly string _mismatchMessageKey;

    public CorrelatedObservationQueue(
        ControlMailbox mailbox,
        int capacity,
        string component,
        string overflowCode,
        string mismatchCode,
        string mismatchMessageKey)
    {
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _entries = new BoundedMpscQueue<Entry>(capacity);
        _component = component ?? throw new ArgumentNullException(nameof(component));
        _overflowCode = overflowCode ?? throw new ArgumentNullException(nameof(overflowCode));
        _mismatchCode = mismatchCode ?? throw new ArgumentNullException(nameof(mismatchCode));
        _mismatchMessageKey = mismatchMessageKey ?? throw new ArgumentNullException(nameof(mismatchMessageKey));
    }

    public bool TryWrite(long operationId, T payload, string overflowMessageKey)
    {
        if (_entries.TryWrite(new Entry(operationId, payload)))
            return true;

        Terminate(_overflowCode, "capacity", overflowMessageKey);
        return false;
    }

    public bool TryTake(long operationId, out T payload)
    {
        if (_entries.TryRead(out Entry entry) && entry.OperationId == operationId)
        {
            payload = entry.Payload;
            return true;
        }

        payload = default!;
        Terminate(_mismatchCode, "ordering", _mismatchMessageKey);
        return false;
    }

    private void Terminate(string code, string category, string messageKey)
        => _mailbox.TryTerminate(new AssistantFailure(code, category, _component, messageKey));

    private readonly record struct Entry(long OperationId, T Payload);
}
