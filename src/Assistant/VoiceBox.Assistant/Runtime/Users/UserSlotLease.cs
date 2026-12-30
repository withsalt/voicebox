using VoiceBox.Assistant.Modules.Response.Adapters;

namespace VoiceBox.Assistant.Runtime.Users;

/// <summary>
/// Scoped active-use lease over a warm user slot's <see cref="ConversationResponseAdapter"/>.
/// While held, LRU/idle eviction will not stop or dispose the underlying session.
/// </summary>
internal struct UserSlotLease : IDisposable
{
    private readonly Action? _release;
    private bool _released;

    internal UserSlotLease(ConversationResponseAdapter adapter, Action release)
    {
        Adapter = adapter ?? throw new ArgumentNullException(nameof(adapter));
        _release = release ?? throw new ArgumentNullException(nameof(release));
    }

    public ConversationResponseAdapter Adapter { get; }

    public void Dispose()
    {
        if (_released)
            return;
        _released = true;
        _release?.Invoke();
    }
}
