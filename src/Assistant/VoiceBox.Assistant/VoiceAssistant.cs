using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Composition.Wiring;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Events;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Users;

namespace VoiceBox.Assistant;

/// <summary>
/// 完全本地化的语音对话助手门面。把 Mic -&gt; VAD -&gt; ASR -&gt; LLM -&gt; TTS -&gt; 播放串成单一权威状态机。
/// 所有公开状态与唤醒模式直接读取权威 <see cref="StateStore.Current"/>，零投影拼补；单实例仅允许 <see cref="StartAsync"/> 一次。
/// </summary>
public sealed class VoiceAssistant : IDisposable, IAsyncDisposable
{
    private readonly RuntimeLifecycleManager _lifecycle;
    private readonly AssistantEventDispatcher _events;
    private readonly StateStore _stateStore;
    private readonly PlaybackCoordinator _playback;
    private readonly UserSlotRegistry _userSlots;

    internal VoiceAssistant(VoiceAssistantBuildContext context)
    {
        ArgumentNullException.ThrowIfNull(context);
        VoiceAssistantRuntimeServices services = AssistantAssembler.Create(context, this);
        _lifecycle = services.Lifecycle;
        _events = services.Events;
        _stateStore = services.StateStore;
        _playback = services.Playback;
        _userSlots = services.UserSlots;
    }

    /// <summary>Create a typed, one-shot assistant composition builder.</summary>
    public static VoiceAssistantBuilder CreateBuilder() => new();

    public AssistantState State => _stateStore.Current.PublicState;

    public AssistantWakeMode WakeMode => _stateStore.Current.PublicWakeMode;

    /// <summary>当前活跃或焦点用户的只读身份；停机后或开启声纹且无人焦点时为 null。</summary>
    public AssistantUserIdentity? ActiveUser => _userSlots.ActiveUser;

    /// <summary>本次运行加载的全部静态用户槽档案（未开声纹为默认用户槽；开启声纹为全部已启用注册声纹用户）。</summary>
    public IReadOnlyList<AssistantUserProfile> RegisteredUsers => _userSlots.RegisteredUsers;

    /// <summary>
    /// Enqueues text for speech using the assistant's global TTS configuration. The returned
    /// handle's completion task finishes after the request has been fully played or cancelled.
    /// Queue placement affects only requests that are waiting and never interrupts current playback.
    /// </summary>
    public ValueTask<SpeechPlaybackHandle> EnqueueSpeechAsync(
        string text,
        SpeechQueuePosition queuePosition = SpeechQueuePosition.Tail,
        CancellationToken cancellationToken = default)
    {
        _lifecycle.ThrowIfDisposed();
        return _playback.EnqueueSpeechAsync(text, queuePosition, cancellationToken);
    }

    /// <summary>
    /// Stops only the speech request currently playing. Pending requests remain queued and
    /// playback continues with the next request. Does nothing when no request is active.
    /// </summary>
    public void StopCurrentSpeech()
    {
        _lifecycle.ThrowIfDisposed();
        _playback.StopCurrentSpeech();
    }

    public event EventHandler<AssistantStateChangedEventArgs>? StateChanged
    {
        add => _events.StateChanged += value;
        remove => _events.StateChanged -= value;
    }

    public event EventHandler<AssistantWakeModeChangedEventArgs>? WakeModeChanged
    {
        add => _events.WakeModeChanged += value;
        remove => _events.WakeModeChanged -= value;
    }

    public event EventHandler<AssistantWakeupDetectedEventArgs>? WakeupDetected
    {
        add => _events.WakeupDetected += value;
        remove => _events.WakeupDetected -= value;
    }

    /// <summary>
    /// Emits cumulative, revisable streaming recognition snapshots while the user is speaking.
    /// When online speaker verification is active, snapshots are buffered until speaker
    /// identification succeeds and discarded if rejected. Never triggers state transitions; the
    /// final confirmed utterance is delivered by <see cref="UserSpoke"/>.
    /// </summary>
    public event EventHandler<UserSpeakingEventArgs>? UserSpeaking
    {
        add => _events.UserSpeaking += value;
        remove => _events.UserSpeaking -= value;
    }

    public event EventHandler<UserSpokeEventArgs>? UserSpoke
    {
        add => _events.UserSpoke += value;
        remove => _events.UserSpoke -= value;
    }

    public event EventHandler<BargeInStateChangedEventArgs>? BargeInStateChanged
    {
        add => _events.BargeInStateChanged += value;
        remove => _events.BargeInStateChanged -= value;
    }

    public event EventHandler<AssistantFaultedEventArgs>? Faulted
    {
        add => _events.Faulted += value;
        remove => _events.Faulted -= value;
    }

    public event EventHandler<ResponseTextDeltaEventArgs>? ResponseTextDelta
    {
        add => _events.ResponseTextDelta += value;
        remove => _events.ResponseTextDelta -= value;
    }

    public event EventHandler<ResponseGeneratedEventArgs>? ResponseGenerated
    {
        add => _events.ResponseGenerated += value;
        remove => _events.ResponseGenerated -= value;
    }

    public event EventHandler<ResponsePlayedEventArgs>? ResponsePlayed
    {
        add => _events.ResponsePlayed += value;
        remove => _events.ResponsePlayed -= value;
    }

    /// <summary>当前活跃/焦点用户槽发生切换时发布（严格先于新用户本轮的 UserSpeaking / UserSpoke / ResponseTextDelta）。</summary>
    public event EventHandler<ActiveUserChangedEventArgs>? ActiveUserChanged
    {
        add => _events.ActiveUserChanged += value;
        remove => _events.ActiveUserChanged -= value;
    }

    /// <summary>声纹认证拒识（未知说话人、相近声线冲突、回声主导等）时发布的脱敏事件。</summary>
    public event EventHandler<SpeakerRejectedEventArgs>? SpeakerRejected
    {
        add => _events.SpeakerRejected += value;
        remove => _events.SpeakerRejected -= value;
    }

    public Task StartAsync(CancellationToken cancellationToken = default) => _lifecycle.StartAsync(cancellationToken);

    public Task StopAsync(CancellationToken cancellationToken = default) => _lifecycle.StopAsync(cancellationToken);

    public void Dispose() => _lifecycle.Dispose();

    public ValueTask DisposeAsync() => _lifecycle.DisposeAsync();
}
