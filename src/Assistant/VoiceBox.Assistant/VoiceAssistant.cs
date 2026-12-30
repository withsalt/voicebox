using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Composition.Builder;
using VoiceBox.Assistant.Composition.Wiring;
using VoiceBox.Assistant.Composition.Wiring.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Models;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Runtime.Users;

namespace VoiceBox.Assistant
{
    /// <summary>
    /// 完全本地化的语音对话助手。把 Mic → VAD → ASR → LLM → TTS → 播放 串成一条状态机。
    /// 支持多用户声纹隔离：未开启声纹认证时使用默认用户槽；开启声纹认证时为每个已认证注册用户分配独立用户槽与会话上下文。
    /// 可选支持 barge-in: 在 AEC/DNR 音频链路下, TTS 播放期间仍可监听用户输入并打断当前回复。
    /// 单实例只能 <see cref="StartAsync"/> 一次, 之后通过事件订阅观察对话过程。
    /// </summary>
    public sealed class VoiceAssistant : IDisposable, IAsyncDisposable
    {
        private readonly AssistantLifecycle _lifecycle;
        private readonly AssistantEventPublisher _events;
        private readonly ITurnStateView _turnState;
        private readonly SpeechBoundaryIngress _speechIngress;
        private readonly WakeupSessionGate? _wakeup;
        private readonly SpeechPlaybackCoordinator _speechPlayback;
        private readonly UserSlotManager _userSlots;

        internal VoiceAssistant(VoiceAssistantBuildContext context)
        {
            ArgumentNullException.ThrowIfNull(context);
            VoiceAssistantCompositionServices services = AssistantRuntimeFactory.Create(context, this);
            _lifecycle = services.Lifecycle;
            _events = services.Events;
            _turnState = services.TurnState;
            _speechIngress = services.SpeechBoundary;
            _wakeup = services.Wakeup;
            _speechPlayback = services.SpeechPlayback;
            _userSlots = services.UserSlots;
        }

        /// <summary>Create a typed, immutable assistant composition.</summary>
        public static VoiceAssistantBuilder CreateBuilder() => new();

        public AssistantState State
            => _lifecycle.State is AssistantRuntimeLifecycleState.Stopped or AssistantRuntimeLifecycleState.Disposed
                ? AssistantState.Stopped
                : _turnState.ConversationState == AssistantState.Idle && _speechIngress.HasPendingListeningProjection
                    ? AssistantState.Listening
                    : _turnState.ConversationState;

        public AssistantWakeMode WakeMode => _wakeup?.Mode ?? AssistantWakeMode.Disabled;

        /// <summary>当前活跃或焦点用户的只读身份；开启声纹且处于待唤醒无人焦点状态时为 null。</summary>
        public AssistantSpeakerInfo? ActiveUser => _userSlots.ActiveUser;

        /// <summary>本次运行加载的全部静态用户槽档案（未开声纹为默认用户槽；开启声纹为全部已启用注册声纹用户）。</summary>
        public IReadOnlyList<AssistantUserProfile> RegisteredUsers => _userSlots.RegisteredUsers;

        /// <summary>
        /// Enqueues text for speech using the assistant's global TTS configuration. The returned
        /// completion task finishes after the request has been fully played or cancelled. Queue
        /// placement affects only requests that are waiting and never interrupts current playback.
        /// </summary>
        public ValueTask<SpeechEnqueueResult> EnqueueSpeechAsync(
            string text,
            SpeechPlaybackQueuePosition queuePosition = SpeechPlaybackQueuePosition.Tail,
            CancellationToken cancellationToken = default)
        {
            _lifecycle.ThrowIfDisposed();
            return _speechPlayback.EnqueueSpeechAsync(text, queuePosition, cancellationToken);
        }

        /// <summary>
        /// Stops only the speech request currently playing. Pending requests remain queued and
        /// playback continues with the next request. Does nothing when no request is active.
        /// </summary>
        public void StopCurrentSpeechPlayback()
        {
            _lifecycle.ThrowIfDisposed();
            _speechPlayback.StopCurrentSpeechPlayback();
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

        public event EventHandler<BargeInValidationEventArgs>? BargeInValidation
        {
            add => _events.BargeInValidation += value;
            remove => _events.BargeInValidation -= value;
        }

        public event EventHandler<AssistantFaultedEventArgs>? Faulted
        {
            add => _events.Faulted += value;
            remove => _events.Faulted -= value;
        }

        public event EventHandler<AssistantTextEventArgs>? AssistantText
        {
            add => _events.AssistantText += value;
            remove => _events.AssistantText -= value;
        }

        public event EventHandler<AssistantResponseGeneratedEventArgs>? AssistantResponseGenerated
        {
            add => _events.AssistantResponseGenerated += value;
            remove => _events.AssistantResponseGenerated -= value;
        }

        public event EventHandler<AssistantReplyEventArgs>? AssistantReplied
        {
            add => _events.AssistantReplied += value;
            remove => _events.AssistantReplied -= value;
        }

        /// <summary>当前活跃/焦点用户槽发生切换时发布（严格先于新用户本轮的 UserSpeaking / UserSpoke / AssistantText）。</summary>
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

        public Task StartAsync(CancellationToken ct = default) => _lifecycle.StartAsync(ct);

        public Task StopAsync() => _lifecycle.StopAsync();

        public void Dispose() => _lifecycle.Dispose();

        public ValueTask DisposeAsync() => _lifecycle.DisposeAsync();
    }
}
