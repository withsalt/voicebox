using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.Capabilities.Wakeup.Models;

/// <summary>
/// 唤醒模式与连续对话空闲计时器状态。启动前及停机后严格保持 <see cref="AssistantWakeMode.Disabled"/>（根治 BUG-13），
/// 读取侧采用无锁 <see cref="Volatile"/> 支撑热路径快检，写入侧由 <c>WakeupSessionGate</c> 单锁独占保护。
/// </summary>
internal sealed class WakeupModeState
{
    private readonly TimeProvider _timeProvider;
    private int _mode = (int)AssistantWakeMode.Disabled;
    private long _lastActivityTimestamp;

    public WakeupModeState(TimeProvider timeProvider)
    {
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        Volatile.Write(ref _lastActivityTimestamp, _timeProvider.GetTimestamp());
    }

    public AssistantWakeMode Mode
    {
        get => (AssistantWakeMode)Volatile.Read(ref _mode);
        private set => Volatile.Write(ref _mode, (int)value);
    }

    public bool IsListeningForWakeWordOrInSession => Mode is AssistantWakeMode.WaitingForWakeWord or AssistantWakeMode.ContinuousConversation;

    public void ResetToWaitingForWakeWord()
    {
        Mode = AssistantWakeMode.WaitingForWakeWord;
        TouchActivity();
    }

    public void ResetToDisabled()
    {
        Mode = AssistantWakeMode.Disabled;
        TouchActivity();
    }

    public AssistantWakeMode EnterConversation()
    {
        AssistantWakeMode previous = Mode;
        Mode = AssistantWakeMode.ContinuousConversation;
        return previous;
    }

    public bool TryLeaveConversation(out AssistantWakeMode previous)
    {
        previous = Mode;
        if (Mode != AssistantWakeMode.ContinuousConversation)
            return false;

        Mode = AssistantWakeMode.WaitingForWakeWord;
        return true;
    }

    public bool IsIdleTimeoutElapsed(TimeSpan idleTimeout)
        => Mode == AssistantWakeMode.ContinuousConversation
            && _timeProvider.GetElapsedTime(Volatile.Read(ref _lastActivityTimestamp), _timeProvider.GetTimestamp()) >= idleTimeout;

    public void TouchActivity() => Volatile.Write(ref _lastActivityTimestamp, _timeProvider.GetTimestamp());

    public void TouchActivityIfInConversation()
    {
        if (Mode == AssistantWakeMode.ContinuousConversation)
            TouchActivity();
    }
}
