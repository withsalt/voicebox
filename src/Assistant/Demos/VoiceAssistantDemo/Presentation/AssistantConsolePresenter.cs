using VoiceAssistantDemo.ConsoleUI;
using VoiceBox.Assistant;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;

namespace VoiceAssistantDemo.Presentation;

/// <summary>将助手公开事件映射为显示操作，独立管理订阅生命周期。</summary>
internal sealed class AssistantConsolePresenter : IDisposable
{
    private readonly VoiceAssistant _assistant;
    private readonly ConsoleDisplay _display;
    private readonly string _wakeupWord;
    private volatile bool _disposed;

    public AssistantConsolePresenter(VoiceAssistant assistant, ConsoleDisplay display, string wakeupWord)
    {
        ArgumentNullException.ThrowIfNull(assistant);
        ArgumentNullException.ThrowIfNull(display);
        ArgumentException.ThrowIfNullOrWhiteSpace(wakeupWord);
        _assistant = assistant;
        _display = display;
        _wakeupWord = wakeupWord;
        _assistant.StateChanged += OnStateChanged;
        _assistant.WakeModeChanged += OnWakeModeChanged;
        _assistant.WakeupDetected += OnWakeupDetected;
        _assistant.UserSpoke += OnUserSpoke;
        _assistant.BargeInValidation += OnBargeInValidation;
        _assistant.AssistantText += OnAssistantText;
        _assistant.AssistantResponseGenerated += OnResponseCompleted;
        _assistant.AssistantReplied += OnResponseCompleted;
        _assistant.ActiveUserChanged += OnActiveUserChanged;
        _assistant.SpeakerRejected += OnSpeakerRejected;
        _assistant.Faulted += OnFaulted;
    }

    public void ShowReady()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        string usersSummary = _assistant.RegisteredUsers.Count > 0
            ? $"    已加载用户: {string.Join(", ", _assistant.RegisteredUsers.Select(u => $"{u.DisplayName}({u.UserId})"))}"
            : "    默认用户模式";
        _display.WriteLines(
            string.Empty,
            "  ────────────────────────────────────────────",
            "            语音助手已上线",
            usersSummary,
            _assistant.WakeMode == AssistantWakeMode.Disabled
                ? "    可以直接说话, 按 Q 退出"
                : $"    说“{_wakeupWord}”唤醒, 按 Q 退出",
            "  ────────────────────────────────────────────",
            string.Empty);
        _display.SetStatus(IdleStatus());
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _assistant.StateChanged -= OnStateChanged;
        _assistant.WakeModeChanged -= OnWakeModeChanged;
        _assistant.WakeupDetected -= OnWakeupDetected;
        _assistant.UserSpoke -= OnUserSpoke;
        _assistant.BargeInValidation -= OnBargeInValidation;
        _assistant.AssistantText -= OnAssistantText;
        _assistant.AssistantResponseGenerated -= OnResponseCompleted;
        _assistant.AssistantReplied -= OnResponseCompleted;
        _assistant.ActiveUserChanged -= OnActiveUserChanged;
        _assistant.SpeakerRejected -= OnSpeakerRejected;
        _assistant.Faulted -= OnFaulted;
    }

    private void OnStateChanged(object? sender, AssistantStateChangedEventArgs e)
    {
        if (_disposed)
            return;
        switch (e.To)
        {
            case AssistantState.Idle:
                _display.CompleteResponse(IdleStatus());
                break;
            case AssistantState.Listening:
                _display.SetStatus("🔴 听到你说话了, 继续...");
                break;
            case AssistantState.Recognizing:
                _display.SetStatus("🔴 听到你说话了, 正在识别...可以继续说话哟~~~");
                break;
            case AssistantState.Thinking:
                _display.SetStatus("💭 组织语言中...");
                break;
            case AssistantState.Speaking:
                _display.SetStatus(string.Empty);
                break;
            case AssistantState.Stopped:
                _display.CompleteResponse(string.Empty);
                break;
        }
    }

    private void OnWakeModeChanged(object? sender, AssistantWakeModeChangedEventArgs e)
    {
        if (_disposed)
            return;
        _display.SetStatus(e.To switch
        {
            AssistantWakeMode.WaitingForWakeWord => $"等待唤醒词: {_wakeupWord}",
            AssistantWakeMode.ContinuousConversation => "已唤醒, 可以继续说",
            _ => string.Empty,
        });
    }

    private void OnWakeupDetected(object? sender, AssistantWakeupDetectedEventArgs e)
    {
        if (_disposed)
            return;
        string speakerTag = e.Speaker.IsAuthenticated ? $" ({e.Speaker.DisplayName})" : string.Empty;
        _display.WriteLines($"  [唤醒] {e.Wakeup.Keyword}{speakerTag}");
    }

    private void OnUserSpoke(object? sender, UserSpokeEventArgs e)
    {
        if (_disposed)
            return;
        string label = e.Speaker.IsAuthenticated ? e.Speaker.DisplayName : "我";
        _display.WriteLines($"  {label}：{e.Text}");
    }

    private void OnActiveUserChanged(object? sender, ActiveUserChangedEventArgs e)
    {
        if (_disposed)
            return;
        string previous = e.PreviousUser?.DisplayName ?? "无";
        string current = e.CurrentUser?.DisplayName ?? "无";
        _display.WriteLines($"  [用户切换] {previous} → {current} ({e.Reason})");
    }

    private void OnSpeakerRejected(object? sender, SpeakerRejectedEventArgs e)
    {
        if (_disposed)
            return;
        string reason = e.Reason switch
        {
            SpeakerRejectionReason.UnknownSpeaker => "未匹配已注册用户",
            SpeakerRejectionReason.AmbiguousSpeakerConflict => "多用户声纹接近/冲突",
            SpeakerRejectionReason.EchoDominated => "回声主导",
            SpeakerRejectionReason.InsufficientSpeech => "语音时长或质量不足",
            SpeakerRejectionReason.Unavailable => "声纹服务暂不可用",
            _ => e.Reason.ToString(),
        };
        _display.WriteLines($"  [声纹拦截] 阶段={e.Stage}, 原因={reason}");
    }

    private void OnBargeInValidation(object? sender, BargeInValidationEventArgs e)
    {
        if (_disposed)
            return;
        if (e.Kind == BargeInValidationKind.Heard)
            _display.ShowImmediateStatus("🔴 听到你说话了...");
    }

    private void OnAssistantText(object? sender, AssistantTextEventArgs e)
    {
        if (_disposed)
            return;
        if (e.IsThinking)
            _display.AppendThinking(e.Delta);
        else
            _display.AppendReply(e.Delta);
    }

    private void OnResponseCompleted(object? sender, EventArgs e)
    {
        if (!_disposed)
            _display.CompleteResponse();
    }

    private void OnFaulted(object? sender, AssistantFaultedEventArgs e)
    {
        if (_disposed)
            return;
        _display.CompleteResponse(string.Empty);
        _display.WriteLines($"  助手已停止 ({e.Component}): {e.Exception.Message}");
    }

    private string IdleStatus() => _assistant.WakeMode switch
    {
        AssistantWakeMode.WaitingForWakeWord => $"等待唤醒词: {_wakeupWord}",
        AssistantWakeMode.ContinuousConversation => "连续对话中...",
        _ => "可以直接说话",
    };
}
