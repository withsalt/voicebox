namespace VoiceBox.Assistant.Runtime.Context;

/// <summary>
/// 麦克风输入门。初始关闭（0），仅在启动进入 Running 阶段后由生命周期打开，杜绝启动窗口期音频帧过早穿透。
/// 串行识别期关闭以短路常规采集管线；支持可打断回复时在 Thinking/Speaking 阶段重新打开。
/// </summary>
internal sealed class InputGate
{
    private int _open;

    public bool IsOpen => Volatile.Read(ref _open) != 0;

    public void Open() => Interlocked.Exchange(ref _open, 1);

    public void Close() => Interlocked.Exchange(ref _open, 0);
}
