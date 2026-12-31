namespace VoiceBox.Assistant.CoreDomain.Contracts;

/// <summary>
/// 单向 Playback -&gt; Runtime 生命周期观测契约。
/// 约束：全部回调均可能由播放写线程同步触发，实现方必须短小无阻塞，且严禁在回调内重入 Playback。
/// </summary>
internal interface IPlaybackObserver
{
    /// <summary>首次硬件写入前同步触发（PlaybackStartupGuard 唯一合法启动点，根治 BUG-19）。</summary>
    void OnBeforeFirstHardwareWrite(long ownerTurnId, int startupGuardMs);

    /// <summary>首次硬件写入确认提交后触发，通知控制面执行传输启动后置复位。</summary>
    void OnFirstHardwareWriteCommitted(long ownerTurnId);

    /// <summary>首次硬件写入中途失败或被并发取消回滚时触发，同步清除 StartupGuard。</summary>
    void OnFirstHardwareWriteAborted(long ownerTurnId);

    /// <summary>某句 TTS 文本被排入播放时触发，用于回声文本防护记录。</summary>
    void OnSentenceScheduled(long ownerTurnId, string sentence);

    /// <summary>逻辑播放停止或排空完成时触发。</summary>
    void OnPlaybackStopped();

    /// <summary>当前有效 TTS 音色发生变化时触发，用于清空旧音色回声竞争原型库。</summary>
    void OnTtsVoiceChanged(string? voice);
}
