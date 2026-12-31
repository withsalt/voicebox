namespace VoiceBox.Assistant.Capabilities.Playback.Models;

/// <summary>按回合归属范围发起停止播放的结果状态。</summary>
internal enum PlaybackStopOutcome
{
    /// <summary>当前活跃播放不属于目标回合（未开播、已结束或已切换至新回合/宿主播报）。</summary>
    NotOwned = 0,

    /// <summary>本次调用成功取消了目标回合的活跃播放并清空设备队列。</summary>
    Stopped = 1,

    /// <summary>目标回合的活跃播放已被更早调用停止，本次为幂等空操作。</summary>
    AlreadyStopped = 2,
}
