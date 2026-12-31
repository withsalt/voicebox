using VoiceBox.Assistant.CoreDomain.Audio;

namespace VoiceBox.Assistant.CoreDomain.Contracts;

/// <summary>播放侧降音与只读活动快照抽象（由 Playback 实现，供 BargeIn 推测降音与状态查询使用）。</summary>
internal interface IPlaybackDucker
{
    PlaybackActivitySnapshot Activity { get; }

    bool TryDuck(long ownerTurnId, float targetGain, out float previousGain);

    bool Restore(long ownerTurnId, float restoreGain);
}
