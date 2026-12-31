namespace VoiceBox.Assistant.Capabilities.Speaker.Contracts;

/// <summary>
/// 竞争原型提取后台调度契约，隔离 <c>State/SpeakerCompetitorBank</c> 与 <c>Streaming/StreamingSpeakerLane</c> 的双向耦合。
/// </summary>
internal interface ICompetitorExtractionScheduler
{
    void ScheduleRenderCompetitor(long streamEpoch, float[] pooledRenderAudio, int length);

    void ScheduleEchoCompetitor(long streamEpoch, long startSample, long endSampleExclusive);
}