using VoiceBox.Core.Models.Buffering;

namespace VoiceBox.Assistant.CoreDomain.Audio;

/// <summary>
/// 助手运行时单轨音频缓冲容器。持有单写多读无锁 <see cref="Processed"/> 轨道，采集入口只写入一次，
/// 唤醒、VAD、打断与识别模块按 <see cref="AudioSegment"/> 共享读取。
/// </summary>
internal sealed class AudioBuffer
{
    public AudioBuffer(int processedCapacitySamples)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(processedCapacitySamples);
        Processed = new AudioTrack(processedCapacitySamples);
    }

    public AudioTrack Processed { get; }

    public void Reset() => Processed.Reset();
}
