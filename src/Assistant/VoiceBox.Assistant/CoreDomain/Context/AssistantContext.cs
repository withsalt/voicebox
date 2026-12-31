using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.CoreDomain.Audio;

namespace VoiceBox.Assistant.CoreDomain.Context;

/// <summary>
/// 实例级只读环境基座，贯穿语音助手整个生命周期。
/// 仅承载音频格式、唯一时钟源、日志工厂、任务托管与停机信号；严禁持有任何业务状态或能力模块引用。
/// </summary>
internal sealed class AssistantContext
{
    private readonly AssistantStopSignal _stopSignal;

    public AssistantContext(PcmFormat audioFormat, TimeProvider time, ILoggerFactory loggers, IRuntimeTaskTracker tasks, AssistantStopSignal stopSignal)
    {
        if (!audioFormat.IsValid)
            throw new ArgumentOutOfRangeException(nameof(audioFormat), "AudioFormat must declare positive SampleRate and Channels.");

        AudioFormat = audioFormat;
        Time = time ?? throw new ArgumentNullException(nameof(time));
        Loggers = loggers ?? throw new ArgumentNullException(nameof(loggers));
        Tasks = tasks ?? throw new ArgumentNullException(nameof(tasks));
        _stopSignal = stopSignal ?? throw new ArgumentNullException(nameof(stopSignal));
    }

    public PcmFormat AudioFormat { get; }

    public TimeProvider Time { get; }

    public ILoggerFactory Loggers { get; }

    public IRuntimeTaskTracker Tasks { get; }

    public CancellationToken StoppingToken => _stopSignal.Token;

    public bool IsStopping => _stopSignal.IsStopping;
}
