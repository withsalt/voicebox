using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Runtime.Context;

/// <summary>
/// 编排级运行时上下文（第二层上下文），仅承载跨编排协作所需的权威状态库、共享音频环、输入门、故障信号与控制通道。
/// 绝不承载回合级可变字段或能力模块引用。
/// </summary>
internal sealed class RuntimeContext
{
    public RuntimeContext(
        AssistantContext assistant,
        StateStore state,
        AudioBuffer audioBuffer,
        InputGate inputGate,
        RuntimeFaultSignal faults,
        ControlChannel control)
    {
        Assistant = assistant ?? throw new ArgumentNullException(nameof(assistant));
        State = state ?? throw new ArgumentNullException(nameof(state));
        AudioBuffer = audioBuffer ?? throw new ArgumentNullException(nameof(audioBuffer));
        InputGate = inputGate ?? throw new ArgumentNullException(nameof(inputGate));
        Faults = faults ?? throw new ArgumentNullException(nameof(faults));
        Control = control ?? throw new ArgumentNullException(nameof(control));
    }

    public AssistantContext Assistant { get; }

    public StateStore State { get; }

    public AudioBuffer AudioBuffer { get; }

    public InputGate InputGate { get; }

    public RuntimeFaultSignal Faults { get; }

    public ControlChannel Control { get; }

    public PcmFormat AudioFormat => Assistant.AudioFormat;

    public TimeProvider Time => Assistant.Time;

    public ILoggerFactory Loggers => Assistant.Loggers;

    public IRuntimeTaskTracker Tasks => Assistant.Tasks;

    public CancellationToken StoppingToken => Assistant.StoppingToken;

    public bool IsStopping => Assistant.IsStopping;
}
