using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Runtime.Context;

/// <summary>
/// 运行时粘性致命故障信号。首个故障原子写入 <see cref="StateStore"/>（不回退生命周期阶段），
/// 立即关闭输入门、拉起停机信号并完成 <see cref="FirstFaultTask"/>，后续重复故障静默忽略。
/// </summary>
internal sealed class RuntimeFaultSignal
{
    private readonly StateStore _stateStore;
    private readonly InputGate _inputGate;
    private readonly AssistantStopSignal _stopSignal;
    private readonly ILogger _logger;
    private readonly TaskCompletionSource<AssistantFailure> _firstFault = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public RuntimeFaultSignal(StateStore stateStore, InputGate inputGate, AssistantStopSignal stopSignal, ILogger logger)
    {
        _stateStore = stateStore ?? throw new ArgumentNullException(nameof(stateStore));
        _inputGate = inputGate ?? throw new ArgumentNullException(nameof(inputGate));
        _stopSignal = stopSignal ?? throw new ArgumentNullException(nameof(stopSignal));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public bool HasFault => _stateStore.Current.HasFault;

    public AssistantFailure? CurrentFault => _stateStore.Current.Fault;

    public Task<AssistantFailure> FirstFaultTask => _firstFault.Task;

    public bool TryRecord(AssistantFailure failure)
    {
        if (!_stateStore.TryRecordFault(failure, out _))
            return false;

        // 先拉起停机信号再关输入门，与 RuntimeLifecycleManager.StartAsync 的先开闸后检 IsStopping 形成标准 Dekker 屏障。
        _stopSignal.SignalStop();
        _inputGate.Close();
        _logger.LogCritical(
            failure.Cause,
            "VoiceAssistant fatal runtime fault [{Code}] ({Category}/{Component}): {MessageKey}",
            failure.Code,
            failure.Category,
            failure.Component,
            failure.MessageKey);
        _firstFault.TrySetResult(failure);
        return true;
    }
}
