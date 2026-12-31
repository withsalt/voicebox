using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Events;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>主动近端打断会话薄适配器：无锁转发打断确认、端点结束、数据面致命故障与声纹拒绝事件。</summary>
internal sealed class BargeInRuntimeObserver(
    ControlChannel control,
    AssistantEventDispatcher events,
    RuntimeFaultSignal? faults = null) : IBargeInSessionObserver
{
    private readonly ControlChannel _control = control ?? throw new ArgumentNullException(nameof(control));
    private readonly AssistantEventDispatcher _events = events ?? throw new ArgumentNullException(nameof(events));
    private readonly RuntimeFaultSignal? _faults = faults;

    public long NextOperationId() => _control.NextOperationId();

    public bool TrySubmitBargeInConfirmed(long operationId)
        => _control.TryEnqueueCritical(ControlMessage.BargeInConfirmed(operationId), trackInterruptionAdmission: true);

    public void NotifyNearEndSpeechEnded(long turnId, TimeSpan speechDuration)
        => _ = _control.TryEnqueueCritical(ControlMessage.NearEndSpeechEnded(turnId, speechDuration));

    public void NotifyDataPlaneFault(AssistantFailure failure)
    {
        if (!_control.TryTerminate(failure))
            _ = _faults?.TryRecord(failure);
    }

    public void NotifySpeakerRejected(in SpeakerVerificationResult verdict)
    {
        try
        {
            _events.PublishSpeakerRejected(new SpeakerRejectedEventArgs
            {
                Stage = SpeakerRejectionStage.BargeIn,
                Reason = SpeakerRejectionMapper.Map(verdict.Status, verdict.Reason),
            });
        }
        catch (ObjectDisposedException) { }
        catch (InvalidOperationException) { }
    }
}
