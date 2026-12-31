using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Wakeup.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Runtime.Events;

namespace VoiceBox.Assistant.Runtime.Control;

/// <summary>唤醒词门控薄适配器：将唤醒声纹拒绝事件安全投递至 FIFO 事件分发器。</summary>
internal sealed class WakeupRuntimeObserver(AssistantEventDispatcher events) : IWakeupGateObserver
{
    private readonly AssistantEventDispatcher _events = events ?? throw new ArgumentNullException(nameof(events));

    public void OnSpeakerRejected(in SpeakerVerificationResult result)
    {
        try
        {
            _events.PublishSpeakerRejected(new SpeakerRejectedEventArgs
            {
                Stage = SpeakerRejectionStage.Wakeup,
                Reason = SpeakerRejectionMapper.Map(result.Status, result.Reason),
            });
        }
        catch (ObjectDisposedException) { }
        catch (InvalidOperationException) { }
    }
}
