using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.Runtime.Context;

namespace VoiceBox.Assistant.Composition.Wiring;

/// <summary>启用唤醒词时，在音频前端启动后通过控制通道将公开唤醒模式推进至 <see cref="AssistantWakeMode.WaitingForWakeWord"/>。</summary>
internal sealed class InitialWakeModeParticipant(ControlChannel control) : ILifecycleParticipant
{
    private readonly ControlChannel _control = control ?? throw new ArgumentNullException(nameof(control));

    public string Name => "InitialWakeMode";

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        _ = await _control
            .EnqueueAsync(ControlMessage.WakeModeChanged(AssistantWakeMode.Disabled, AssistantWakeMode.WaitingForWakeWord), cancellationToken)
            .ConfigureAwait(false);
    }

    public Task StopAsync() => Task.CompletedTask;

    public ValueTask DisposeAsync() => ValueTask.CompletedTask;
}
