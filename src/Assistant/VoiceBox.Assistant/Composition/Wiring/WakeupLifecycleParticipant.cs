using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.CoreDomain.Contracts;

namespace VoiceBox.Assistant.Composition.Wiring;

internal sealed class WakeupLifecycleParticipant(WakeupSessionGate wakeup) : ILifecycleParticipant
{
    private readonly WakeupSessionGate _wakeup = wakeup ?? throw new ArgumentNullException(nameof(wakeup));

    public string Name => "WakeupGate";

    public Task StartAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _wakeup.Start();
        return Task.CompletedTask;
    }

    public Task StopAsync()
    {
        _wakeup.Stop();
        return Task.CompletedTask;
    }

    public ValueTask DisposeAsync()
    {
        _wakeup.Dispose();
        return ValueTask.CompletedTask;
    }
}
