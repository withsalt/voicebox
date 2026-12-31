using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.CoreDomain.Contracts;

namespace VoiceBox.Assistant.Composition.Wiring;

internal sealed class SpeakerLifecycleParticipant(ISpeakerVerifier speaker) : ILifecycleParticipant
{
    private readonly ISpeakerVerifier _speaker = speaker ?? throw new ArgumentNullException(nameof(speaker));

    public string Name => "SpeakerEvidence";

    public Task StartAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _speaker.Start();
        return Task.CompletedTask;
    }

    public Task StopAsync() => _speaker.StopAsync();

    public ValueTask DisposeAsync()
    {
        _speaker.Dispose();
        return ValueTask.CompletedTask;
    }
}
