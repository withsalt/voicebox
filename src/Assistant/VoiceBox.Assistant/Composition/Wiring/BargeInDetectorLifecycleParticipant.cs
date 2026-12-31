using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.CoreDomain.Contracts;

namespace VoiceBox.Assistant.Composition.Wiring;

internal sealed class BargeInDetectorLifecycleParticipant(IPlaybackBargeInDetector detector) : ILifecycleParticipant
{
    private readonly IPlaybackBargeInDetector _detector = detector ?? throw new ArgumentNullException(nameof(detector));

    public string Name => "BargeInDetector";

    public Task StartAsync(CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        _detector.ResetStream();
        return Task.CompletedTask;
    }

    public Task StopAsync()
    {
        try { _detector.ResetStream(); }
        catch (ObjectDisposedException) { }
        return Task.CompletedTask;
    }

    public ValueTask DisposeAsync()
    {
        _detector.Dispose();
        return ValueTask.CompletedTask;
    }
}
