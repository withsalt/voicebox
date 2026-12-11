using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeWakeupService : IWakeupService
{
    public bool EmitOnNextFeed { get; set; }
    public bool IsListening { get; private set; }
    public event EventHandler<WakeupEventArgs>? OnWakeup;

    public void Start() => IsListening = true;
    public void Stop() => IsListening = false;

    public void FeedAudio(ReadOnlySpan<float> audioData)
    {
        if (EmitOnNextFeed)
        {
            EmitOnNextFeed = false;
            OnWakeup?.Invoke(this, new WakeupEventArgs("你好小智", 95, 50, 400, 0));
        }
    }

    public void Dispose() { }
}
