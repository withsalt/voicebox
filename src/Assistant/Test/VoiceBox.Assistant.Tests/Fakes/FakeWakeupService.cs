using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeWakeupService : IWakeupService
{
    public bool EmitOnNextFeed { get; set; }
    public string Keyword { get; set; } = "你好小智";
    public long StartTimeMs { get; set; }
    public long DurationMs { get; set; } = 400;
    public bool IsListening { get; private set; }
    public event EventHandler<WakeupEventArgs>? WakeupDetected;

    public void Start() => IsListening = true;
    public void Stop() => IsListening = false;

    public void FeedAudio(ReadOnlySpan<float> audioData)
    {
        if (EmitOnNextFeed)
        {
            EmitOnNextFeed = false;
            WakeupDetected?.Invoke(this, new WakeupEventArgs(Keyword, 95, 50, DurationMs, StartTimeMs));
        }
    }

    public void Dispose() { }
}
