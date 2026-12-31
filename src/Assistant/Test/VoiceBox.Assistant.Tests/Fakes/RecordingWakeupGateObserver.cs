using VoiceBox.Assistant.Capabilities.Wakeup.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingWakeupGateObserver : IWakeupGateObserver
{
    private readonly Lock _sync = new();
    private readonly List<SpeakerVerificationResult> _rejections = [];

    public IReadOnlyList<SpeakerVerificationResult> Rejections
    {
        get { lock (_sync) return [.. _rejections]; }
    }

    public void OnSpeakerRejected(in SpeakerVerificationResult result)
    {
        lock (_sync)
            _rejections.Add(result);
    }
}
