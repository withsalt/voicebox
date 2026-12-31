using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FixedBargeInDetectorFactory(IPlaybackBargeInDetector detector) : IPlaybackBargeInDetectorFactory
{
    public IPlaybackBargeInDetector Create() => detector;
}
