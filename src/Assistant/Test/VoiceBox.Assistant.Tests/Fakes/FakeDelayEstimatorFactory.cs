using VoiceBox.Core.Services.AcousticProcessing;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeDelayEstimatorFactory : IAcousticPathDelayEstimatorFactory
{
    public IAcousticPathDelayEstimator Create(int sampleRate, int channelCount) => new FakeDelayEstimator();
}
