using VoiceBox.Core.Services.AcousticProcessing;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeAcousticPathDelayEstimatorFactory : IAcousticPathDelayEstimatorFactory
{
    public List<NullPrimaryDelayEstimator> Created { get; } = [];

    public bool ReturnNull { get; set; }

    public IAcousticPathDelayEstimator Create(int sampleRate, int channelCount)
    {
        if (ReturnNull)
            return null!;

        var estimator = new NullPrimaryDelayEstimator();
        Created.Add(estimator);
        return estimator;
    }
}
