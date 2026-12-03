using VoiceBox.Core.Services.AcousticProcessing;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeDelayEstimator : IAcousticPathDelayEstimator
{
    public bool TryEstimate(ReadOnlySpan<float> render, ReadOnlySpan<float> capture, out AcousticPathDelayEstimate estimate)
    {
        estimate = default;
        return false;
    }

    public void Reset()
    {
    }

    public void Dispose()
    {
    }
}
