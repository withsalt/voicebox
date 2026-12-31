using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;

internal interface IRenderDelayEstimator : IDisposable
{
    RenderDelayEstimate Process(ReadOnlySpan<float> render, ReadOnlySpan<float> microphone);

    void Reset();
}
