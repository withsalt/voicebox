using VoiceBox.Core.Services.AcousticProcessing;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class NullPrimaryDelayEstimator : IAcousticPathDelayEstimator
{
    public bool ThrowOnDispose { get; set; }

    public bool IsDisposed { get; private set; }

    public bool TryEstimate(ReadOnlySpan<float> render, ReadOnlySpan<float> capture, out AcousticPathDelayEstimate estimate)
    {
        estimate = default;
        return false;
    }

    public void Reset() { }

    public void Dispose()
    {
        IsDisposed = true;
        if (ThrowOnDispose)
            throw new InvalidOperationException("simulated delay estimator dispose fault");
    }
}
