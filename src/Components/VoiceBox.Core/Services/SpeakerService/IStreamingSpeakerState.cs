namespace VoiceBox.Core.Services.SpeakerService;

/// <summary>
/// Per-stream causal state handle for <see cref="IStreamingSpeakerService"/>, encapsulating the
/// fixed-size FIR neural cache and the sub-step PCM frame tail without exposing mutable internals.
/// </summary>
public interface IStreamingSpeakerState : IDisposable
{
    /// <summary>Total float elements held by the causal neural cache.</summary>
    int CacheFloatCount { get; }

    /// <summary>Number of unconsumed PCM samples currently buffered before the next 20ms step.</summary>
    int BufferedSampleCount { get; }

    /// <summary>Clears both the causal neural cache and the buffered PCM tail to zero-state.</summary>
    void Reset();
}
