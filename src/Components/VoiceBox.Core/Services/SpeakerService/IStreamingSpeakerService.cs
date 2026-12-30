using VoiceBox.Core.Services.SpeakerService.Models;

namespace VoiceBox.Core.Services.SpeakerService;

/// <summary>
/// True causal streaming speaker encoder contract (e.g., VoiceBox.Speaker.Streaming). Separates inference
/// chunk size (<see cref="StreamingChunkSamples"/> / <see cref="PlaybackChunkSamples"/>) from output
/// frame step (<see cref="StepSamples"/>), supports zero-allocation <c>batch=2</c> dual-stream
/// execution during playback, and shares the same dynamic causal graph with offline enrollment.
/// </summary>
public interface IStreamingSpeakerService : ISpeakerService
{
    /// <summary>Raw Mel filterbank dimension (80).</summary>
    int FeatureDimension { get; }

    /// <summary>Per-step frame embedding dimension output by the causal encoder (512).</summary>
    int FrameEmbeddingDimension { get; }

    /// <summary>Flattened float count of the single-stream FIR causal cache (90,960).</summary>
    int CacheFloatCount { get; }

    /// <summary>FBank analysis window length in samples (400 = 25ms at 16kHz).</summary>
    int FrameLengthSamples { get; }

    /// <summary>FBank analysis hop in samples (160 = 10ms at 16kHz).</summary>
    int FrameShiftSamples { get; }

    /// <summary>Output temporal step in samples after 2x stem subsampling (320 = 20ms at 16kHz).</summary>
    int StepSamples { get; }

    /// <summary>Default single-stream causal inference chunk in samples (e.g., 1280 = 80ms).</summary>
    int StreamingChunkSamples { get; }

    /// <summary>Playback dual-stream inference chunk in samples (e.g., 1280 = 80ms or 1920 = 120ms).</summary>
    int PlaybackChunkSamples { get; }

    /// <summary>Uniform attention weight floor used by incremental masked ASTP (e.g., 0.1).</summary>
    float AttentionUniformFloor { get; }

    /// <summary>Creates a fresh zero-initialized per-stream causal state.</summary>
    IStreamingSpeakerState CreateState();

    /// <summary>
    /// Advances a single causal stream by all complete 20ms steps formed from the buffered tail plus
    /// <paramref name="pcmSamples"/>. Step <c>k</c> covers input samples <c>[320k, 320k + 560)</c>.
    /// </summary>
    /// <returns>Number of 20ms steps emitted into <paramref name="output"/>.</returns>
    int ProcessChunk(
        ReadOnlySpan<float> pcmSamples,
        IStreamingSpeakerState state,
        StreamingSpeakerChunkOutput output,
        ReadOnlySpan<float> deviceResidualPrior = default);

    /// <summary>
    /// Advances two synchronized causal streams in a single <c>batch=2</c> ONNX invocation (e.g.,
    /// Primary APM tap + converged Linear-AEC tap during playback). Consumes the common complete
    /// step count across both streams and retains any sub-step remainder in each stream's state.
    /// </summary>
    /// <returns>Number of 20ms steps emitted for each stream.</returns>
    int ProcessDualChunk(
        ReadOnlySpan<float> primarySamples,
        IStreamingSpeakerState primaryState,
        ReadOnlySpan<float> secondarySamples,
        IStreamingSpeakerState secondaryState,
        StreamingSpeakerChunkOutput primaryOutput,
        StreamingSpeakerChunkOutput secondaryOutput,
        ReadOnlySpan<float> deviceResidualPrior = default);

    /// <summary>
    /// Projects double-precision pooled mean/std statistics (<c>2 * FrameEmbeddingDimension</c>) through
    /// <c>LayerNorm + Linear + L2Norm</c> into a unit-norm <see cref="ISpeakerService.EmbeddingDimension"/> vector.
    /// </summary>
    bool ProjectPooledStats(ReadOnlySpan<double> mean, ReadOnlySpan<double> std, Span<float> dstEmbedding);

    /// <summary>
    /// Extracts a unit-norm utterance embedding using the exact same zero-state causal encoder and
    /// double-precision masked ASTP pooling as online streaming. Used for enrollment and TTS competitors.
    /// </summary>
    float[] ExtractUtteranceEmbedding(
        ReadOnlySpan<float> pcmSamples,
        ReadOnlySpan<float> activeStepMask = default,
        ReadOnlySpan<float> deviceResidualPrior = default);

    /// <summary>
    /// Accumulates per-frame gain-removed FBank residuals <c>r_t = x_t - mean_F(x_t)</c> on frames
    /// whose RMS is at least <paramref name="minFrameRms"/>, for optional enrollment device prior estimation.
    /// </summary>
    bool TryAccumulateDeviceResidual(ReadOnlySpan<float> pcmSamples, float minFrameRms, Span<double> dstResidualSum, out int frameCount);
}
