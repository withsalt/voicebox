namespace VoiceBox.Core.Services.SpeakerService.Models;

/// <summary>
/// Zero-allocation output span bundle for one causal stream processed by <see cref="IStreamingSpeakerService"/>.
/// </summary>
public readonly ref struct StreamingSpeakerChunkOutput(
    Span<float> frameEmbeddings,
    Span<float> attentionWeights,
    Span<float> qualityProbabilities,
    Span<float> stepRms)
{
    /// <summary>Per-step frame embeddings (<c>[steps * FrameEmbeddingDimension]</c>).</summary>
    public Span<float> FrameEmbeddings { get; } = frameEmbeddings;

    /// <summary>Per-step attention weights (<c>[steps * FrameEmbeddingDimension]</c>).</summary>
    public Span<float> AttentionWeights { get; } = attentionWeights;

    /// <summary>Per-step frame quality probabilities (<c>[steps]</c>).</summary>
    public Span<float> QualityProbabilities { get; } = qualityProbabilities;

    /// <summary>Per-step input RMS values (<c>[steps]</c>).</summary>
    public Span<float> StepRms { get; } = stepRms;
}
