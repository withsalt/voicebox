using System.Buffers;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Streaming;

/// <summary>
/// Layer 2 of the native streaming speaker engine: double-precision two-pass centered ASTP pooling
/// over cached 20ms <c>(h_t, w_t)</c> vectors with uniform attention floor, followed by head
/// projection (<c>LayerNorm + Linear + L2Norm</c>) via <see cref="IStreamSpeakerService.ProjectPooledStats"/>.
/// Matches PyTorch <c>MaskedIncrementalASTP</c> and <c>StreamingSpeakerHeadProjector.PoolAndProject</c> 1:1
/// (positive bounded attention weights <c>w_t = exp(log_w_t)</c>, mean-normalized with uniform floor,
/// and additive <c>1e-6</c> variance epsilon). Zero ONNX invocations and zero heap allocations on
/// steady-state dimensions.
/// </summary>
internal static class StreamingIntervalPooler
{
    private const double VarianceEps = 1e-6;
    private const double WeightFloor = 1e-6;

    /// <summary>
    /// Pools <paramref name="stepCount"/> packed 20ms steps (<c>[stepCount * FrameEmbeddingDim]</c>)
    /// into a unit-norm speaker embedding using the exact training-time masked ASTP formula.
    /// </summary>
    public static bool PoolAndProject(
        IStreamSpeakerService encoder,
        ReadOnlySpan<float> packedH,
        ReadOnlySpan<float> packedW,
        int stepCount,
        Span<float> dstEmbedding)
    {
        ArgumentNullException.ThrowIfNull(encoder);
        int dim = encoder.FrameEmbeddingDim;
        if (stepCount <= 0
            || dim <= 0
            || packedH.Length < stepCount * dim
            || packedW.Length < stepCount * dim
            || dstEmbedding.Length < encoder.EmbeddingSize)
        {
            return false;
        }

        double uniformFloor = Math.Clamp(encoder.AttentionUniformFloor, 0f, 1f);
        double attScale = 1.0 - uniformFloor;

        double[]? rentedMean = dim > 512 ? ArrayPool<double>.Shared.Rent(dim) : null;
        double[]? rentedStd = dim > 512 ? ArrayPool<double>.Shared.Rent(dim) : null;
        double[]? rentedWMean = dim > 512 ? ArrayPool<double>.Shared.Rent(dim) : null;
        double[]? rentedUSum = dim > 512 ? ArrayPool<double>.Shared.Rent(dim) : null;
        try
        {
            Span<double> mean = rentedMean is not null ? rentedMean.AsSpan(0, dim) : stackalloc double[dim];
            Span<double> std = rentedStd is not null ? rentedStd.AsSpan(0, dim) : stackalloc double[dim];
            Span<double> wMean = rentedWMean is not null ? rentedWMean.AsSpan(0, dim) : stackalloc double[dim];
            Span<double> uSum = rentedUSum is not null ? rentedUSum.AsSpan(0, dim) : stackalloc double[dim];

            // Pass 0: per-channel mean of positive attention weights w_t.
            wMean.Clear();
            for (int t = 0; t < stepCount; t++)
            {
                int row = t * dim;
                for (int d = 0; d < dim; d++)
                    wMean[d] += packedW[row + d];
            }
            for (int d = 0; d < dim; d++)
                wMean[d] = Math.Max(WeightFloor, wMean[d] / stepCount);

            // Pass 1: weighted mean with uniform attention floor.
            uSum.Clear();
            mean.Clear();
            for (int t = 0; t < stepCount; t++)
            {
                int row = t * dim;
                for (int d = 0; d < dim; d++)
                {
                    double u = attScale * (packedW[row + d] / wMean[d]) + uniformFloor;
                    uSum[d] += u;
                    mean[d] += u * packedH[row + d];
                }
            }
            for (int d = 0; d < dim; d++)
            {
                uSum[d] = Math.Max(WeightFloor, uSum[d]);
                mean[d] /= uSum[d];
            }

            // Pass 2: centered weighted variance avoids catastrophic cancellation on long intervals.
            std.Clear();
            for (int t = 0; t < stepCount; t++)
            {
                int row = t * dim;
                for (int d = 0; d < dim; d++)
                {
                    double u = attScale * (packedW[row + d] / wMean[d]) + uniformFloor;
                    double diff = packedH[row + d] - mean[d];
                    std[d] += u * diff * diff;
                }
            }

            for (int d = 0; d < dim; d++)
                std[d] = Math.Sqrt(Math.Max(0.0, std[d] / uSum[d]) + VarianceEps);

            return encoder.ProjectPooledStats(mean, std, dstEmbedding);
        }
        finally
        {
            if (rentedUSum is not null)
                ArrayPool<double>.Shared.Return(rentedUSum);
            if (rentedWMean is not null)
                ArrayPool<double>.Shared.Return(rentedWMean);
            if (rentedStd is not null)
                ArrayPool<double>.Shared.Return(rentedStd);
            if (rentedMean is not null)
                ArrayPool<double>.Shared.Return(rentedMean);
        }
    }
}
