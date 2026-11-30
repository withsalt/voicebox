using VoiceBox.Assistant.Modules.Speaker.Enrollment;

namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Immutable background impostor cohort for Adaptive Symmetric Score Normalization (AS-Norm).
/// <see cref="ComputeTopKStats"/> runs allocation-free on the hot evaluation path.
/// </summary>
internal sealed class SpeakerCohort
{
    public const float MinStdFloor = 0.05f;
    private const int MaxStackTopK = 200;

    private readonly float[][] _embeddings;

    public SpeakerCohort(IReadOnlyList<float[]> embeddings, int topK)
    {
        ArgumentNullException.ThrowIfNull(embeddings);
        if (embeddings.Count == 0)
            throw new ArgumentException("Speaker cohort must contain at least one embedding.", nameof(embeddings));
        if (topK <= 0)
            throw new ArgumentOutOfRangeException(nameof(topK));

        int size = embeddings[0].Length;
        if (size <= 0)
            throw new ArgumentException("Speaker cohort embeddings must be non-empty.", nameof(embeddings));

        _embeddings = new float[embeddings.Count][];
        for (int i = 0; i < embeddings.Count; i++)
        {
            float[] source = embeddings[i] ?? throw new ArgumentException("Cohort embedding cannot be null.", nameof(embeddings));
            if (source.Length != size || !SpeakerEmbeddingMath.IsFiniteNonZero(source))
                throw new ArgumentException($"Cohort embedding at index {i} is invalid for dimension {size}.", nameof(embeddings));
            var copy = new float[size];
            Array.Copy(source, copy, size);
            SpeakerEmbeddingMath.TryNormalizeInPlace(copy);
            _embeddings[i] = copy;
        }

        EmbeddingSize = size;
        TopK = Math.Min(topK, _embeddings.Length);
    }

    public int Count => _embeddings.Length;

    public int EmbeddingSize { get; }

    public int TopK { get; }

    public bool IsUsable => _embeddings.Length > 0 && EmbeddingSize > 0;

    /// <summary>Computes adaptive top-K cohort mean and standard deviation without heap allocation.</summary>
    public bool ComputeTopKStats(ReadOnlySpan<float> embedding, out float mean, out float std)
    {
        mean = 0f;
        std = MinStdFloor;
        if (!IsUsable || embedding.Length != EmbeddingSize)
            return false;

        int k = TopK;
        Span<float> top = k <= MaxStackTopK ? stackalloc float[k] : new float[k];
        int filled = 0;
        int minIndex = 0;
        float minValue = float.PositiveInfinity;

        for (int i = 0; i < _embeddings.Length; i++)
        {
            float similarity = SpeakerEmbeddingMath.CosineSimilarity(embedding, _embeddings[i]);
            if (filled < k)
            {
                top[filled] = similarity;
                if (similarity < minValue)
                {
                    minValue = similarity;
                    minIndex = filled;
                }
                filled++;
            }
            else if (similarity > minValue)
            {
                top[minIndex] = similarity;
                minValue = top[0];
                minIndex = 0;
                for (int j = 1; j < k; j++)
                {
                    if (top[j] < minValue)
                    {
                        minValue = top[j];
                        minIndex = j;
                    }
                }
            }
        }

        if (filled == 0)
            return false;

        double sum = 0;
        for (int i = 0; i < filled; i++)
            sum += top[i];
        double avg = sum / filled;

        double varianceSum = 0;
        for (int i = 0; i < filled; i++)
        {
            double diff = top[i] - avg;
            varianceSum += diff * diff;
        }
        double sigma = filled > 1 ? Math.Sqrt(varianceSum / filled) : MinStdFloor;
        mean = (float)avg;
        std = (float)Math.Max(sigma, MinStdFloor);
        return true;
    }

    public SpeakerBankCohortStats PrecomputeBankStats(SpeakerPrototypeBank bank)
    {
        ArgumentNullException.ThrowIfNull(bank);
        if (!bank.IsUsable || !ComputeTopKStats(bank.Centroid, out float mean, out float std))
            return SpeakerBankCohortStats.Empty;
        return new SpeakerBankCohortStats(IsValid: true, CentroidMean: mean, CentroidStd: std);
    }
}
