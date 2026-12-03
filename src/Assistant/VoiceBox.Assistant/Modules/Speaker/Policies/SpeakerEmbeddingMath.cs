namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Pure linear-algebra helpers for speaker embeddings: finite validation, cosine similarity,
/// equal/weighted L2-normalized fusion, and regularized orthogonal subspace projection.
/// </summary>
public static class SpeakerEmbeddingMath
{
    public static bool IsFiniteNonZero(ReadOnlySpan<float> embedding)
    {
        double sumSq = 0;
        for (int i = 0; i < embedding.Length; i++)
        {
            if (!float.IsFinite(embedding[i]))
                return false;
            sumSq += (double)embedding[i] * embedding[i];
        }
        return sumSq > 0;
    }

    public static bool TryNormalizeInPlace(Span<float> embedding)
    {
        double sumSq = 0;
        for (int i = 0; i < embedding.Length; i++)
        {
            float value = embedding[i];
            if (!float.IsFinite(value))
                return false;
            sumSq += (double)value * value;
        }
        if (!(sumSq > 0) || !double.IsFinite(sumSq))
            return false;
        float inv = (float)(1d / Math.Sqrt(sumSq));
        for (int i = 0; i < embedding.Length; i++)
            embedding[i] *= inv;
        return true;
    }

    public static float CosineSimilarity(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2)
    {
        if (embedding1.Length == 0 || embedding1.Length != embedding2.Length)
            throw new ArgumentException($"Embedding dimensions mismatch: {embedding1.Length} vs {embedding2.Length}.");
        double dot = 0, norm1 = 0, norm2 = 0;
        for (int i = 0; i < embedding1.Length; i++)
        {
            double a = embedding1[i];
            double b = embedding2[i];
            dot += a * b;
            norm1 += a * a;
            norm2 += b * b;
        }
        if (!double.IsFinite(dot) || !double.IsFinite(norm1) || !double.IsFinite(norm2))
            throw new ArgumentException("Embeddings must contain only finite values.");
        if (norm1 <= 0 || norm2 <= 0)
            return 0f;
        return Math.Clamp((float)(dot / (Math.Sqrt(norm1) * Math.Sqrt(norm2))), -1f, 1f);
    }

    /// <summary>
    /// Computes the regularized cosine similarity between <c>x</c> and <c>u</c> after projecting out
    /// a known competitor axis <c>v</c>: <c>(s_xu - s_xv * s_uv) / (max(sqrt(1-s_xv^2), floor) * max(sqrt(1-s_uv^2), floor))</c>.
    /// The floor prevents random noise amplification when <c>|s_xv|</c> approaches 1.
    /// </summary>
    public static float RegularizedOrthogonalCosine(float similarityXU, float similarityXV, float similarityUV, float floor)
    {
        if (!float.IsFinite(similarityXU) || !float.IsFinite(similarityXV) || !float.IsFinite(similarityUV))
            return float.NaN;
        double safeFloor = Math.Clamp(floor, 0.25, 1.0);
        double residualX = Math.Sqrt(Math.Max(0d, 1d - (double)similarityXV * similarityXV));
        double residualU = Math.Sqrt(Math.Max(0d, 1d - (double)similarityUV * similarityUV));
        double denom = Math.Max(residualX, safeFloor) * Math.Max(residualU, safeFloor);
        double numerator = (double)similarityXU - (double)similarityXV * similarityUV;
        return Math.Clamp((float)(numerator / denom), -1f, 1f);
    }

    /// <summary>Equal-weight mean, L2-normalized. Returns an empty array when the mean is degenerate.</summary>
    public static float[] NormalizedMean(IReadOnlyList<float[]> embeddings)
    {
        ArgumentNullException.ThrowIfNull(embeddings);
        if (embeddings.Count == 0 || embeddings[0] is not { Length: > 0 } first)
            return [];
        int size = first.Length;
        var accumulated = new double[size];
        foreach (float[] embedding in embeddings)
        {
            if (embedding is null || embedding.Length != size)
                return [];
            for (int i = 0; i < size; i++)
                accumulated[i] += embedding[i];
        }
        return FinalizeNormalized(accumulated);
    }

    /// <summary>Quality-weighted L2-normalized embedding fusion across multiple observations.</summary>
    public static float[] WeightedNormalizedMean(ReadOnlySpan<float[]> embeddings, ReadOnlySpan<float> weights)
    {
        if (embeddings.IsEmpty || embeddings.Length != weights.Length)
            return [];
        int size = 0;
        for (int idx = 0; idx < embeddings.Length; idx++)
        {
            if (embeddings[idx] is { Length: > 0 } first)
            {
                size = first.Length;
                break;
            }
        }
        if (size <= 0)
            return [];
        Span<double> accumulated = size <= 512 ? stackalloc double[size] : new double[size];
        accumulated.Clear();
        double totalWeight = 0;
        for (int idx = 0; idx < embeddings.Length; idx++)
        {
            float[] embedding = embeddings[idx];
            float weight = weights[idx];
            if (embedding is null || embedding.Length != size || !float.IsFinite(weight) || weight <= 0f)
                continue;
            totalWeight += weight;
            for (int i = 0; i < size; i++)
                accumulated[i] += (double)embedding[i] * weight;
        }
        if (totalWeight <= 0)
            return [];
        return FinalizeNormalized(accumulated);
    }

    private static float[] FinalizeNormalized(ReadOnlySpan<double> accumulated)
    {
        double sumSq = 0;
        for (int i = 0; i < accumulated.Length; i++)
            sumSq += accumulated[i] * accumulated[i];
        if (!(sumSq > 0) || !double.IsFinite(sumSq))
            return [];
        double inverseNorm = 1d / Math.Sqrt(sumSq);
        var result = new float[accumulated.Length];
        for (int i = 0; i < accumulated.Length; i++)
            result[i] = (float)(accumulated[i] * inverseNorm);
        return result;
    }
}
