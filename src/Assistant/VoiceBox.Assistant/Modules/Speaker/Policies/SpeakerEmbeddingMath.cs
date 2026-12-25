using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Pure linear-algebra helpers for speaker embeddings: finite validation, cosine similarity,
/// equal/weighted L2-normalized fusion, and regularized orthogonal subspace projection.
/// </summary>
public static class SpeakerEmbeddingMath
{
    public static bool IsFiniteNonZero(ReadOnlySpan<float> embedding)
    {
        double sumSq = SumOfSquares(embedding);
        return double.IsFinite(sumSq) && sumSq > 0;
    }

    public static bool TryNormalizeInPlace(Span<float> embedding)
    {
        double sumSq = SumOfSquares(embedding);
        if (!(sumSq > 0) || !double.IsFinite(sumSq))
            return false;
        double invDouble = 1d / Math.Sqrt(sumSq);
        float inv = (float)invDouble;
        if (!float.IsNormal(inv))
        {
            for (int j = 0; j < embedding.Length; j++)
                embedding[j] = (float)(embedding[j] * invDouble);
            return true;
        }

        int i = 0;
        int len = embedding.Length;
        ref float dstRef = ref MemoryMarshal.GetReference(embedding);
        if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            int step = Vector<float>.Count;
            Vector<float> vInv = new(inv);
            int limit = len - step;
            for (; i <= limit; i += step)
                Vector.StoreUnsafe(Vector.LoadUnsafe(ref dstRef, (nuint)i) * vInv, ref dstRef, (nuint)i);
        }
        for (; i < len; i++)
            Unsafe.Add(ref dstRef, i) *= inv;
        return true;
    }

    public static float CosineSimilarity(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2)
    {
        if (embedding1.Length == 0 || embedding1.Length != embedding2.Length)
            throw new ArgumentException($"Embedding dimensions mismatch: {embedding1.Length} vs {embedding2.Length}.");

        double dot = 0, norm1 = 0, norm2 = 0;
        int i = 0;
        int len = embedding1.Length;
        ref float ref1 = ref MemoryMarshal.GetReference(embedding1);
        ref float ref2 = ref MemoryMarshal.GetReference(embedding2);
        if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            Vector<double> dotLo = Vector<double>.Zero, dotHi = Vector<double>.Zero;
            Vector<double> n1Lo = Vector<double>.Zero, n1Hi = Vector<double>.Zero;
            Vector<double> n2Lo = Vector<double>.Zero, n2Hi = Vector<double>.Zero;
            int step = Vector<float>.Count;
            int limit = len - step;
            for (; i <= limit; i += step)
            {
                Vector<float> v1 = Vector.LoadUnsafe(ref ref1, (nuint)i);
                Vector<float> v2 = Vector.LoadUnsafe(ref ref2, (nuint)i);
                Vector.Widen(v1, out Vector<double> aLo, out Vector<double> aHi);
                Vector.Widen(v2, out Vector<double> bLo, out Vector<double> bHi);
                dotLo += aLo * bLo;
                dotHi += aHi * bHi;
                n1Lo += aLo * aLo;
                n1Hi += aHi * aHi;
                n2Lo += bLo * bLo;
                n2Hi += bHi * bHi;
            }
            dot = Vector.Sum(dotLo + dotHi);
            norm1 = Vector.Sum(n1Lo + n1Hi);
            norm2 = Vector.Sum(n2Lo + n2Hi);
        }

        for (; i < len; i++)
        {
            double a = Unsafe.Add(ref ref1, i);
            double b = Unsafe.Add(ref ref2, i);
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
    /// Projects unit <paramref name="vector"/> onto the subspace orthogonal to unit <paramref name="axis"/>
    /// (<c>r = vector - cosine * axis</c>), writing the unit-normalized residual into <paramref name="destination"/>
    /// and returning its pre-normalization L2 norm. Returns false when the residual is degenerate.
    /// </summary>
    internal static bool TryComputeOrthogonalResidual(
        ReadOnlySpan<float> vector,
        ReadOnlySpan<float> axis,
        float cosine,
        Span<float> destination,
        out float residualNorm)
    {
        residualNorm = 0f;
        int len = vector.Length;
        if (len == 0 || axis.Length != len || destination.Length != len || !float.IsFinite(cosine))
            return false;

        double c = Math.Clamp(cosine, -1.0, 1.0);
        double sumSq = 0;
        for (int i = 0; i < len; i++)
        {
            double v = vector[i] - c * axis[i];
            if (!double.IsFinite(v))
                return false;
            destination[i] = (float)v;
            sumSq += v * v;
        }

        double norm = Math.Sqrt(sumSq);
        if (!double.IsFinite(norm) || norm < 1e-4)
            return false;

        residualNorm = (float)norm;
        double inv = 1.0 / norm;
        for (int i = 0; i < len; i++)
            destination[i] = (float)(destination[i] * inv);
        return true;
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
        int size = ResolveEmbeddingSize(embeddings, weights);
        if (size <= 0)
            return [];
        var result = new float[size];
        return TryWeightedNormalizedMean(embeddings, weights, result) ? result : [];
    }

    /// <summary>Zero-allocation quality-weighted L2-normalized embedding fusion into <paramref name="destination"/>.</summary>
    internal static bool TryWeightedNormalizedMean(ReadOnlySpan<float[]> embeddings, ReadOnlySpan<float> weights, Span<float> destination)
    {
        int size = destination.Length;
        if (size <= 0 || embeddings.IsEmpty || embeddings.Length != weights.Length)
            return false;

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
            return false;

        return TryFinalizeNormalized(accumulated, destination);
    }

    private static int ResolveEmbeddingSize(ReadOnlySpan<float[]> embeddings, ReadOnlySpan<float> weights)
    {
        if (embeddings.IsEmpty || embeddings.Length != weights.Length)
            return 0;
        for (int idx = 0; idx < embeddings.Length; idx++)
        {
            if (embeddings[idx] is { Length: > 0 } first)
                return first.Length;
        }
        return 0;
    }

    private static double SumOfSquares(ReadOnlySpan<float> values)
    {
        double sumSq = 0;
        int i = 0;
        int len = values.Length;
        ref float srcRef = ref MemoryMarshal.GetReference(values);
        if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            Vector<double> accLo = Vector<double>.Zero;
            Vector<double> accHi = Vector<double>.Zero;
            int step = Vector<float>.Count;
            int limit = len - step;
            for (; i <= limit; i += step)
            {
                Vector<float> v = Vector.LoadUnsafe(ref srcRef, (nuint)i);
                Vector.Widen(v, out Vector<double> lo, out Vector<double> hi);
                accLo += lo * lo;
                accHi += hi * hi;
            }
            sumSq = Vector.Sum(accLo + accHi);
        }
        for (; i < len; i++)
        {
            double value = Unsafe.Add(ref srcRef, i);
            sumSq += value * value;
        }
        return sumSq;
    }

    private static float[] FinalizeNormalized(ReadOnlySpan<double> accumulated)
    {
        var result = new float[accumulated.Length];
        return TryFinalizeNormalized(accumulated, result) ? result : [];
    }

    private static bool TryFinalizeNormalized(ReadOnlySpan<double> accumulated, Span<float> destination)
    {
        double sumSq = 0;
        for (int i = 0; i < accumulated.Length; i++)
            sumSq += accumulated[i] * accumulated[i];
        if (!(sumSq > 0) || !double.IsFinite(sumSq))
            return false;
        double inverseNorm = 1d / Math.Sqrt(sumSq);
        for (int i = 0; i < accumulated.Length; i++)
            destination[i] = (float)(accumulated[i] * inverseNorm);
        return true;
    }
}
