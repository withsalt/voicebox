using System.Buffers.Binary;
using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Text;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Policies;

/// <summary>
/// Model-bound L2-normalized background cohort (<c>VBXC</c> binary format) for Adaptive S-Norm
/// (AS-Norm). Validates model digest, embedding dimension, finiteness, and std floor on load, and
/// computes zero-allocation SIMD Top-K cohort statistics strictly on the inference worker thread.
/// </summary>
internal sealed class SpeakerAsNormCohort
{
    private const uint MagicBytes = 0x43584256; // "VBXC" little-endian
    private const ushort SupportedVersion = 1;
    private const ushort DTypeFloat16 = 1;
    private const ushort DTypeFloat32 = 2;
    private const int MaxCohortBytes = 16 * 1024 * 1024;
    private const int MaxStackTopK = 256;

    private readonly float[] _vectors; // Flat [Count * EmbeddingSize], unit L2-normalized
    private long _computeCount;

    private SpeakerAsNormCohort(string cohortId, string modelDigest, int count, int embeddingSize, int defaultTopK, float[] unitVectors)
    {
        CohortId = cohortId;
        ModelDigest = modelDigest;
        Count = count;
        EmbeddingSize = embeddingSize;
        DefaultTopK = defaultTopK;
        CohortVersion = $"{cohortId}:{modelDigest[..Math.Min(12, modelDigest.Length)]}";
        _vectors = unitVectors;
    }

    public string CohortId { get; }

    public string ModelDigest { get; }

    public string CohortVersion { get; }

    public int Count { get; }

    public int EmbeddingSize { get; }

    public int DefaultTopK { get; }

    /// <summary>Total number of cohort scans performed; used in tests to assert cache reuse without redundant scans.</summary>
    public long ComputeCount => Volatile.Read(ref _computeCount);

    public static SpeakerAsNormCohort CreateFromVectors(string cohortId, string modelDigest, int defaultTopK, IReadOnlyList<float[]> vectors)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(cohortId);
        ArgumentNullException.ThrowIfNull(vectors);
        if (vectors.Count < 2)
            throw new InvalidDataException($"AS-Norm cohort '{cohortId}' needs at least 2 speakers, got {vectors.Count}.");
        int dim = vectors[0]?.Length ?? 0;
        if (dim <= 0)
            throw new InvalidDataException($"AS-Norm cohort '{cohortId}' has invalid embedding dimension.");
        if (defaultTopK < 1 || defaultTopK > vectors.Count)
            throw new InvalidDataException($"AS-Norm cohort '{cohortId}' TopK {defaultTopK} must be within [1, {vectors.Count}].");

        var flat = new float[checked(vectors.Count * dim)];
        for (int i = 0; i < vectors.Count; i++)
        {
            float[] vec = vectors[i] ?? throw new InvalidDataException($"AS-Norm cohort '{cohortId}' vector #{i} is null.");
            if (vec.Length != dim)
                throw new InvalidDataException($"AS-Norm cohort '{cohortId}' vector #{i} dim {vec.Length} != {dim}.");
            Span<float> dest = flat.AsSpan(i * dim, dim);
            vec.CopyTo(dest);
            if (!SpeakerEmbeddingMath.TryNormalizeInPlace(dest))
                throw new InvalidDataException($"AS-Norm cohort '{cohortId}' vector #{i} is zero or contains non-finite values.");
        }

        string digest = string.IsNullOrWhiteSpace(modelDigest) ? "unknown" : modelDigest.Trim().ToLowerInvariant();
        return new SpeakerAsNormCohort(cohortId.Trim(), digest, vectors.Count, dim, defaultTopK, flat);
    }

    public static bool TryLoad(string path, int expectedEmbeddingSize, string? expectedModelDigest, out SpeakerAsNormCohort? cohort, out string? error)
    {
        cohort = null;
        error = null;
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
        {
            error = $"Cohort file not found: '{path}'.";
            return false;
        }

        try
        {
            byte[] bytes = ReadBoundedBytes(path);
            cohort = ParseBinary(bytes, expectedEmbeddingSize, expectedModelDigest, path);
            return true;
        }
        catch (Exception ex) when (ex is IOException or InvalidDataException or UnauthorizedAccessException)
        {
            error = ex.Message;
            return false;
        }
    }

    public static void SaveBinary(string path, SpeakerAsNormCohort cohort, bool useFloat16 = true)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(cohort);

        byte[] idBytes = Encoding.UTF8.GetBytes(cohort.CohortId);
        byte[] digestBytes = Encoding.UTF8.GetBytes(cohort.ModelDigest);
        ushort dtype = useFloat16 ? DTypeFloat16 : DTypeFloat32;
        int elemSize = useFloat16 ? sizeof(ushort) : sizeof(float);
        int headerSize = 4 + 2 + 2 + 4 + 4 + 4 + 4 + 4 + 4 + idBytes.Length + 4 + digestBytes.Length;
        var output = new byte[checked(headerSize + cohort.Count * cohort.EmbeddingSize * elemSize)];
        Span<byte> span = output;
        int pos = 0;

        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(pos, 4), MagicBytes); pos += 4;
        BinaryPrimitives.WriteUInt16LittleEndian(span.Slice(pos, 2), SupportedVersion); pos += 2;
        BinaryPrimitives.WriteUInt16LittleEndian(span.Slice(pos, 2), dtype); pos += 2;
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(pos, 4), (uint)cohort.Count); pos += 4;
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(pos, 4), (uint)cohort.EmbeddingSize); pos += 4;
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(pos, 4), (uint)cohort.DefaultTopK); pos += 4;
        BinaryPrimitives.WriteSingleLittleEndian(span.Slice(pos, 4), 0f); pos += 4;
        BinaryPrimitives.WriteSingleLittleEndian(span.Slice(pos, 4), 0f); pos += 4;
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(pos, 4), (uint)idBytes.Length); pos += 4;
        idBytes.CopyTo(span.Slice(pos, idBytes.Length)); pos += idBytes.Length;
        BinaryPrimitives.WriteUInt32LittleEndian(span.Slice(pos, 4), (uint)digestBytes.Length); pos += 4;
        digestBytes.CopyTo(span.Slice(pos, digestBytes.Length)); pos += digestBytes.Length;

        for (int i = 0; i < cohort._vectors.Length; i++)
        {
            if (useFloat16)
            {
                BinaryPrimitives.WriteHalfLittleEndian(span.Slice(pos, 2), (Half)cohort._vectors[i]);
                pos += 2;
            }
            else
            {
                BinaryPrimitives.WriteSingleLittleEndian(span.Slice(pos, 4), cohort._vectors[i]);
                pos += 4;
            }
        }

        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
        File.WriteAllBytes(path, output);
    }

    public bool TryComputeBankStats(SpeakerPrototypeBank bank, int topKOverride, float minStd, out SpeakerAsNormBankStats? bankStats)
    {
        bankStats = null;
        if (bank is null || !bank.IsUsable || bank.Centroid.Length != EmbeddingSize)
            return false;

        if (!TryComputeStats(bank.Centroid, topKOverride, minStd, out SpeakerAsNormStats centroidStats))
            return false;

        var protoStats = new SpeakerAsNormStats[bank.Prototypes.Count];
        for (int i = 0; i < bank.Prototypes.Count; i++)
        {
            float[] emb = bank.Prototypes[i].Embedding;
            if (emb.Length != EmbeddingSize || !TryComputeStats(emb, topKOverride, minStd, out protoStats[i]))
                return false;
        }

        bankStats = new SpeakerAsNormBankStats(centroidStats, protoStats, CohortVersion);
        return true;
    }

    /// <summary>
    /// Computes Top-K cohort mean and population standard deviation for one L2-normalized embedding
    /// with zero heap allocation (when Top-K &lt;= 256). Returns false when non-finite or below <paramref name="minStd"/>.
    /// </summary>
    public bool TryComputeStats(ReadOnlySpan<float> unitEmbedding, int topKOverride, float minStd, out SpeakerAsNormStats stats)
    {
        stats = default;
        if (unitEmbedding.Length != EmbeddingSize || !float.IsFinite(minStd) || minStd <= 0f)
            return false;

        int k = topKOverride > 0 ? Math.Min(topKOverride, Count) : DefaultTopK;
        if (k < 2 || k > Count)
            return false;

        Interlocked.Increment(ref _computeCount);

        Span<float> top = k <= MaxStackTopK ? stackalloc float[k] : new float[k];
        int filled = 0;
        int minIdx = 0;
        float minVal = float.PositiveInfinity;

        int dim = EmbeddingSize;
        ReadOnlySpan<float> matrix = _vectors;
        for (int row = 0; row < Count; row++)
        {
            float sim = DotClamped(unitEmbedding, matrix.Slice(row * dim, dim));
            if (!float.IsFinite(sim))
                return false;

            if (filled < k)
            {
                top[filled] = sim;
                if (sim < minVal)
                {
                    minVal = sim;
                    minIdx = filled;
                }
                filled++;
            }
            else if (sim > minVal)
            {
                top[minIdx] = sim;
                minVal = top[0];
                minIdx = 0;
                for (int j = 1; j < k; j++)
                {
                    if (top[j] < minVal)
                    {
                        minVal = top[j];
                        minIdx = j;
                    }
                }
            }
        }

        double sum = 0;
        for (int i = 0; i < k; i++)
            sum += top[i];
        double mean = sum / k;
        double varSum = 0;
        for (int i = 0; i < k; i++)
        {
            double diff = top[i] - mean;
            varSum += diff * diff;
        }
        double std = Math.Sqrt(Math.Max(0d, varSum / k));
        if (!double.IsFinite(mean) || !double.IsFinite(std) || std < minStd)
            return false;

        stats = new SpeakerAsNormStats((float)mean, (float)std, CohortVersion);
        return true;
    }

    private static float DotClamped(ReadOnlySpan<float> a, ReadOnlySpan<float> b)
    {
        float dot = 0f;
        int i = 0;
        int len = a.Length;
        ref float refA = ref MemoryMarshal.GetReference(a);
        ref float refB = ref MemoryMarshal.GetReference(b);
        if (Vector.IsHardwareAccelerated && len >= Vector<float>.Count)
        {
            Vector<float> acc = Vector<float>.Zero;
            int step = Vector<float>.Count;
            int limit = len - step;
            for (; i <= limit; i += step)
                acc += Vector.LoadUnsafe(ref refA, (nuint)i) * Vector.LoadUnsafe(ref refB, (nuint)i);
            dot = Vector.Sum(acc);
        }

        for (; i < len; i++)
            dot += Unsafe.Add(ref refA, i) * Unsafe.Add(ref refB, i);

        return float.IsFinite(dot) ? Math.Clamp(dot, -1f, 1f) : float.NaN;
    }

    private static byte[] ReadBoundedBytes(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        if (stream.Length < 36 || stream.Length > MaxCohortBytes)
            throw new InvalidDataException($"AS-Norm cohort '{path}' has invalid file size ({stream.Length} bytes).");
        var bytes = new byte[stream.Length];
        stream.ReadExactly(bytes);
        return bytes;
    }

    private static SpeakerAsNormCohort ParseBinary(byte[] bytes, int expectedEmbeddingSize, string? expectedModelDigest, string source)
    {
        ReadOnlySpan<byte> span = bytes;
        int pos = 0;
        if (BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(pos, 4)) != MagicBytes)
            throw new InvalidDataException($"AS-Norm cohort '{source}' has invalid magic header.");
        pos += 4;

        ushort version = BinaryPrimitives.ReadUInt16LittleEndian(span.Slice(pos, 2)); pos += 2;
        if (version != SupportedVersion)
            throw new InvalidDataException($"AS-Norm cohort '{source}' version {version} is unsupported.");

        ushort dtype = BinaryPrimitives.ReadUInt16LittleEndian(span.Slice(pos, 2)); pos += 2;
        if (dtype is not (DTypeFloat16 or DTypeFloat32))
            throw new InvalidDataException($"AS-Norm cohort '{source}' dtype {dtype} is unsupported.");

        int count = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(pos, 4))); pos += 4;
        int dim = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(pos, 4))); pos += 4;
        int topK = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(pos, 4))); pos += 4;
        pos += 8; // default mean & std metadata floats

        if (count < 2)
            throw new InvalidDataException($"AS-Norm cohort '{source}' count {count} must be >= 2.");
        if (dim != expectedEmbeddingSize)
            throw new InvalidDataException($"AS-Norm cohort '{source}' dim {dim} does not match model dim {expectedEmbeddingSize}.");
        if (topK < 2 || topK > count)
            throw new InvalidDataException($"AS-Norm cohort '{source}' TopK {topK} is out of range [2, {count}].");

        string cohortId = ReadLengthPrefixedUtf8(span, ref pos, source, "cohortId");
        string modelDigest = ReadLengthPrefixedUtf8(span, ref pos, source, "modelDigest").Trim().ToLowerInvariant();
        if (string.IsNullOrWhiteSpace(cohortId))
            throw new InvalidDataException($"AS-Norm cohort '{source}' has empty cohortId.");

        if (!string.IsNullOrWhiteSpace(expectedModelDigest)
            && !string.Equals(expectedModelDigest, "unknown", StringComparison.OrdinalIgnoreCase)
            && !string.Equals(modelDigest, expectedModelDigest, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"AS-Norm cohort '{source}' model digest '{modelDigest}' does not match active model digest '{expectedModelDigest}'.");
        }

        int elemSize = dtype == DTypeFloat16 ? sizeof(ushort) : sizeof(float);
        long expectedPayloadBytes = (long)count * dim * elemSize;
        if (span.Length - pos != expectedPayloadBytes)
            throw new InvalidDataException($"AS-Norm cohort '{source}' payload length {span.Length - pos} != expected {expectedPayloadBytes}.");

        var flat = new float[checked(count * dim)];
        for (int i = 0; i < flat.Length; i++)
        {
            float value = dtype == DTypeFloat16
                ? (float)BinaryPrimitives.ReadHalfLittleEndian(span.Slice(pos, 2))
                : BinaryPrimitives.ReadSingleLittleEndian(span.Slice(pos, 4));
            pos += elemSize;
            if (!float.IsFinite(value))
                throw new InvalidDataException($"AS-Norm cohort '{source}' contains non-finite values.");
            flat[i] = value;
        }

        for (int row = 0; row < count; row++)
        {
            if (!SpeakerEmbeddingMath.TryNormalizeInPlace(flat.AsSpan(row * dim, dim)))
                throw new InvalidDataException($"AS-Norm cohort '{source}' speaker #{row} is degenerate (zero norm).");
        }

        return new SpeakerAsNormCohort(cohortId, string.IsNullOrWhiteSpace(modelDigest) ? "unknown" : modelDigest, count, dim, topK, flat);
    }

    private static string ReadLengthPrefixedUtf8(ReadOnlySpan<byte> span, ref int pos, string source, string fieldName)
    {
        if (pos + 4 > span.Length)
            throw new InvalidDataException($"AS-Norm cohort '{source}' truncated while reading {fieldName} length.");
        int len = checked((int)BinaryPrimitives.ReadUInt32LittleEndian(span.Slice(pos, 4)));
        pos += 4;
        if (len < 0 || len > 512 || pos + len > span.Length)
            throw new InvalidDataException($"AS-Norm cohort '{source}' has invalid {fieldName} length {len}.");
        string text = Encoding.UTF8.GetString(span.Slice(pos, len));
        pos += len;
        return text;
    }
}
