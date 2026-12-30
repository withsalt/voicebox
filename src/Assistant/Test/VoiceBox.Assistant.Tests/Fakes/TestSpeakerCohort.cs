using System.Collections.Concurrent;
using VoiceBox.Assistant.Modules.Speaker.Policies;

namespace VoiceBox.Assistant.Tests.Fakes;

/// <summary>
/// Deterministic isotropic unit-sphere AS-Norm cohorts for unit tests. Generates and caches
/// binary VBXC cohort files per <c>(embeddingSize, modelDigest)</c> atomically so fake speaker
/// services satisfy fail-closed AS-Norm startup while remaining fast and deterministic.
/// </summary>
internal static class TestSpeakerCohort
{
    private const int DefaultSpeakerCount = 32;
    private const int DefaultTopK = 8;

    private static readonly ConcurrentDictionary<(int Dim, string Digest), Lazy<(SpeakerAsNormCohort Cohort, string Path)>> Cache = new();
    private static readonly string CacheDirectory = Path.Combine(AppContext.BaseDirectory, "tmp-tests", "cohorts", Environment.ProcessId.ToString());

    public static SpeakerAsNormCohort GetOrCreate(int embeddingSize, string? modelDigest = null) => GetOrCreateEntry(embeddingSize, modelDigest).Cohort;

    public static string GetOrCreatePath(int embeddingSize, string? modelDigest = null) => GetOrCreateEntry(embeddingSize, modelDigest).Path;

    private static (SpeakerAsNormCohort Cohort, string Path) GetOrCreateEntry(int embeddingSize, string? modelDigest)
    {
        string normalizedDigest = string.IsNullOrWhiteSpace(modelDigest) ? "unknown" : modelDigest.Trim().ToLowerInvariant();
        Lazy<(SpeakerAsNormCohort Cohort, string Path)> entry = Cache.GetOrAdd(
            (embeddingSize, normalizedDigest),
            static key => new Lazy<(SpeakerAsNormCohort Cohort, string Path)>(
                () => BuildEntry(key.Dim, key.Digest),
                LazyThreadSafetyMode.ExecutionAndPublication));
        return entry.Value;
    }

    private static (SpeakerAsNormCohort Cohort, string Path) BuildEntry(int dim, string digest)
    {
        var rng = new Random(unchecked(20261225 ^ (dim * 397)));
        var vectors = new List<float[]>(DefaultSpeakerCount);
        for (int i = 0; i < DefaultSpeakerCount; i++)
        {
            var vec = new float[dim];
            for (int d = 0; d < dim; d++)
                vec[d] = NextGaussian(rng);
            if (!SpeakerEmbeddingMath.TryNormalizeInPlace(vec))
                vec[0] = 1f;
            vectors.Add(vec);
        }

        string cohortId = $"test-isotropic-{dim}d";
        SpeakerAsNormCohort cohort = SpeakerAsNormCohort.CreateFromVectors(cohortId, digest, DefaultTopK, vectors);
        Directory.CreateDirectory(CacheDirectory);
        string digestTag = digest.Length > 12 ? digest[..12] : digest;
        string finalPath = Path.Combine(CacheDirectory, $"cohort-{dim}d-{digestTag}.bin");
        string tempPath = Path.Combine(CacheDirectory, $".cohort-{dim}d-{digestTag}.{Guid.NewGuid():N}.tmp");
        try
        {
            SpeakerAsNormCohort.SaveBinary(tempPath, cohort, useFloat16: false);
            File.Move(tempPath, finalPath, overwrite: true);
        }
        finally
        {
            try { File.Delete(tempPath); } catch { }
        }
        return (cohort, finalPath);
    }

    private static float NextGaussian(Random rng)
    {
        double u1 = Math.Max(1e-12, 1.0 - rng.NextDouble());
        double u2 = 1.0 - rng.NextDouble();
        return (float)(Math.Sqrt(-2.0 * Math.Log(u1)) * Math.Cos(2.0 * Math.PI * u2));
    }
}
