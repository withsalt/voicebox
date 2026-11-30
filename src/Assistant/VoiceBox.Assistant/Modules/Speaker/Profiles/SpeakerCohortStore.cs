using System.Text.Json;
using System.Text.Json.Serialization;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Profiles;

/// <summary>
/// Persistence for background impostor cohorts (<c>speaker-cohort-v1</c>) used by AS-Norm.
/// Provider type, sample rate, and embedding dimensions are validated fail-closed on load.
/// </summary>
internal static class SpeakerCohortStore
{
    public const int CurrentFormatVersion = 1;
    public const string CurrentSchema = "speaker-cohort-v1";
    private const int MaxCohortBytes = 4 * 1024 * 1024;
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public static SpeakerCohort Load(ISpeakerService service, string path, int topK)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        CohortDocument document = ReadDocument(path);
        if (document.FormatVersion != CurrentFormatVersion || !string.Equals(document.Schema, CurrentSchema, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"Speaker cohort '{path}' uses unsupported format version {document.FormatVersion} ('{document.Schema ?? "unknown"}'). " +
                $"Only {CurrentSchema} (format {CurrentFormatVersion}) is accepted.");
        }

        string serviceType = service.GetType().FullName ?? service.GetType().Name;
        if (!string.Equals(document.ServiceType, serviceType, StringComparison.Ordinal))
            throw new InvalidDataException($"Speaker cohort '{path}' was created for '{document.ServiceType}', current service is '{serviceType}'.");
        if (document.SampleRate != service.SampleRate)
            throw new InvalidDataException($"Speaker cohort '{path}' sample rate {document.SampleRate}Hz does not match {service.SampleRate}Hz.");
        if (document.EmbeddingSize != service.EmbeddingSize)
            throw new InvalidDataException($"Speaker cohort '{path}' embedding size {document.EmbeddingSize} does not match {service.EmbeddingSize}.");
        if (document.Embeddings is null || document.Embeddings.Count == 0)
            throw new InvalidDataException($"Speaker cohort '{path}' contains no embeddings.");

        var embeddings = new List<float[]>(document.Embeddings.Count);
        for (int i = 0; i < document.Embeddings.Count; i++)
        {
            string encoded = document.Embeddings[i] ?? string.Empty;
            embeddings.Add(SpeakerProfileStore.DecodeEmbedding(encoded, service.EmbeddingSize, $"{path}:cohort[{i}]"));
        }

        return new SpeakerCohort(embeddings, topK);
    }

    public static async Task SaveAsync(ISpeakerService service, string path, IReadOnlyList<float[]> embeddings, CancellationToken ct = default)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(embeddings);
        if (embeddings.Count == 0)
            throw new ArgumentException("Speaker cohort must contain at least one embedding.", nameof(embeddings));

        var encoded = new List<string>(embeddings.Count);
        for (int i = 0; i < embeddings.Count; i++)
        {
            float[] vector = embeddings[i] ?? throw new ArgumentException($"Cohort embedding at index {i} is null.", nameof(embeddings));
            SpeakerProfileStore.ValidateEmbedding(vector, service.EmbeddingSize, $"{path}:cohort[{i}]");
            encoded.Add(SpeakerProfileStore.EncodeEmbedding(vector));
        }

        string? directory = Path.GetDirectoryName(path);
        if (string.IsNullOrEmpty(directory))
            throw new InvalidOperationException($"Cannot resolve speaker cohort directory from '{path}'.");

        Directory.CreateDirectory(directory);
        string tempPath = Path.Combine(directory, $".{Path.GetFileName(path)}.{Guid.NewGuid():N}.tmp");
        var document = new CohortDocument
        {
            FormatVersion = CurrentFormatVersion,
            Schema = CurrentSchema,
            ServiceId = service.GetType().Name,
            ServiceType = service.GetType().FullName ?? service.GetType().Name,
            SampleRate = service.SampleRate,
            EmbeddingSize = service.EmbeddingSize,
            CreatedAt = DateTimeOffset.UtcNow,
            Embeddings = encoded,
        };
        try
        {
            await using (var stream = new FileStream(
                tempPath,
                FileMode.CreateNew,
                FileAccess.Write,
                FileShare.None,
                bufferSize: 4096,
                FileOptions.Asynchronous | FileOptions.WriteThrough))
            {
                await JsonSerializer.SerializeAsync(stream, document, JsonOptions, ct).ConfigureAwait(false);
                await stream.FlushAsync(ct).ConfigureAwait(false);
            }

            File.Move(tempPath, path, overwrite: true);
        }
        finally
        {
            try { File.Delete(tempPath); }
            catch { }
        }
    }

    private static CohortDocument ReadDocument(string path)
    {
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            if (stream.Length > MaxCohortBytes)
                throw new InvalidDataException($"Speaker cohort '{path}' is unexpectedly large ({stream.Length} bytes).");
            return JsonSerializer.Deserialize<CohortDocument>(stream, JsonOptions)
                ?? throw new InvalidDataException($"Speaker cohort '{path}' is empty.");
        }
        catch (FileNotFoundException ex)
        {
            throw new InvalidOperationException($"Speaker cohort file '{path}' was not found.", ex);
        }
        catch (DirectoryNotFoundException ex)
        {
            throw new InvalidOperationException($"Speaker cohort file '{path}' was not found.", ex);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Speaker cohort '{path}' is not valid JSON.", ex);
        }
    }

    private sealed class CohortDocument
    {
        public int FormatVersion { get; set; }
        public string? Schema { get; set; }
        public string? ServiceId { get; set; }
        public string? ServiceType { get; set; }
        public int SampleRate { get; set; }
        public int EmbeddingSize { get; set; }
        public DateTimeOffset CreatedAt { get; set; }
        public List<string>? Embeddings { get; set; }
    }
}
