using System.Buffers.Binary;
using System.Text.Json;
using System.Text.Json.Serialization;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Profiles;

/// <summary>
/// Per-user speaker profile persistence. Reads and writes strictly <c>speaker-profile-v4</c>
/// (format 9) for true causal streaming encoders with isolated DTD conditioning embedding.
/// Preserves backups before overwriting higher-version or unreadable files.
/// </summary>
internal static class SpeakerProfileStore
{
    public const int CurrentFormatVersion = 9;
    public const string CurrentSchema = "speaker-profile-v4";
    private const int MaxProfileBytes = 512 * 1024;
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public static SpeakerProfile Load(ISpeakerService service, string path, string? expectedSpeakerId = null)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        SpeakerProfile profile = Decode(ReadDocument(path), service, path);
        if (expectedSpeakerId is not null && !string.Equals(profile.SpeakerId, expectedSpeakerId, StringComparison.Ordinal))
            throw new InvalidDataException($"Speaker profile '{path}' belongs to '{profile.SpeakerId}', expected '{expectedSpeakerId}'.");
        return profile;
    }

    public static async Task SaveAsync(
        ISpeakerService service,
        string path,
        SpeakerProfile profile,
        CancellationToken ct = default,
        bool forceCorruptBackup = false)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);
        ArgumentNullException.ThrowIfNull(profile);
        ValidateProfileForProvider(profile, service, path);

        string fullPath = Path.GetFullPath(path);
        string? directory = Path.GetDirectoryName(fullPath);
        if (string.IsNullOrEmpty(directory))
            throw new InvalidOperationException($"Cannot resolve speaker profile directory from '{path}'.");

        Directory.CreateDirectory(directory);
        PreserveExistingBackupIfNeeded(fullPath, forceCorruptBackup);

        string tempPath = Path.Combine(directory, $".{Path.GetFileName(fullPath)}.{Guid.NewGuid():N}.tmp");
        ProfileDocument document = Encode(profile);
        try
        {
            const FileOptions writeOpts = FileOptions.Asynchronous | FileOptions.WriteThrough;
            await using (var stream = new FileStream(tempPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, bufferSize: 4096, writeOpts))
            {
                await JsonSerializer.SerializeAsync(stream, document, JsonOptions, ct).ConfigureAwait(false);
                await stream.FlushAsync(ct).ConfigureAwait(false);
            }

            File.Move(tempPath, fullPath, overwrite: true);
        }
        finally
        {
            try { File.Delete(tempPath); }
            catch { }
        }
    }

    /// <summary>Peeks the format version and schema of an existing profile file without validating embeddings.</summary>
    public static bool TryPeekProfileVersion(string path, out int formatVersion, out string? schema)
    {
        formatVersion = 0;
        schema = null;
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            return false;

        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            if (stream.Length is <= 0 or > MaxProfileBytes)
                return false;
            using JsonDocument doc = JsonDocument.Parse(stream);
            JsonElement root = doc.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                return false;
            if (root.TryGetProperty("formatVersion", out JsonElement ver) && ver.TryGetInt32(out int v))
                formatVersion = v;
            if (root.TryGetProperty("schema", out JsonElement sch) && sch.ValueKind == JsonValueKind.String)
                schema = sch.GetString();
            return formatVersion > 0 || schema is not null;
        }
        catch
        {
            return false;
        }
    }

    /// <summary>Copies an unreadable/corrupt profile file aside to <c>.corrupt.bak</c> before overwriting.</summary>
    public static string? PreserveCorruptBackup(string path)
    {
        if (string.IsNullOrWhiteSpace(path) || !File.Exists(path))
            return null;

        string fullPath = Path.GetFullPath(path);
        return CopyToUniqueBackup(fullPath, "corrupt");
    }

    /// <summary>
    /// Selects the exact front-end variant and verifies every bank the requested purposes need.
    /// Fails closed when the matching variant or any required bank is missing.
    /// </summary>
    public static SpeakerProfileVariant RequireVariant(
        SpeakerProfile profile,
        SpeakerCaptureDescriptor descriptor,
        IReadOnlyCollection<SpeakerPurposeBank> requiredBanks,
        string source)
    {
        ArgumentNullException.ThrowIfNull(profile);
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(requiredBanks);
        SpeakerProfileVariant? variant = profile.FindVariant(descriptor.FrontendFingerprint);
        if (variant is null)
        {
            string available = string.Join("; ", profile.Variants.Select(static v => v.FrontendFingerprint));
            throw new InvalidOperationException(
                $"Speaker profile '{source}' (user '{profile.SpeakerId}') has no variant for acoustic front end " +
                $"'{descriptor.FrontendFingerprint}'. Available: {available}. Re-enroll user '{profile.SpeakerId}' on the current AEC/APM configuration.");
        }
        if (!string.Equals(variant.TapId, descriptor.TapId, StringComparison.Ordinal))
            throw new InvalidOperationException($"Speaker profile '{source}' variant uses tap '{variant.TapId}', current tap is '{descriptor.TapId}'.");

        foreach (SpeakerPurposeBank bank in requiredBanks)
        {
            if (!variant.TryGetBank(bank, out SpeakerPrototypeBank? value) || !value.IsUsable)
            {
                throw new InvalidOperationException(
                    $"Speaker profile '{source}' (user '{profile.SpeakerId}') variant '{variant.VariantId}' has no usable '{bank}' bank. " +
                    "Complete the corresponding enrollment before enabling this purpose.");
            }
        }

        return variant;
    }

    public static SpeakerProfileProvider DescribeProvider(ISpeakerService service)
    {
        ArgumentNullException.ThrowIfNull(service);
        if (service is not IStreamingSpeakerService enc)
            throw new NotSupportedException($"SpeakerProfileStore requires an IStreamingSpeakerService implementation, got '{service.GetType().Name}'.");
        string digest = !string.IsNullOrWhiteSpace(service.ModelDigest) ? service.ModelDigest.Trim().ToLowerInvariant() : SpeakerCaptureDescriptor.Unknown;
        return new SpeakerProfileProvider(
            ServiceId: service.GetType().Name,
            ServiceType: service.GetType().FullName ?? service.GetType().Name,
            ModelDigest: digest,
            SampleRate: service.SampleRate,
            EmbeddingDimension: service.EmbeddingDimension,
            ChunkSamples: enc.StreamingChunkSamples,
            StepSamples: enc.StepSamples);
    }

    private static void PreserveExistingBackupIfNeeded(string fullPath, bool forceCorruptBackup)
    {
        if (!File.Exists(fullPath))
            return;
        if (!TryPeekProfileVersion(fullPath, out int existingVersion, out string? existingSchema))
        {
            CopyToUniqueBackup(fullPath, "corrupt");
            return;
        }
        if (existingVersion > CurrentFormatVersion)
        {
            CopyToUniqueBackup(fullPath, $"v{existingVersion}");
            return;
        }
        if (forceCorruptBackup || existingVersion != CurrentFormatVersion || !string.Equals(existingSchema, CurrentSchema, StringComparison.Ordinal))
            CopyToUniqueBackup(fullPath, "corrupt");
    }

    private static string CopyToUniqueBackup(string fullPath, string label)
    {
        string backupPath = $"{fullPath}.{label}.bak";
        if (File.Exists(backupPath))
            backupPath = $"{fullPath}.{label}.{DateTimeOffset.UtcNow:yyyyMMddHHmmssfff}.{Guid.NewGuid().ToString("N")[..8]}.bak";
        File.Copy(fullPath, backupPath, overwrite: false);
        return backupPath;
    }

    private static void ValidateProfileForProvider(SpeakerProfile profile, ISpeakerService service, string path)
    {
        if (!ConversationUser.IsValidUserId(profile.SpeakerId))
            throw new InvalidDataException($"Speaker profile '{path}' has invalid speakerId '{profile.SpeakerId}'.");
        if (service is not IStreamingSpeakerService enc)
            throw new NotSupportedException($"SpeakerProfileStore requires an IStreamingSpeakerService implementation, got '{service.GetType().Name}'.");

        SpeakerProfileProvider provider = profile.Provider ?? throw new InvalidDataException($"Speaker profile '{path}' has no provider section.");
        string serviceType = service.GetType().FullName ?? service.GetType().Name;
        if (!string.Equals(provider.ServiceType, serviceType, StringComparison.Ordinal))
            throw new InvalidDataException($"Speaker profile '{path}' was created for '{provider.ServiceType}', current service is '{serviceType}'.");
        if (HasKnownDigest(service.ModelDigest) && !string.Equals(provider.ModelDigest, service.ModelDigest, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"Speaker profile '{path}' model digest '{provider.ModelDigest}' does not match active service digest '{service.ModelDigest}'.");
        }
        if (provider.SampleRate != service.SampleRate)
            throw new InvalidDataException($"Speaker profile '{path}' sample rate {provider.SampleRate}Hz does not match {service.SampleRate}Hz.");
        if (provider.EmbeddingDimension != service.EmbeddingDimension)
            throw new InvalidDataException($"Speaker profile '{path}' embedding size {provider.EmbeddingDimension} does not match {service.EmbeddingDimension}.");
        if (provider.ChunkSamples <= 0 || provider.StepSamples != enc.StepSamples)
        {
            throw new InvalidDataException(
                $"Speaker profile '{path}' was created for {provider.ChunkSamples}/{provider.StepSamples} chunk/step samples; " +
                $"current service step is {enc.StepSamples}.");
        }
        if (profile.Variants is null || profile.Variants.Count == 0)
            throw new InvalidDataException($"Speaker profile '{path}' has no front-end variants.");
        if (profile.Variants.Count > SpeakerProfile.MaxVariants)
            throw new InvalidDataException($"Speaker profile '{path}' has more than {SpeakerProfile.MaxVariants} variants.");

        var fingerprints = new HashSet<string>(StringComparer.Ordinal);
        foreach (SpeakerProfileVariant variant in profile.Variants)
        {
            if (variant is null)
                throw new InvalidDataException($"Speaker profile '{path}' contains a null variant entry.");
            if (string.IsNullOrWhiteSpace(variant.FrontendFingerprint)
                || string.IsNullOrWhiteSpace(variant.TapId)
                || string.IsNullOrWhiteSpace(variant.VariantId))
            {
                throw new InvalidDataException($"Speaker profile '{path}' has a variant without identity fields.");
            }
            if (!fingerprints.Add(variant.FrontendFingerprint))
                throw new InvalidDataException($"Speaker profile '{path}' has duplicate variant '{variant.FrontendFingerprint}'.");
            if (variant.Banks is null || variant.Banks.Count == 0)
                throw new InvalidDataException($"Speaker profile '{path}' variant '{variant.VariantId}' has no banks.");

            foreach ((SpeakerPurposeBank bankKind, SpeakerPrototypeBank bank) in variant.Banks)
            {
                if (bank is null || bank.Centroid is null || bank.Prototypes is null)
                    throw new InvalidDataException($"Speaker profile '{path}' bank '{bankKind}' is incomplete.");
                ValidateEmbedding(bank.Centroid, provider.EmbeddingDimension, $"{path}:{variant.VariantId}:{bankKind}:centroid");
                if (bank.Prototypes.Count < SpeakerPrototypeBank.MinPrototypes || bank.Prototypes.Count > SpeakerPrototypeBank.MaxPrototypes)
                {
                    int minP = SpeakerPrototypeBank.MinPrototypes;
                    int maxP = SpeakerPrototypeBank.MaxPrototypes;
                    throw new InvalidDataException($"Speaker profile '{path}' bank '{bankKind}' requires {minP}..{maxP} prototypes.");
                }
                foreach (SpeakerPrototype prototype in bank.Prototypes)
                {
                    if (prototype is null || prototype.Embedding is null)
                        throw new InvalidDataException($"Speaker profile '{path}' bank '{bankKind}' contains a null prototype.");
                    ValidateEmbedding(prototype.Embedding, provider.EmbeddingDimension, $"{path}:{variant.VariantId}:{bankKind}:{prototype.Id}");
                }
            }

            if (variant.ConditioningEmbedding is not null)
                ValidateEmbedding(variant.ConditioningEmbedding, provider.EmbeddingDimension, $"{path}:{variant.VariantId}:conditioningEmbedding");
        }
    }

    private static bool HasKnownDigest(string? digest)
        => !string.IsNullOrWhiteSpace(digest) && !string.Equals(digest, SpeakerCaptureDescriptor.Unknown, StringComparison.OrdinalIgnoreCase);

    private static ProfileDocument ReadDocument(string path)
    {
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            if (stream.Length > MaxProfileBytes)
                throw new InvalidDataException($"Speaker profile '{path}' is unexpectedly large ({stream.Length} bytes).");
            return JsonSerializer.Deserialize<ProfileDocument>(stream, JsonOptions)
                ?? throw new InvalidDataException($"Speaker profile '{path}' is empty.");
        }
        catch (FileNotFoundException ex)
        {
            throw new InvalidOperationException($"未找到用户声纹 profile '{path}'。请在启动 VoiceAssistant 前完成说话人注册。", ex);
        }
        catch (DirectoryNotFoundException ex)
        {
            throw new InvalidOperationException($"未找到用户声纹 profile '{path}'。请在启动 VoiceAssistant 前完成说话人注册。", ex);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Speaker profile '{path}' is not valid JSON.", ex);
        }
    }

    private static SpeakerProfile Decode(ProfileDocument document, ISpeakerService service, string path)
    {
        bool isCurrent = document.FormatVersion == CurrentFormatVersion && string.Equals(document.Schema, CurrentSchema, StringComparison.Ordinal);
        if (!isCurrent)
        {
            throw new InvalidDataException(
                $"Speaker profile '{path}' uses unsupported format version {document.FormatVersion} ('{document.Schema ?? "unknown"}'). " +
                $"Only {CurrentSchema} (format {CurrentFormatVersion}) is supported; please re-enroll the user.");
        }
        if (document.Provider is null)
            throw new InvalidDataException($"Speaker profile '{path}' has no provider section.");

        var provider = new SpeakerProfileProvider(
            document.Provider.ServiceId ?? string.Empty,
            document.Provider.ServiceType ?? string.Empty,
            string.IsNullOrWhiteSpace(document.Provider.ModelDigest) ? SpeakerCaptureDescriptor.Unknown : document.Provider.ModelDigest,
            document.Provider.SampleRate,
            document.Provider.EmbeddingDimension,
            document.Provider.ChunkSamples,
            document.Provider.StepSamples);

        var variants = new List<SpeakerProfileVariant>();
        foreach (VariantDocument variant in document.Variants ?? [])
        {
            if (variant is null)
                throw new InvalidDataException($"Speaker profile '{path}' contains a null variant entry.");
            var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>();
            if (variant.Banks is not null)
            {
                foreach ((string name, BankDocument bank) in variant.Banks)
                {
                    SpeakerPurposeBank kind = ParseBank(name, path);
                    if (bank is null || bank.Centroid is null)
                        throw new InvalidDataException($"Speaker profile '{path}' bank '{name}' has no centroid.");
                    var prototypes = new List<SpeakerPrototype>();
                    foreach (PrototypeDocument prototype in bank.Prototypes ?? [])
                    {
                        if (prototype is null)
                            throw new InvalidDataException($"Speaker profile '{path}' bank '{name}' contains a null prototype.");
                        prototypes.Add(new SpeakerPrototype(
                            prototype.Id ?? string.Empty,
                            DecodeEmbedding(prototype.Embedding ?? string.Empty, provider.EmbeddingDimension, $"{path}:{name}:{prototype.Id}"),
                            prototype.Quality));
                    }
                    float[] centroid = DecodeEmbedding(bank.Centroid, provider.EmbeddingDimension, $"{path}:{name}:centroid");
                    banks[kind] = new SpeakerPrototypeBank(centroid, prototypes.AsReadOnly());
                }
            }

            float[]? conditioning = variant.ConditioningEmbedding is not null
                ? DecodeEmbedding(variant.ConditioningEmbedding, provider.EmbeddingDimension, $"{path}:{variant.VariantId}:conditioningEmbedding")
                : null;

            variants.Add(new SpeakerProfileVariant(
                variant.VariantId ?? string.Empty,
                variant.FrontendFingerprint ?? string.Empty,
                variant.TapId ?? string.Empty,
                variant.CreatedAt,
                banks,
                variant.Quality is null
                    ? SpeakerProfileQuality.Empty
                    : new SpeakerProfileQuality(
                        variant.Quality.SegmentCount,
                        variant.Quality.ConfirmationCount,
                        variant.Quality.PairwiseP10,
                        variant.Quality.PairwiseMedian,
                        variant.Quality.ConfirmationMinScore,
                        variant.Quality.WithinSpeakerSpread),
                conditioning));
        }

        var profile = new SpeakerProfile(document.SpeakerId ?? string.Empty, document.CreatedAt, provider, variants.AsReadOnly());
        ValidateProfileForProvider(profile, service, path);
        return profile;
    }

    private static ProfileDocument Encode(SpeakerProfile profile)
        => new()
        {
            FormatVersion = CurrentFormatVersion,
            Schema = CurrentSchema,
            SpeakerId = profile.SpeakerId,
            CreatedAt = profile.CreatedAt,
            Provider = new ProviderDocument
            {
                ServiceId = profile.Provider.ServiceId,
                ServiceType = profile.Provider.ServiceType,
                ModelDigest = profile.Provider.ModelDigest,
                SampleRate = profile.Provider.SampleRate,
                EmbeddingDimension = profile.Provider.EmbeddingDimension,
                ChunkSamples = profile.Provider.ChunkSamples,
                StepSamples = profile.Provider.StepSamples,
            },
            Variants = profile.Variants.Select(static variant => new VariantDocument
            {
                VariantId = variant.VariantId,
                FrontendFingerprint = variant.FrontendFingerprint,
                TapId = variant.TapId,
                CreatedAt = variant.CreatedAt,
                Banks = variant.Banks.ToDictionary(
                    static pair => BankName(pair.Key),
                    static pair => new BankDocument
                    {
                        Centroid = EncodeEmbedding(pair.Value.Centroid),
                        Prototypes = pair.Value.Prototypes.Select(static prototype => new PrototypeDocument
                        {
                            Id = prototype.Id,
                            Embedding = EncodeEmbedding(prototype.Embedding),
                            Quality = prototype.Quality,
                        }).ToList(),
                    },
                    StringComparer.Ordinal),
                Quality = new QualityDocument
                {
                    SegmentCount = (variant.Quality ?? SpeakerProfileQuality.Empty).SegmentCount,
                    ConfirmationCount = (variant.Quality ?? SpeakerProfileQuality.Empty).ConfirmationCount,
                    PairwiseP10 = (variant.Quality ?? SpeakerProfileQuality.Empty).PairwiseP10,
                    PairwiseMedian = (variant.Quality ?? SpeakerProfileQuality.Empty).PairwiseMedian,
                    ConfirmationMinScore = (variant.Quality ?? SpeakerProfileQuality.Empty).ConfirmationMinScore,
                    WithinSpeakerSpread = (variant.Quality ?? SpeakerProfileQuality.Empty).WithinSpeakerSpread,
                },
                ConditioningEmbedding = variant.ConditioningEmbedding is { Length: > 0 } cond ? EncodeEmbedding(cond) : null,
            }).ToList(),
        };

    internal static string BankName(SpeakerPurposeBank bank)
        => bank switch
        {
            SpeakerPurposeBank.CleanNearEnd => "cleanNearEnd",
            SpeakerPurposeBank.DoubleTalkNearEnd => "doubleTalkNearEnd",
            SpeakerPurposeBank.WakeupPhrase => "wakeupPhrase",
            _ => throw new ArgumentOutOfRangeException(nameof(bank), bank, null),
        };

    private static SpeakerPurposeBank ParseBank(string name, string path)
        => name switch
        {
            "cleanNearEnd" => SpeakerPurposeBank.CleanNearEnd,
            "doubleTalkNearEnd" => SpeakerPurposeBank.DoubleTalkNearEnd,
            "wakeupPhrase" => SpeakerPurposeBank.WakeupPhrase,
            _ => throw new InvalidDataException($"Speaker profile '{path}' contains unknown bank '{name}'."),
        };

    internal static string EncodeEmbedding(ReadOnlySpan<float> embedding)
    {
        var bytes = new byte[embedding.Length * sizeof(float)];
        for (int i = 0; i < embedding.Length; i++)
            BinaryPrimitives.WriteInt32LittleEndian(bytes.AsSpan(i * sizeof(float), sizeof(float)), BitConverter.SingleToInt32Bits(embedding[i]));
        return Convert.ToBase64String(bytes);
    }

    internal static float[] DecodeEmbedding(string encoded, int embeddingSize, string source)
    {
        byte[] bytes;
        try { bytes = Convert.FromBase64String(encoded); }
        catch (FormatException ex) { throw new InvalidDataException($"Speaker embedding from '{source}' is not valid Base64.", ex); }

        if (embeddingSize <= 0 || bytes.Length != (long)embeddingSize * sizeof(float))
            throw new InvalidDataException($"Speaker embedding from '{source}' byte length {bytes.Length} is invalid for {embeddingSize} dimensions.");

        var embedding = new float[embeddingSize];
        for (int i = 0; i < embedding.Length; i++)
        {
            int bits = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(i * sizeof(float), sizeof(float)));
            embedding[i] = BitConverter.Int32BitsToSingle(bits);
        }
        ValidateEmbedding(embedding, embeddingSize, source);
        return embedding;
    }

    internal static void ValidateEmbedding(ReadOnlySpan<float> embedding, int embeddingSize, string source)
    {
        if (embedding.Length != embeddingSize)
            throw new InvalidDataException($"Speaker embedding from '{source}' has {embedding.Length} dimensions; expected {embeddingSize}.");

        double sumSq = 0;
        for (int i = 0; i < embedding.Length; i++)
        {
            float value = embedding[i];
            if (!float.IsFinite(value))
                throw new InvalidDataException($"Speaker embedding from '{source}' contains non-finite values.");
            sumSq += (double)value * value;
        }
        if (!(sumSq > 0) || !double.IsFinite(sumSq))
            throw new InvalidDataException($"Speaker embedding from '{source}' is empty or invalid.");
    }

    private sealed class ProfileDocument
    {
        public int FormatVersion { get; set; }
        public string? Schema { get; set; }
        public string? SpeakerId { get; set; }
        public DateTimeOffset CreatedAt { get; set; }
        public ProviderDocument? Provider { get; set; }
        public List<VariantDocument>? Variants { get; set; }
    }

    private sealed class ProviderDocument
    {
        public string? ServiceId { get; set; }
        public string? ServiceType { get; set; }
        public string? ModelDigest { get; set; }
        public int SampleRate { get; set; }
        public int EmbeddingDimension { get; set; }
        public int ChunkSamples { get; set; }
        public int StepSamples { get; set; }
    }

    private sealed class VariantDocument
    {
        public string? VariantId { get; set; }
        public string? FrontendFingerprint { get; set; }
        public string? TapId { get; set; }
        public DateTimeOffset CreatedAt { get; set; }
        public Dictionary<string, BankDocument>? Banks { get; set; }
        public QualityDocument? Quality { get; set; }
        public string? ConditioningEmbedding { get; set; }
    }

    private sealed class BankDocument
    {
        public string? Centroid { get; set; }
        public List<PrototypeDocument>? Prototypes { get; set; }
    }

    private sealed class PrototypeDocument
    {
        public string? Id { get; set; }
        public string? Embedding { get; set; }
        public float Quality { get; set; }
    }

    private sealed class QualityDocument
    {
        public int SegmentCount { get; set; }
        public int ConfirmationCount { get; set; }
        public double PairwiseP10 { get; set; }
        public double PairwiseMedian { get; set; }
        public double ConfirmationMinScore { get; set; }
        public double WithinSpeakerSpread { get; set; }
    }
}
