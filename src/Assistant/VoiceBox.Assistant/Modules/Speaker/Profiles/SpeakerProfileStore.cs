using System.Buffers.Binary;
using System.Text.Json;
using System.Text.Json.Serialization;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Profiles;

/// <summary>
/// Owner speaker profile persistence. Writes <c>owner-speaker-profile-v3</c> (format 7) with
/// isolated DTD conditioning embedding and optional device-bound channel mean FBank prior, remains
/// read-compatible with <c>owner-speaker-profile-v2</c> (format 6), rejects retired pre-v2 taps,
/// and preserves a backup copy before overwriting any unknown higher-version profile file.
/// </summary>
public static class SpeakerProfileStore
{
    public const int LegacyV2FormatVersion = 6;
    public const string LegacyV2Schema = "owner-speaker-profile-v2";
    public const int CurrentFormatVersion = 7;
    public const string CurrentSchema = "owner-speaker-profile-v3";
    public const string RetiredProcessedCaptureTap = "processed-capture-v1";
    private const int MaxProfileBytes = 512 * 1024;
    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public static OwnerSpeakerProfile Load(ISpeakerService service, string path)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentException.ThrowIfNullOrWhiteSpace(path);

        return Decode(ReadDocument(path), service, path);
    }

    public static async Task SaveAsync(ISpeakerService service, string path, OwnerSpeakerProfile profile, CancellationToken ct = default)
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
        PreserveUnknownHigherVersionBackup(fullPath);

        string tempPath = Path.Combine(directory, $".{Path.GetFileName(fullPath)}.{Guid.NewGuid():N}.tmp");
        ProfileDocument document = Encode(profile);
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

    /// <summary>
    /// Selects the exact front-end variant and verifies every bank the requested purposes need.
    /// No nearest-variant or clean-bank fallback exists: a missing variant or bank fails closed.
    /// </summary>
    public static OwnerSpeakerProfileVariant RequireVariant(
        OwnerSpeakerProfile profile,
        SpeakerCaptureDescriptor descriptor,
        IReadOnlyCollection<SpeakerPurposeBank> requiredBanks,
        string source)
    {
        ArgumentNullException.ThrowIfNull(profile);
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(requiredBanks);
        OwnerSpeakerProfileVariant? variant = profile.FindVariant(descriptor.FrontendFingerprint);
        if (variant is null)
        {
            throw new InvalidOperationException(
                $"Speaker profile '{source}' has no variant for the current acoustic front end " +
                $"'{descriptor.FrontendFingerprint}'. Available: " +
                $"{string.Join("; ", profile.Variants.Select(static v => v.FrontendFingerprint))}. " +
                "Re-enroll the owner on the current AEC/APM configuration.");
        }
        if (!string.Equals(variant.TapId, descriptor.TapId, StringComparison.Ordinal))
        {
            throw new InvalidOperationException(
                $"Speaker profile '{source}' variant uses tap '{variant.TapId}', current tap is '{descriptor.TapId}'.");
        }

        foreach (SpeakerPurposeBank bank in requiredBanks)
        {
            if (!variant.TryGetBank(bank, out SpeakerPrototypeBank? value) || !value.IsUsable)
            {
                throw new InvalidOperationException(
                    $"Speaker profile '{source}' variant '{variant.VariantId}' has no usable '{bank}' bank. " +
                    "Complete the corresponding enrollment before enabling this purpose.");
            }
        }

        return variant;
    }

    public static SpeakerProfileProvider DescribeProvider(ISpeakerService service)
    {
        ArgumentNullException.ThrowIfNull(service);
        string digest = !string.IsNullOrWhiteSpace(service.ModelDigest)
            ? service.ModelDigest.Trim().ToLowerInvariant()
            : SpeakerCaptureDescriptor.Unknown;
        return new SpeakerProfileProvider(
            ServiceId: service.GetType().Name,
            ServiceType: service.GetType().FullName ?? service.GetType().Name,
            ModelDigest: digest,
            SampleRate: service.SampleRate,
            EmbeddingSize: service.EmbeddingSize,
            WindowSamples: service.StreamingWindowSamples,
            HopSamples: service.StreamingHopSamples);
    }

    private static string? PreserveUnknownHigherVersionBackup(string fullPath)
    {
        if (!TryPeekProfileVersion(fullPath, out int existingVersion, out _) || existingVersion <= CurrentFormatVersion)
            return null;

        string backupPath = $"{fullPath}.v{existingVersion}.bak";
        if (File.Exists(backupPath))
            backupPath = $"{fullPath}.v{existingVersion}.{DateTimeOffset.UtcNow:yyyyMMddHHmmss}.bak";
        File.Copy(fullPath, backupPath, overwrite: false);
        return backupPath;
    }

    private static void ValidateProfileForProvider(OwnerSpeakerProfile profile, ISpeakerService service, string path)
    {
        if (!string.Equals(profile.SpeakerId, OwnerSpeakerProfile.OwnerSpeakerId, StringComparison.Ordinal))
            throw new InvalidDataException($"Speaker profile '{path}' does not contain the owner profile.");

        SpeakerProfileProvider provider = profile.Provider ?? throw new InvalidDataException($"Speaker profile '{path}' has no provider section.");
        string serviceType = service.GetType().FullName ?? service.GetType().Name;
        if (!string.Equals(provider.ServiceType, serviceType, StringComparison.Ordinal))
        {
            throw new InvalidDataException(
                $"Speaker profile '{path}' was created for '{provider.ServiceType}', current service is '{serviceType}'.");
        }
        if (HasKnownDigest(provider.ModelDigest) && HasKnownDigest(service.ModelDigest)
            && !string.Equals(provider.ModelDigest, service.ModelDigest, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidDataException(
                $"Speaker profile '{path}' model digest '{provider.ModelDigest}' does not match active service digest '{service.ModelDigest}'.");
        }
        if (provider.SampleRate != service.SampleRate)
            throw new InvalidDataException(
                $"Speaker profile '{path}' sample rate {provider.SampleRate}Hz does not match {service.SampleRate}Hz.");
        if (provider.EmbeddingSize != service.EmbeddingSize)
            throw new InvalidDataException(
                $"Speaker profile '{path}' embedding size {provider.EmbeddingSize} does not match {service.EmbeddingSize}.");
        if (provider.WindowSamples != service.StreamingWindowSamples || provider.HopSamples != service.StreamingHopSamples)
        {
            throw new InvalidDataException(
                $"Speaker profile '{path}' was created for {provider.WindowSamples}/{provider.HopSamples} " +
                $"window/hop samples; current service is {service.StreamingWindowSamples}/{service.StreamingHopSamples}.");
        }
        if (profile.Variants is null || profile.Variants.Count == 0)
            throw new InvalidDataException($"Speaker profile '{path}' has no front-end variants.");
        if (profile.Variants.Count > OwnerSpeakerProfile.MaxVariants)
            throw new InvalidDataException($"Speaker profile '{path}' has more than {OwnerSpeakerProfile.MaxVariants} variants.");

        int? expectedFeatureDim = service is ISpeakerFeatureService featureService ? featureService.FeatureDim : null;
        var fingerprints = new HashSet<string>(StringComparer.Ordinal);
        foreach (OwnerSpeakerProfileVariant variant in profile.Variants)
        {
            if (variant is null)
                throw new InvalidDataException($"Speaker profile '{path}' contains a null variant entry.");
            if (string.IsNullOrWhiteSpace(variant.FrontendFingerprint) ||
                string.IsNullOrWhiteSpace(variant.TapId) ||
                string.IsNullOrWhiteSpace(variant.VariantId))
            {
                throw new InvalidDataException($"Speaker profile '{path}' has a variant without identity fields.");
            }
            if (string.Equals(variant.TapId, RetiredProcessedCaptureTap, StringComparison.Ordinal))
            {
                throw new InvalidDataException(
                    $"Speaker profile '{path}' uses the retired audio tap '{RetiredProcessedCaptureTap}'. Re-enroll on the identity tap.");
            }
            if (!fingerprints.Add(variant.FrontendFingerprint))
                throw new InvalidDataException($"Speaker profile '{path}' has duplicate variant '{variant.FrontendFingerprint}'.");
            if (variant.Banks is null || variant.Banks.Count == 0)
                throw new InvalidDataException($"Speaker profile '{path}' variant '{variant.VariantId}' has no banks.");
            foreach ((SpeakerPurposeBank bankKind, SpeakerPrototypeBank bank) in variant.Banks)
            {
                if (bank is null || bank.Centroid is null || bank.Prototypes is null)
                    throw new InvalidDataException($"Speaker profile '{path}' bank '{bankKind}' is incomplete.");
                ValidateEmbedding(bank.Centroid, provider.EmbeddingSize, $"{path}:{variant.VariantId}:{bankKind}:centroid");
                if (bank.Prototypes.Count < SpeakerPrototypeBank.MinPrototypes || bank.Prototypes.Count > SpeakerPrototypeBank.MaxPrototypes)
                {
                    throw new InvalidDataException(
                        $"Speaker profile '{path}' bank '{bankKind}' must hold {SpeakerPrototypeBank.MinPrototypes}..{SpeakerPrototypeBank.MaxPrototypes} prototypes.");
                }
                foreach (SpeakerPrototype prototype in bank.Prototypes)
                {
                    if (prototype is null || prototype.Embedding is null)
                        throw new InvalidDataException($"Speaker profile '{path}' bank '{bankKind}' contains a null prototype.");
                    ValidateEmbedding(prototype.Embedding, provider.EmbeddingSize, $"{path}:{variant.VariantId}:{bankKind}:{prototype.Id}");
                }
            }

            if (variant.ConditioningEmbedding is not null)
                ValidateEmbedding(variant.ConditioningEmbedding, provider.EmbeddingSize, $"{path}:{variant.VariantId}:conditioningEmbedding");

            if (variant.ChannelMeanFbank is not null)
                ValidateFeatureMean(variant.ChannelMeanFbank, expectedFeatureDim, $"{path}:{variant.VariantId}:channelMeanFbank");

            if (variant.ChannelMeanFrameCount < 0)
                throw new InvalidDataException($"Speaker profile '{path}' variant '{variant.VariantId}' has negative channelMeanFrameCount.");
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
            throw new InvalidOperationException($"未找到本人声纹 profile '{path}'。请在启动 VoiceAssistant 前完成说话人注册。", ex);
        }
        catch (DirectoryNotFoundException ex)
        {
            throw new InvalidOperationException($"未找到本人声纹 profile '{path}'。请在启动 VoiceAssistant 前完成说话人注册。", ex);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Speaker profile '{path}' is not valid JSON.", ex);
        }
    }

    private static OwnerSpeakerProfile Decode(ProfileDocument document, ISpeakerService service, string path)
    {
        bool isV3 = document.FormatVersion == CurrentFormatVersion && string.Equals(document.Schema, CurrentSchema, StringComparison.Ordinal);
        bool isV2 = document.FormatVersion == LegacyV2FormatVersion && string.Equals(document.Schema, LegacyV2Schema, StringComparison.Ordinal);
        if (!isV3 && !isV2)
        {
            throw new InvalidDataException(
                $"Speaker profile '{path}' uses unsupported format version {document.FormatVersion} " +
                $"('{document.Schema ?? document.AudioTap ?? "unknown"}'). Supported formats are " +
                $"{LegacyV2Schema} (format {LegacyV2FormatVersion}) and {CurrentSchema} (format {CurrentFormatVersion}); please re-enroll the owner.");
        }
        if (document.Provider is null)
            throw new InvalidDataException($"Speaker profile '{path}' has no provider section.");

        var provider = new SpeakerProfileProvider(
            document.Provider.ServiceId ?? string.Empty,
            document.Provider.ServiceType ?? string.Empty,
            string.IsNullOrWhiteSpace(document.Provider.ModelDigest)
                ? SpeakerCaptureDescriptor.Unknown
                : document.Provider.ModelDigest,
            document.Provider.SampleRate,
            document.Provider.EmbeddingSize,
            document.Provider.WindowSamples,
            document.Provider.HopSamples);

        var variants = new List<OwnerSpeakerProfileVariant>();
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
                            DecodeEmbedding(prototype.Embedding ?? string.Empty, provider.EmbeddingSize, $"{path}:{name}:{prototype.Id}"),
                            prototype.Quality));
                    }
                    banks[kind] = new SpeakerPrototypeBank(
                        DecodeEmbedding(bank.Centroid, provider.EmbeddingSize, $"{path}:{name}:centroid"),
                        prototypes.AsReadOnly());
                }
            }

            float[]? conditioning = variant.ConditioningEmbedding is not null
                ? DecodeEmbedding(variant.ConditioningEmbedding, provider.EmbeddingSize, $"{path}:{variant.VariantId}:conditioningEmbedding")
                : null;
            float[]? channelMean = variant.ChannelMeanFbank is not null
                ? DecodeFeatureVector(variant.ChannelMeanFbank, $"{path}:{variant.VariantId}:channelMeanFbank")
                : null;

            variants.Add(new OwnerSpeakerProfileVariant(
                variant.VariantId ?? string.Empty,
                variant.FrontendFingerprint ?? string.Empty,
                variant.TapId ?? string.Empty,
                variant.CreatedAt,
                banks,
                variant.Quality is null
                    ? OwnerSpeakerProfileQuality.Empty
                    : new OwnerSpeakerProfileQuality(
                        variant.Quality.SegmentCount,
                        variant.Quality.ConfirmationCount,
                        variant.Quality.PairwiseP10,
                        variant.Quality.PairwiseMedian,
                        variant.Quality.ConfirmationMinScore,
                        variant.Quality.WithinSpeakerSpread),
                conditioning,
                channelMean,
                string.IsNullOrWhiteSpace(variant.CaptureDeviceId) ? null : variant.CaptureDeviceId,
                variant.ChannelMeanFrameCount));
        }

        var profile = new OwnerSpeakerProfile(document.SpeakerId ?? string.Empty, document.CreatedAt, provider, variants.AsReadOnly());
        ValidateProfileForProvider(profile, service, path);
        return profile;
    }

    private static ProfileDocument Encode(OwnerSpeakerProfile profile)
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
                EmbeddingSize = profile.Provider.EmbeddingSize,
                WindowSamples = profile.Provider.WindowSamples,
                HopSamples = profile.Provider.HopSamples,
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
                    SegmentCount = (variant.Quality ?? OwnerSpeakerProfileQuality.Empty).SegmentCount,
                    ConfirmationCount = (variant.Quality ?? OwnerSpeakerProfileQuality.Empty).ConfirmationCount,
                    PairwiseP10 = (variant.Quality ?? OwnerSpeakerProfileQuality.Empty).PairwiseP10,
                    PairwiseMedian = (variant.Quality ?? OwnerSpeakerProfileQuality.Empty).PairwiseMedian,
                    ConfirmationMinScore = (variant.Quality ?? OwnerSpeakerProfileQuality.Empty).ConfirmationMinScore,
                    WithinSpeakerSpread = (variant.Quality ?? OwnerSpeakerProfileQuality.Empty).WithinSpeakerSpread,
                },
                ConditioningEmbedding = variant.ConditioningEmbedding is { Length: > 0 } cond ? EncodeEmbedding(cond) : null,
                ChannelMeanFbank = variant.ChannelMeanFbank is { Length: > 0 } mean ? EncodeEmbedding(mean) : null,
                CaptureDeviceId = string.IsNullOrWhiteSpace(variant.CaptureDeviceId) ? null : variant.CaptureDeviceId,
                ChannelMeanFrameCount = variant.ChannelMeanFrameCount,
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
        catch (FormatException ex)
        {
            throw new InvalidDataException($"Speaker embedding from '{source}' is not valid Base64.", ex);
        }

        if (embeddingSize <= 0 || bytes.Length != (long)embeddingSize * sizeof(float))
        {
            throw new InvalidDataException(
                $"Speaker embedding from '{source}' byte length {bytes.Length} is invalid for {embeddingSize} dimensions.");
        }

        var embedding = new float[embeddingSize];
        for (int i = 0; i < embedding.Length; i++)
        {
            int bits = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(i * sizeof(float), sizeof(float)));
            embedding[i] = BitConverter.Int32BitsToSingle(bits);
        }
        ValidateEmbedding(embedding, embeddingSize, source);
        return embedding;
    }

    private static float[] DecodeFeatureVector(string encoded, string source)
    {
        byte[] bytes;
        try { bytes = Convert.FromBase64String(encoded); }
        catch (FormatException ex)
        {
            throw new InvalidDataException($"Speaker feature vector from '{source}' is not valid Base64.", ex);
        }
        if (bytes.Length == 0 || bytes.Length % sizeof(float) != 0)
            throw new InvalidDataException($"Speaker feature vector from '{source}' byte length {bytes.Length} is invalid.");

        int length = bytes.Length / sizeof(float);
        var values = new float[length];
        for (int i = 0; i < length; i++)
        {
            int bits = BinaryPrimitives.ReadInt32LittleEndian(bytes.AsSpan(i * sizeof(float), sizeof(float)));
            values[i] = BitConverter.Int32BitsToSingle(bits);
        }
        ValidateFeatureMean(values, expectedFeatureDim: null, source);
        return values;
    }

    private static void ValidateFeatureMean(ReadOnlySpan<float> mean, int? expectedFeatureDim, string source)
    {
        if (mean.IsEmpty)
            throw new InvalidDataException($"Channel mean FBank from '{source}' is empty.");
        if (expectedFeatureDim.HasValue && mean.Length != expectedFeatureDim.Value)
            throw new InvalidDataException($"Channel mean FBank from '{source}' has {mean.Length} dimensions; expected {expectedFeatureDim.Value}.");
        for (int i = 0; i < mean.Length; i++)
        {
            if (!float.IsFinite(mean[i]))
                throw new InvalidDataException($"Channel mean FBank from '{source}' contains non-finite values.");
        }
    }

    internal static void ValidateEmbedding(ReadOnlySpan<float> embedding, int embeddingSize, string source)
    {
        if (embedding.Length != embeddingSize)
        {
            throw new InvalidDataException(
                $"Speaker embedding from '{source}' has {embedding.Length} dimensions; expected {embeddingSize}.");
        }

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

        /// <summary>Present only in retired format-5 files; read solely to produce a precise error.</summary>
        public string? AudioTap { get; set; }
    }

    private sealed class ProviderDocument
    {
        public string? ServiceId { get; set; }
        public string? ServiceType { get; set; }
        public string? ModelDigest { get; set; }
        public int SampleRate { get; set; }
        public int EmbeddingSize { get; set; }
        public int WindowSamples { get; set; }
        public int HopSamples { get; set; }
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
        public string? ChannelMeanFbank { get; set; }
        public string? CaptureDeviceId { get; set; }
        public int ChannelMeanFrameCount { get; set; }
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
