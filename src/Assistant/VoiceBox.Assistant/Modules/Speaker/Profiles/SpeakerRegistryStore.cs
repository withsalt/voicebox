using System.Text.Json;
using System.Text.Json.Serialization;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Profiles;

/// <summary>
/// 目录式多用户声纹注册表存储（<c>speaker-registry-v1</c>）：
/// <c>&lt;root&gt;/registry.json</c> 保存用户元数据索引，
/// <c>&lt;root&gt;/profiles/{userId}.speaker.v4.json</c> 按用户独立原子存储声纹原型库。
/// </summary>
internal static class SpeakerRegistryStore
{
    public const int CurrentFormatVersion = 1;
    public const string CurrentSchema = "speaker-registry-v1";
    public const string RegistryFileName = "registry.json";
    public const string ProfilesSubdirectoryName = "profiles";
    private const int MaxRegistryBytes = 512 * 1024;

    private static readonly JsonSerializerOptions JsonOptions = new(JsonSerializerDefaults.Web)
    {
        WriteIndented = true,
        DefaultIgnoreCondition = JsonIgnoreCondition.WhenWritingNull,
    };

    public static string ResolveRegistryFilePath(string registryDirectory)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(registryDirectory);
        return Path.Combine(Path.GetFullPath(registryDirectory), RegistryFileName);
    }

    public static string ResolveUserProfilePath(string registryDirectory, string userId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(registryDirectory);
        if (!ConversationUser.IsValidUserId(userId))
            throw new ArgumentException("UserId must be a valid user identifier.", nameof(userId));
        return Path.Combine(Path.GetFullPath(registryDirectory), ProfilesSubdirectoryName, $"{userId}.speaker.v4.json");
    }

    public static IReadOnlyList<AssistantUserProfile> LoadUsers(string registryDirectory)
    {
        string registryPath = ResolveRegistryFilePath(registryDirectory);
        if (!File.Exists(registryPath))
            return Array.Empty<AssistantUserProfile>();

        RegistryDocument doc = ReadRegistryDocument(registryPath);
        return DecodeUsers(doc, registryPath);
    }

    public static IReadOnlyList<EnrolledSpeakerRecord> LoadEnrolledSpeakers(
        string registryDirectory,
        ISpeakerService service,
        SpeakerCaptureDescriptor descriptor,
        IReadOnlyCollection<SpeakerPurposeBank> requiredBanks)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentNullException.ThrowIfNull(descriptor);
        ArgumentNullException.ThrowIfNull(requiredBanks);

        string registryPath = ResolveRegistryFilePath(registryDirectory);
        if (!File.Exists(registryPath))
        {
            throw new InvalidOperationException(
                $"未找到多用户声纹注册表 '{registryPath}'。请在启动开启声纹认证的 VoiceAssistant 前完成至少一位用户的声纹注册。");
        }

        RegistryDocument doc = ReadRegistryDocument(registryPath);
        IReadOnlyList<AssistantUserProfile> allUsers = DecodeUsers(doc, registryPath);
        AssistantUserProfile[] enabledUsers = allUsers.Where(static u => u.IsEnabled).ToArray();
        if (enabledUsers.Length == 0)
        {
            throw new InvalidOperationException(
                $"多用户声纹注册表 '{registryPath}' 中没有已启用的声纹用户。请至少注册并启用一位用户。");
        }

        var records = new List<EnrolledSpeakerRecord>(enabledUsers.Length);
        foreach (AssistantUserProfile user in enabledUsers)
        {
            string profilePath = ResolveUserProfilePath(registryDirectory, user.UserId);
            SpeakerProfile profile = SpeakerProfileStore.Load(service, profilePath, expectedSpeakerId: user.UserId);
            SpeakerProfileVariant variant = SpeakerProfileStore.RequireVariant(profile, descriptor, requiredBanks, profilePath);
            records.Add(new EnrolledSpeakerRecord(user, variant));
        }

        return records.AsReadOnly();
    }

    /// <summary>
    /// 加载同一注册表下其他兼容用户的声纹变体，供注册新用户时执行跨用户声纹碰撞检测。
    /// 缺少当前前端指纹或损坏的其他用户文件会跳过，不阻断正常用户的碰撞扫描。
    /// </summary>
    public static IReadOnlyList<EnrolledSpeakerRecord> LoadCompatiblePeersForCollisionCheck(
        string registryDirectory,
        ISpeakerService service,
        SpeakerCaptureDescriptor descriptor,
        string excludedUserId)
    {
        ArgumentNullException.ThrowIfNull(service);
        ArgumentNullException.ThrowIfNull(descriptor);
        string registryPath = ResolveRegistryFilePath(registryDirectory);
        if (!File.Exists(registryPath))
            return Array.Empty<EnrolledSpeakerRecord>();

        IReadOnlyList<AssistantUserProfile> users = DecodeUsers(ReadRegistryDocument(registryPath), registryPath);
        var peers = new List<EnrolledSpeakerRecord>();
        foreach (AssistantUserProfile user in users)
        {
            if (!user.IsEnabled || string.Equals(user.UserId, excludedUserId, StringComparison.OrdinalIgnoreCase))
                continue;

            string profilePath = ResolveUserProfilePath(registryDirectory, user.UserId);
            if (!File.Exists(profilePath))
                continue;

            try
            {
                SpeakerProfile profile = SpeakerProfileStore.Load(service, profilePath, expectedSpeakerId: user.UserId);
                SpeakerProfileVariant? variant = profile.FindVariant(descriptor.FrontendFingerprint);
                if (variant is not null
                    && string.Equals(variant.TapId, descriptor.TapId, StringComparison.Ordinal)
                    && variant.TryGetBank(SpeakerPurposeBank.CleanNearEnd, out SpeakerPrototypeBank? clean)
                    && clean.IsUsable)
                {
                    peers.Add(new EnrolledSpeakerRecord(user, variant));
                }
            }
            catch (Exception ex) when (ex is IOException or InvalidDataException or InvalidOperationException or UnauthorizedAccessException)
            {
                // Ignore incompatible/stale peer profiles during collision scan.
            }
        }

        return peers.AsReadOnly();
    }

    public static async Task UpsertUserAsync(
        string registryDirectory,
        ISpeakerService service,
        AssistantUserProfile user,
        SpeakerProfile profile,
        CancellationToken ct = default,
        bool forceCorruptBackup = false)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(registryDirectory);
        ArgumentNullException.ThrowIfNull(service);
        ArgumentNullException.ThrowIfNull(user);
        ArgumentNullException.ThrowIfNull(profile);
        if (!string.Equals(user.UserId, profile.SpeakerId, StringComparison.Ordinal))
            throw new ArgumentException($"User profile id '{user.UserId}' does not match speaker profile id '{profile.SpeakerId}'.", nameof(profile));

        string root = Path.GetFullPath(registryDirectory);
        Directory.CreateDirectory(root);

        string registryPath = ResolveRegistryFilePath(root);
        List<UserEntryDocument> entries = File.Exists(registryPath)
            ? (ReadRegistryDocument(registryPath).Users ?? []).Where(static e => e is not null).ToList()
            : [];

        // Reject case-only collisions BEFORE touching disk so case-insensitive filesystems (NTFS/APFS)
        // can never silently overwrite another user's profile file.
        UserEntryDocument? caseCollision = entries.FirstOrDefault(
            e => string.Equals(e.UserId, user.UserId, StringComparison.OrdinalIgnoreCase)
                && !string.Equals(e.UserId, user.UserId, StringComparison.Ordinal));
        if (caseCollision is not null)
        {
            throw new InvalidOperationException(
                $"UserId '{user.UserId}' conflicts case-insensitively with existing registered user '{caseCollision.UserId}'.");
        }

        // Write user acoustic profile first so registry.json never points to a missing profile file.
        string profilePath = ResolveUserProfilePath(root, user.UserId);
        await SpeakerProfileStore.SaveAsync(service, profilePath, profile, ct, forceCorruptBackup).ConfigureAwait(false);

        DateTimeOffset now = DateTimeOffset.UtcNow;
        int existingIndex = entries.FindIndex(e => string.Equals(e.UserId, user.UserId, StringComparison.Ordinal));
        DateTimeOffset enrolledAt = existingIndex >= 0 && entries[existingIndex].EnrolledAtUtc != default
            ? entries[existingIndex].EnrolledAtUtc
            : now;

        UserEntryDocument entry = EncodeEntry(user, enrolledAt, now);
        if (existingIndex >= 0)
            entries[existingIndex] = entry;
        else
            entries.Add(entry);

        await WriteRegistryAtomicallyAsync(root, registryPath, new RegistryDocument
        {
            FormatVersion = CurrentFormatVersion,
            Schema = CurrentSchema,
            UpdatedAtUtc = now,
            Users = entries,
        }, ct).ConfigureAwait(false);
    }

    public static async Task<bool> RemoveUserAsync(string registryDirectory, string userId, CancellationToken ct = default)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(registryDirectory);
        if (!ConversationUser.IsValidUserId(userId))
            throw new ArgumentException("UserId must be a valid user identifier.", nameof(userId));

        string root = Path.GetFullPath(registryDirectory);
        string registryPath = ResolveRegistryFilePath(root);
        string profilePath = ResolveUserProfilePath(root, userId);

        bool removed = false;
        if (File.Exists(registryPath))
        {
            List<UserEntryDocument> entries = (ReadRegistryDocument(registryPath).Users ?? []).Where(static e => e is not null).ToList();
            int removedCount = entries.RemoveAll(e => string.Equals(e.UserId, userId, StringComparison.Ordinal));
            if (removedCount > 0)
            {
                removed = true;
                await WriteRegistryAtomicallyAsync(root, registryPath, new RegistryDocument
                {
                    FormatVersion = CurrentFormatVersion,
                    Schema = CurrentSchema,
                    UpdatedAtUtc = DateTimeOffset.UtcNow,
                    Users = entries,
                }, ct).ConfigureAwait(false);
            }
        }

        if (File.Exists(profilePath))
        {
            File.Delete(profilePath);
            removed = true;
        }

        return removed;
    }

    private static RegistryDocument ReadRegistryDocument(string path)
    {
        try
        {
            using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
            if (stream.Length > MaxRegistryBytes)
                throw new InvalidDataException($"Speaker registry '{path}' is unexpectedly large ({stream.Length} bytes).");
            RegistryDocument doc = JsonSerializer.Deserialize<RegistryDocument>(stream, JsonOptions)
                ?? throw new InvalidDataException($"Speaker registry '{path}' is empty.");
            if (doc.FormatVersion != CurrentFormatVersion || !string.Equals(doc.Schema, CurrentSchema, StringComparison.Ordinal))
            {
                throw new InvalidDataException(
                    $"Speaker registry '{path}' uses unsupported format version {doc.FormatVersion} ('{doc.Schema ?? "unknown"}'). " +
                    $"Only {CurrentSchema} (format {CurrentFormatVersion}) is supported.");
            }
            return doc;
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException($"Speaker registry '{path}' is not valid JSON.", ex);
        }
    }

    private static IReadOnlyList<AssistantUserProfile> DecodeUsers(RegistryDocument doc, string path)
    {
        var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
        var users = new List<AssistantUserProfile>(doc.Users?.Count ?? 0);
        foreach (UserEntryDocument entry in doc.Users ?? [])
        {
            if (entry is null)
                throw new InvalidDataException($"Speaker registry '{path}' contains a null user entry.");
            if (!ConversationUser.IsValidUserId(entry.UserId))
                throw new InvalidDataException($"Speaker registry '{path}' contains invalid userId '{entry.UserId}'.");
            if (!seen.Add(entry.UserId!))
                throw new InvalidDataException($"Speaker registry '{path}' contains duplicate userId '{entry.UserId}'.");
            if (string.IsNullOrWhiteSpace(entry.DisplayName))
                throw new InvalidDataException($"Speaker registry '{path}' user '{entry.UserId}' has no displayName.");

            users.Add(new AssistantUserProfile(
                entry.UserId!,
                entry.DisplayName,
                entry.Role,
                entry.TtsVoice,
                entry.TtsSpeed,
                entry.Attributes,
                entry.Enabled));
        }

        return users.AsReadOnly();
    }

    private static UserEntryDocument EncodeEntry(AssistantUserProfile user, DateTimeOffset enrolledAt, DateTimeOffset updatedAt)
        => new()
        {
            UserId = user.UserId,
            DisplayName = user.DisplayName,
            Role = user.Role,
            TtsVoice = user.TtsVoice,
            TtsSpeed = user.TtsSpeed,
            Attributes = user.Attributes.Count == 0 ? null : new Dictionary<string, string>(user.Attributes, StringComparer.Ordinal),
            Enabled = user.IsEnabled,
            EnrolledAtUtc = enrolledAt,
            UpdatedAtUtc = updatedAt,
        };

    private static async Task WriteRegistryAtomicallyAsync(string root, string registryPath, RegistryDocument doc, CancellationToken ct)
    {
        string tempPath = Path.Combine(root, $".{RegistryFileName}.{Guid.NewGuid():N}.tmp");
        try
        {
            const FileOptions writeOpts = FileOptions.Asynchronous | FileOptions.WriteThrough;
            await using (var stream = new FileStream(tempPath, FileMode.CreateNew, FileAccess.Write, FileShare.None, bufferSize: 4096, writeOpts))
            {
                await JsonSerializer.SerializeAsync(stream, doc, JsonOptions, ct).ConfigureAwait(false);
                await stream.FlushAsync(ct).ConfigureAwait(false);
            }

            File.Move(tempPath, registryPath, overwrite: true);
        }
        finally
        {
            try { File.Delete(tempPath); }
            catch { }
        }
    }

    private sealed class RegistryDocument
    {
        public int FormatVersion { get; set; }
        public string? Schema { get; set; }
        public DateTimeOffset UpdatedAtUtc { get; set; }
        public List<UserEntryDocument>? Users { get; set; }
    }

    private sealed class UserEntryDocument
    {
        public string? UserId { get; set; }
        public string? DisplayName { get; set; }
        public string? Role { get; set; }
        public string? TtsVoice { get; set; }
        public float? TtsSpeed { get; set; }
        public Dictionary<string, string>? Attributes { get; set; }
        public bool Enabled { get; set; } = true;
        public DateTimeOffset EnrolledAtUtc { get; set; }
        public DateTimeOffset UpdatedAtUtc { get; set; }
    }
}
