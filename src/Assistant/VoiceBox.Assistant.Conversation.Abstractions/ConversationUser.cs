using System.Collections.ObjectModel;

namespace VoiceBox.Assistant.Conversation.Abstractions;

/// <summary>
/// 一轮会话或工具调用归属的受信任用户身份。由运行时（声纹认证或默认用户槽）注入，不可由模型或用户口头声称伪造。
/// </summary>
public sealed record ConversationUser
{
    public const string DefaultUserId = "default";
    public const string DefaultDisplayName = "默认用户";
    public const int MaxUserIdLength = 64;
    public const int MaxDisplayNameLength = 64;

    private static readonly IReadOnlyDictionary<string, string> EmptyAttributes =
        new ReadOnlyDictionary<string, string>(new Dictionary<string, string>(StringComparer.Ordinal));

    public ConversationUser(
        string userId,
        string displayName,
        string? role = null,
        bool isAuthenticated = false,
        IReadOnlyDictionary<string, string>? attributes = null)
    {
        if (!IsValidUserId(userId))
        {
            throw new ArgumentException(
                $"UserId must be 1..{MaxUserIdLength} ASCII characters from [a-zA-Z0-9._-] and cannot be '.' or '..'.",
                nameof(userId));
        }
        if (string.IsNullOrWhiteSpace(displayName))
            throw new ArgumentException("DisplayName cannot be null or whitespace.", nameof(displayName));

        string normalizedName = displayName.Trim();
        if (normalizedName.Length > MaxDisplayNameLength)
            throw new ArgumentException($"DisplayName length cannot exceed {MaxDisplayNameLength} characters.", nameof(displayName));

        UserId = userId;
        DisplayName = normalizedName;
        Role = string.IsNullOrWhiteSpace(role) ? null : role.Trim();
        IsAuthenticated = isAuthenticated;
        Attributes = CopyAttributes(attributes);
    }

    /// <summary>不可变稳定主键，作为存储、快照、上下文隔离与工具鉴权的唯一标识。</summary>
    public string UserId { get; }

    /// <summary>展示名称与模型称呼。</summary>
    public string DisplayName { get; }

    /// <summary>可选角色标签（如 owner / member / child）。</summary>
    public string? Role { get; }

    /// <summary>是否已通过声纹等运行时强认证。</summary>
    public bool IsAuthenticated { get; }

    /// <summary>受信任的只读画像元数据（如称呼偏好、语言、时区）。</summary>
    public IReadOnlyDictionary<string, string> Attributes { get; }

    /// <summary>未开启声纹认证时使用的默认用户槽身份。</summary>
    public static ConversationUser Default { get; } = new(DefaultUserId, DefaultDisplayName);

    public static bool IsValidUserId(string? userId)
    {
        if (string.IsNullOrEmpty(userId) || userId.Length > MaxUserIdLength)
            return false;
        if (userId is "." or ".." || userId[^1] == '.')
            return false;
        for (int i = 0; i < userId.Length; i++)
        {
            char c = userId[i];
            bool ok = (c >= 'a' && c <= 'z')
                || (c >= 'A' && c <= 'Z')
                || (c >= '0' && c <= '9')
                || c is '.' or '_' or '-';
            if (!ok)
                return false;
        }
        return !IsWindowsReservedDeviceName(userId);
    }

    private static bool IsWindowsReservedDeviceName(string userId)
    {
        int dot = userId.IndexOf('.');
        ReadOnlySpan<char> stem = dot >= 0 ? userId.AsSpan(0, dot) : userId.AsSpan();
        if (stem.Length is < 3 or > 4)
            return false;
        if (stem.Length == 3)
        {
            return stem.Equals("CON", StringComparison.OrdinalIgnoreCase)
                || stem.Equals("PRN", StringComparison.OrdinalIgnoreCase)
                || stem.Equals("AUX", StringComparison.OrdinalIgnoreCase)
                || stem.Equals("NUL", StringComparison.OrdinalIgnoreCase);
        }

        char last = stem[3];
        if (last is < '1' or > '9')
            return false;
        ReadOnlySpan<char> prefix = stem[..3];
        return prefix.Equals("COM", StringComparison.OrdinalIgnoreCase)
            || prefix.Equals("LPT", StringComparison.OrdinalIgnoreCase);
    }

    public bool Equals(ConversationUser? other)
    {
        if (ReferenceEquals(this, other))
            return true;
        if (other is null)
            return false;
        if (!string.Equals(UserId, other.UserId, StringComparison.Ordinal)
            || !string.Equals(DisplayName, other.DisplayName, StringComparison.Ordinal)
            || !string.Equals(Role, other.Role, StringComparison.Ordinal)
            || IsAuthenticated != other.IsAuthenticated
            || Attributes.Count != other.Attributes.Count)
        {
            return false;
        }
        foreach ((string key, string value) in Attributes)
        {
            if (!other.Attributes.TryGetValue(key, out string? otherValue) || !string.Equals(value, otherValue, StringComparison.Ordinal))
                return false;
        }
        return true;
    }

    public override int GetHashCode()
    {
        var hash = new HashCode();
        hash.Add(UserId, StringComparer.Ordinal);
        hash.Add(DisplayName, StringComparer.Ordinal);
        hash.Add(Role, StringComparer.Ordinal);
        hash.Add(IsAuthenticated);
        hash.Add(Attributes.Count);
        return hash.ToHashCode();
    }

    private static IReadOnlyDictionary<string, string> CopyAttributes(IReadOnlyDictionary<string, string>? attributes)
    {
        if (attributes is null || attributes.Count == 0)
            return EmptyAttributes;

        var copy = new Dictionary<string, string>(attributes.Count, StringComparer.Ordinal);
        foreach ((string key, string value) in attributes)
        {
            if (string.IsNullOrWhiteSpace(key))
                throw new ArgumentException("User attribute keys cannot be null or whitespace.", nameof(attributes));
            ArgumentNullException.ThrowIfNull(value, nameof(attributes));
            copy[key.Trim()] = value.Trim();
        }
        return new ReadOnlyDictionary<string, string>(copy);
    }
}
