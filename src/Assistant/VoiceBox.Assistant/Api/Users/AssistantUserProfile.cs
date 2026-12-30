using System.Collections.ObjectModel;
using VoiceBox.Assistant.Conversation.Abstractions;

namespace VoiceBox.Assistant.Api.Users;

/// <summary>
/// 助手用户槽档案配置：绑定稳定的 <see cref="UserId"/>、展示称呼、可选角色、个性化 TTS 参数与受信任画像属性。
/// </summary>
public sealed record AssistantUserProfile
{
    private static readonly IReadOnlyDictionary<string, string> EmptyAttributes =
        new ReadOnlyDictionary<string, string>(new Dictionary<string, string>(StringComparer.Ordinal));

    public AssistantUserProfile(
        string userId,
        string displayName,
        string? role = null,
        string? ttsVoice = null,
        float? ttsSpeed = null,
        IReadOnlyDictionary<string, string>? attributes = null,
        bool isEnabled = true)
    {
        if (!ConversationUser.IsValidUserId(userId))
        {
            throw new ArgumentException(
                $"UserId must be 1..{ConversationUser.MaxUserIdLength} ASCII characters from [a-zA-Z0-9._-] and cannot be '.' or '..'.",
                nameof(userId));
        }
        if (string.IsNullOrWhiteSpace(displayName))
            throw new ArgumentException("DisplayName cannot be null or whitespace.", nameof(displayName));

        string trimmedName = displayName.Trim();
        if (trimmedName.Length > ConversationUser.MaxDisplayNameLength)
            throw new ArgumentException($"DisplayName length cannot exceed {ConversationUser.MaxDisplayNameLength} characters.", nameof(displayName));

        if (ttsSpeed is { } speed && (!float.IsFinite(speed) || speed <= 0f))
            throw new ArgumentException("TtsSpeed must be null, finite, and > 0.", nameof(ttsSpeed));

        UserId = userId;
        DisplayName = trimmedName;
        Role = string.IsNullOrWhiteSpace(role) ? null : role.Trim();
        TtsVoice = string.IsNullOrWhiteSpace(ttsVoice) ? null : ttsVoice.Trim();
        TtsSpeed = ttsSpeed;
        Attributes = CopyAttributes(attributes);
        IsEnabled = isEnabled;
    }

    public string UserId { get; }
    public string DisplayName { get; }
    public string? Role { get; }
    public string? TtsVoice { get; }
    public float? TtsSpeed { get; }
    public IReadOnlyDictionary<string, string> Attributes { get; }
    public bool IsEnabled { get; }

    /// <summary>未开启声纹认证时的默认用户槽档案。</summary>
    public static AssistantUserProfile Default { get; } = new(ConversationUser.DefaultUserId, ConversationUser.DefaultDisplayName);

    public ConversationUser ToConversationUser(bool isAuthenticated) => new(UserId, DisplayName, Role, isAuthenticated, Attributes);

    public AssistantUserIdentity ToUserIdentity(bool isAuthenticated) => new(UserId, DisplayName, Role, isAuthenticated);

    public bool Equals(AssistantUserProfile? other)
    {
        if (ReferenceEquals(this, other))
            return true;
        if (other is null)
            return false;
        if (!string.Equals(UserId, other.UserId, StringComparison.Ordinal)
            || !string.Equals(DisplayName, other.DisplayName, StringComparison.Ordinal)
            || !string.Equals(Role, other.Role, StringComparison.Ordinal)
            || !string.Equals(TtsVoice, other.TtsVoice, StringComparison.Ordinal)
            || Nullable.Compare(TtsSpeed, other.TtsSpeed) != 0
            || IsEnabled != other.IsEnabled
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
        hash.Add(TtsVoice, StringComparer.Ordinal);
        hash.Add(TtsSpeed);
        hash.Add(IsEnabled);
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
