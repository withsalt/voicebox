using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Capabilities.Speaker.Models;

/// <summary>已绑定当前音频前端变体的单一注册用户声纹加载项。</summary>
internal sealed record EnrolledSpeakerRecord(AssistantUserProfile User, SpeakerProfileVariant Variant);