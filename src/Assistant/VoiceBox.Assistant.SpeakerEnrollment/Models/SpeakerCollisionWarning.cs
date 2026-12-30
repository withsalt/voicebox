namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>注册期跨用户声纹碰撞警告（新用户声纹与既有用户较接近，可能增大相近场景下的拒识或冲突概率）。</summary>
public sealed record SpeakerCollisionWarning(string ExistingUserId, string ExistingDisplayName, float CrossScoreZ);
