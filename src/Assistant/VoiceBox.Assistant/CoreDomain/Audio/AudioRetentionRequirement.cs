namespace VoiceBox.Assistant.CoreDomain.Audio;

/// <summary>
/// 能力模块向 <see cref="AudioBufferCapacityCalculator"/> 声明的环形缓冲保留窗口需求。
/// 支持按时长毫秒或显式样本数声明，计算时取两者较大值并叠加统一安全边际。
/// </summary>
internal readonly record struct AudioRetentionRequirement(int DurationMs, long MinSamples = 0);
