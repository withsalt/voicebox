namespace VoiceBox.Assistant.Capabilities.Speaker.Models;

/// <summary>声纹提供方标识与因果流式几何元数据。</summary>
internal sealed record SpeakerProfileProvider(
    string ServiceId,
    string ServiceType,
    string ModelDigest,
    int SampleRate,
    int EmbeddingDimension,
    int ChunkSamples,
    int StepSamples);