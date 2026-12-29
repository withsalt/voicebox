using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Streaming;

/// <summary>Result of pooling a candidate interval over the live 20ms streaming frame ring.</summary>
internal readonly record struct StreamingPoolResult(
    bool HasEmbedding,
    bool HasHalfSplit,
    int EffectiveSteps,
    int TotalActiveSteps,
    int EchoMaskedSteps,
    float MeanQualityQ,
    float MeanNearEndProbability,
    float RenderActiveRatio,
    bool UsedLinearAec,
    SpeakerSampleRange EvidenceRange);
