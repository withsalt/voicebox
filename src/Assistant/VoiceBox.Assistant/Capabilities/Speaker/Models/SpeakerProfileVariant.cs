using System.Diagnostics.CodeAnalysis;

namespace VoiceBox.Assistant.Capabilities.Speaker.Models;

/// <summary>单一注册用户在某套音频前端指纹下的原型库变体。</summary>
internal sealed record SpeakerProfileVariant(
    string VariantId,
    string FrontendFingerprint,
    string TapId,
    DateTimeOffset CreatedAt,
    IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> Banks,
    SpeakerProfileQuality Quality,
    float[]? ConditioningEmbedding = null)
{
    public bool TryGetBank(SpeakerPurposeBank bank, [MaybeNullWhen(false)] out SpeakerPrototypeBank value) => Banks.TryGetValue(bank, out value);
}