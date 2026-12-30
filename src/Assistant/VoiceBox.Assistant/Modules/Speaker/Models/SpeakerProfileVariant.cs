using System.Diagnostics.CodeAnalysis;

namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>One acoustic front-end variant of an enrolled speaker.</summary>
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
