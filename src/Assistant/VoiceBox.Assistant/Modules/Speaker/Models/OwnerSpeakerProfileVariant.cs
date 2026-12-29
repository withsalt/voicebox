using System.Diagnostics.CodeAnalysis;

namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>One acoustic front-end variant of the owner.</summary>
public sealed record OwnerSpeakerProfileVariant(
    string VariantId,
    string FrontendFingerprint,
    string TapId,
    DateTimeOffset CreatedAt,
    IReadOnlyDictionary<SpeakerPurposeBank, SpeakerPrototypeBank> Banks,
    OwnerSpeakerProfileQuality Quality,
    float[]? ConditioningEmbedding = null,
    float[]? DeviceResidualPrior = null,
    string? CaptureDeviceId = null,
    int DeviceResidualFrameCount = 0)
{
    public bool TryGetBank(SpeakerPurposeBank bank, [MaybeNullWhen(false)] out SpeakerPrototypeBank value) => Banks.TryGetValue(bank, out value);
}
