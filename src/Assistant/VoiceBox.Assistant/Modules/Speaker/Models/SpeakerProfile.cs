namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// speaker-profile-v4: one enrolled user, one causal streaming speaker provider geometry, one variant
/// per acoustic front-end fingerprint, and per-purpose prototype banks inside each variant.
/// </summary>
internal sealed record SpeakerProfile(
    string SpeakerId,
    DateTimeOffset CreatedAt,
    SpeakerProfileProvider Provider,
    IReadOnlyList<SpeakerProfileVariant> Variants)
{
    public const int MaxVariants = 8;

    /// <summary>Finds the variant whose fingerprint equals the current tap fingerprint exactly.</summary>
    public SpeakerProfileVariant? FindVariant(string frontendFingerprint)
    {
        foreach (SpeakerProfileVariant variant in Variants)
        {
            if (string.Equals(variant.FrontendFingerprint, frontendFingerprint, StringComparison.Ordinal))
                return variant;
        }
        return null;
    }

    /// <summary>
    /// Merges <paramref name="variant"/> into this profile: matching fingerprints merge banks by
    /// <see cref="SpeakerPurposeBank"/> (preserving previously enrolled banks not present in the new
    /// update) and refresh provider metadata; overflow beyond <see cref="MaxVariants"/> LRU-evicts
    /// the oldest variant by <see cref="SpeakerProfileVariant.CreatedAt"/>.
    /// </summary>
    public SpeakerProfile WithVariant(SpeakerProfileVariant variant, SpeakerProfileProvider? updatedProvider = null)
    {
        ArgumentNullException.ThrowIfNull(variant);
        var variants = new List<SpeakerProfileVariant>(Variants.Count + 1);
        bool replaced = false;
        foreach (SpeakerProfileVariant existing in Variants)
        {
            if (string.Equals(existing.FrontendFingerprint, variant.FrontendFingerprint, StringComparison.Ordinal))
            {
                if (!replaced)
                {
                    variants.Add(MergeVariant(existing, variant));
                    replaced = true;
                }
            }
            else
            {
                variants.Add(existing);
            }
        }

        if (!replaced)
            variants.Add(variant);

        while (variants.Count > MaxVariants)
        {
            int oldestIndex = 0;
            for (int i = 1; i < variants.Count; i++)
            {
                if (variants[i].CreatedAt < variants[oldestIndex].CreatedAt)
                    oldestIndex = i;
            }
            variants.RemoveAt(oldestIndex);
        }

        return this with
        {
            CreatedAt = DateTimeOffset.UtcNow,
            Provider = updatedProvider ?? Provider,
            Variants = variants.AsReadOnly(),
        };
    }

    private static SpeakerProfileVariant MergeVariant(SpeakerProfileVariant existing, SpeakerProfileVariant incoming)
    {
        var mergedBanks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>(existing.Banks);
        foreach ((SpeakerPurposeBank kind, SpeakerPrototypeBank bank) in incoming.Banks)
            mergedBanks[kind] = bank;

        return incoming with
        {
            Banks = mergedBanks,
            ConditioningEmbedding = incoming.ConditioningEmbedding ?? existing.ConditioningEmbedding,
        };
    }
}
