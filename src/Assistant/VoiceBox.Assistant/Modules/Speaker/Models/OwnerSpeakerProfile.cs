namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// owner-speaker-profile-v4: one owner, one causal streaming speaker provider geometry, one variant
/// per acoustic front-end fingerprint, and per-purpose prototype banks inside each variant.
/// </summary>
internal sealed record OwnerSpeakerProfile(
    string SpeakerId,
    DateTimeOffset CreatedAt,
    SpeakerProfileProvider Provider,
    IReadOnlyList<OwnerSpeakerProfileVariant> Variants)
{
    public const string OwnerSpeakerId = "owner";
    public const int MaxVariants = 8;

    /// <summary>Finds the variant whose fingerprint equals the current tap fingerprint exactly.</summary>
    public OwnerSpeakerProfileVariant? FindVariant(string frontendFingerprint)
    {
        foreach (OwnerSpeakerProfileVariant variant in Variants)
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
    /// the oldest variant by <see cref="OwnerSpeakerProfileVariant.CreatedAt"/>.
    /// </summary>
    public OwnerSpeakerProfile WithVariant(OwnerSpeakerProfileVariant variant, SpeakerProfileProvider? updatedProvider = null)
    {
        ArgumentNullException.ThrowIfNull(variant);
        var variants = new List<OwnerSpeakerProfileVariant>(Variants.Count + 1);
        bool replaced = false;
        foreach (OwnerSpeakerProfileVariant existing in Variants)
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

    private static OwnerSpeakerProfileVariant MergeVariant(OwnerSpeakerProfileVariant existing, OwnerSpeakerProfileVariant incoming)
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
