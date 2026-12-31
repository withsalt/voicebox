namespace VoiceBox.Assistant.Capabilities.Speaker.Models;

/// <summary>
/// speaker-profile-v4：单一注册用户在因果流式声纹几何下的多前端变体与分用途原型库。
/// </summary>
internal sealed record SpeakerProfile(
    string SpeakerId,
    DateTimeOffset CreatedAt,
    SpeakerProfileProvider Provider,
    IReadOnlyList<SpeakerProfileVariant> Variants)
{
    public const int MaxVariants = 8;

    /// <summary>精确匹配当前采集前端指纹对应的变体。</summary>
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
    /// 合并 <paramref name="variant"/> 到当前声纹档案：相同指纹按 <see cref="SpeakerPurposeBank"/> 合并并刷新提供方元数据；
    /// 超过 <see cref="MaxVariants"/> 时按 <see cref="SpeakerProfileVariant.CreatedAt"/> LRU 淘汰最旧变体。
    /// </summary>
    public SpeakerProfile WithVariant(SpeakerProfileVariant variant, DateTimeOffset updatedAtUtc, SpeakerProfileProvider? updatedProvider = null)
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
            CreatedAt = updatedAtUtc,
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