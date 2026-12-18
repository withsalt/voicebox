namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Point-in-time snapshot of the recent owner match prior for one evaluation.</summary>
internal readonly record struct RecentOwnerMatchSnapshot(
    long RunGeneration,
    bool HasMatch,
    long StreamEpoch,
    long EvidenceEndSampleExclusive,
    long PlaybackSamplesSinceMatch = 0)
{
    public bool AppliesTo(in SpeakerEvidenceQuery query, SpeakerPurposePolicy policy)
    {
        if (policy.RecentOwnerPriorSamples <= 0 || !HasMatch || StreamEpoch != query.StreamEpoch)
            return false;

        long referenceStart = query.HasFocusInterval ? query.FocusStartSample : query.CandidateStartSample;
        if (referenceStart <= EvidenceEndSampleExclusive)
            return false;

        long elapsed = referenceStart - EvidenceEndSampleExclusive;
        long effectiveElapsed = Math.Max(0L, elapsed - Math.Max(0L, PlaybackSamplesSinceMatch));
        return effectiveElapsed <= policy.RecentOwnerPriorSamples;
    }
}
