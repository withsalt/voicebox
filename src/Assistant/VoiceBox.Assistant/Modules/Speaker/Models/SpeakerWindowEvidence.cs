namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Cached outcome of one evaluated raw window or compacted segment on the identity timeline.
/// Stores only the normalized embedding and acoustic quality; bank/competitor scoring is computed
/// lazily on read in <see cref="Policies.SpeakerScoringBackend"/>.
/// </summary>
internal sealed class SpeakerWindowEvidence
{
    public SpeakerWindowEvidence(
        long streamEpoch,
        long startSample,
        long endSampleExclusive,
        SpeakerWindowEvidenceKind kind,
        SpeakerVerificationReason reason,
        SpeakerWindowQuality quality,
        SpeakerInferenceMode mode = SpeakerInferenceMode.RawWindow,
        float[]? embedding = null,
        SpeakerCompactedAudioStats compactedStats = default,
        SpeakerAsNormStats? cohortStats = null)
    {
        StreamEpoch = streamEpoch;
        StartSample = startSample;
        EndSampleExclusive = endSampleExclusive;
        Kind = kind;
        Reason = reason;
        Quality = quality;
        Mode = mode;
        Embedding = embedding;
        CompactedStats = compactedStats;
        CohortStats = cohortStats;
    }

    public long StreamEpoch { get; }
    public long StartSample { get; }
    public long EndSampleExclusive { get; }
    public SpeakerWindowEvidenceKind Kind { get; }
    public SpeakerVerificationReason Reason { get; }
    public SpeakerWindowQuality Quality { get; }
    public SpeakerInferenceMode Mode { get; }
    public float[]? Embedding { get; }
    public SpeakerCompactedAudioStats CompactedStats { get; }
    public SpeakerAsNormStats? CohortStats { get; }

    public int EffectiveSpeechSamples => CompactedStats.CompactedSamples > 0 ? CompactedStats.CompactedSamples : Quality.SpeechSamples;
}
