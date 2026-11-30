namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Cached outcome of one evaluated raw window or compacted segment on the identity timeline,
/// retaining the normalized embedding and acoustic quality so live competitor/cohort re-scoring and
/// multi-window embedding fusion never require re-running model inference.
/// </summary>
internal sealed class SpeakerWindowEvidence
{
    private readonly Dictionary<SpeakerPurposeBank, SpeakerWindowScore> _scores = new();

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
        long competitorGeneration = 0)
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
        CompetitorGeneration = competitorGeneration;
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
    public long CompetitorGeneration { get; }

    public int EffectiveSpeechSamples => CompactedStats.CompactedSamples > 0 ? CompactedStats.CompactedSamples : Quality.SpeechSamples;

    public void SetScore(SpeakerPurposeBank bank, SpeakerWindowScore score) => _scores[bank] = score;

    public bool TryGetScore(SpeakerPurposeBank bank, out SpeakerWindowScore score) => _scores.TryGetValue(bank, out score);
}
