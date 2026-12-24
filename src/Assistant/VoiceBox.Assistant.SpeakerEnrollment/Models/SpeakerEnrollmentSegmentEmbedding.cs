namespace VoiceBox.Assistant.SpeakerEnrollment;

/// <summary>One accepted enrollment segment reduced to a normalized embedding plus its contiguous speech runs and statistics.</summary>
internal sealed record SpeakerEnrollmentSegmentEmbedding(
    SpeakerEnrollmentCondition Condition,
    int SegmentIndex,
    float[] Embedding,
    float[][] WindowEmbeddings,
    SpeakerEnrollmentSegmentQuality Quality,
    IReadOnlyList<float[]>? SpeechRuns = null);
