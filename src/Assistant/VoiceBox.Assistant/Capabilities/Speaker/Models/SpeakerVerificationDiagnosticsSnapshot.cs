namespace VoiceBox.Assistant.Capabilities.Speaker.Models;

internal readonly record struct SpeakerVerificationDiagnosticsSnapshot(
    long Queries,
    long Matches,
    long Pending,
    long Mismatches,
    long InsufficientEvidence,
    long Unavailable,
    long InferenceCompleted,
    long InferenceLatencyTicks,
    long InferenceLatencyMaxTicks,
    long TimelineGaps,
    long AudioExpired,
    long InvalidFrames,
    long AppendedFrames,
    long MissingSamples,
    long FinalCandidates,
    long TimestampFrequency = TimeSpan.TicksPerSecond)
{
    public double AverageInferenceMilliseconds
        => InferenceCompleted == 0 || TimestampFrequency <= 0 ? 0 : InferenceLatencyTicks * 1000d / TimestampFrequency / InferenceCompleted;

    public double MaxInferenceMilliseconds
        => InferenceLatencyMaxTicks <= 0 || TimestampFrequency <= 0 ? 0 : InferenceLatencyMaxTicks * 1000d / TimestampFrequency;
}