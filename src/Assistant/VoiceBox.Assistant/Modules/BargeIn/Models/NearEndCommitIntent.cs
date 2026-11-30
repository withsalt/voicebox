namespace VoiceBox.Assistant.Modules.BargeIn.Models;

/// <summary>
/// Pure commit decision produced by <see cref="Policies.NearEndCapturePlanner.PlanCommit"/>:
/// either register a deferred pending capture or start direct feed immediately.
/// </summary>
internal readonly record struct NearEndCommitIntent
{
    private NearEndCommitIntent(
        bool isPending,
        NearEndCapturePlan pendingPlan,
        long firstFeedSample,
        bool rebasedAfterStreamEpochChange,
        double speechDurationMs,
        NearEndSpeechOrigin speechOrigin)
    {
        IsPending = isPending;
        PendingPlan = pendingPlan;
        FirstFeedSample = firstFeedSample;
        RebasedAfterStreamEpochChange = rebasedAfterStreamEpochChange;
        SpeechDurationMs = speechDurationMs;
        SpeechOrigin = speechOrigin;
    }

    public bool IsPending { get; }

    public NearEndCapturePlan PendingPlan { get; }

    public long FirstFeedSample { get; }

    public bool RebasedAfterStreamEpochChange { get; }

    public double SpeechDurationMs { get; }

    public NearEndSpeechOrigin SpeechOrigin { get; }

    public static NearEndCommitIntent Pending(NearEndCapturePlan pendingPlan, double speechDurationMs, NearEndSpeechOrigin speechOrigin)
        => new(isPending: true, pendingPlan, firstFeedSample: 0, rebasedAfterStreamEpochChange: false, speechDurationMs, speechOrigin);

    public static NearEndCommitIntent Immediate(long firstFeedSample, bool rebased, double speechDurationMs, NearEndSpeechOrigin speechOrigin)
        => new(isPending: false, pendingPlan: default, firstFeedSample, rebased, speechDurationMs, speechOrigin);
}
