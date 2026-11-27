namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Receipt returned by <see cref="Evidence.SpeakerInferenceScheduler.TrySchedule"/> containing the
/// scheduling outcome and the actual in-flight window owned by the candidate when applicable.
/// </summary>
internal readonly record struct SpeakerScheduleReceipt(SpeakerScheduleResult Result, SpeakerSampleRange PendingWindow, bool IsInFlight)
{
    public bool HasPendingWindow => IsInFlight && PendingWindow.IsValid;

    public static SpeakerScheduleReceipt Stopped => new(SpeakerScheduleResult.Stopped, SpeakerSampleRange.Empty, false);

    public static SpeakerScheduleReceipt Overloaded => new(SpeakerScheduleResult.Overloaded, SpeakerSampleRange.Empty, false);

    public static SpeakerScheduleReceipt PrefetchRejected => new(SpeakerScheduleResult.PrefetchRejected, SpeakerSampleRange.Empty, false);

    public static SpeakerScheduleReceipt AlreadyPublished => new(SpeakerScheduleResult.AlreadyKnown, SpeakerSampleRange.Empty, false);

    public static SpeakerScheduleReceipt Queued(SpeakerSampleRange window) => new(SpeakerScheduleResult.Queued, window, true);

    public static SpeakerScheduleReceipt AlreadyInFlight(SpeakerSampleRange window) => new(SpeakerScheduleResult.AlreadyKnown, window, true);

    public static SpeakerScheduleReceipt CandidateBusy(SpeakerSampleRange actualWindow) => new(SpeakerScheduleResult.CandidateBusy, actualWindow, true);
}
