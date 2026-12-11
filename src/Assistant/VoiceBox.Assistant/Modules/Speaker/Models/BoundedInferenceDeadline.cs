namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Unified, allocation-free bounded inference deadline tracker shared by <c>VadSpeakerGate</c>,
/// <c>NearEndSpeakerCandidate</c>, and <c>WakeupSpeakerAuthorization</c>. Tracks per-window
/// inference start timestamps against an injected <see cref="TimeProvider"/> so repeated polls of
/// the same pending window never extend its deadline, while advancing to a new window gets a fresh budget.
/// </summary>
internal struct BoundedInferenceDeadline
{
    private long _readyTimestamp;
    private long _windowStart;
    private long _windowEnd;
    private bool _armed;

    public bool IsArmed => _armed;

    public void Reset()
    {
        _armed = false;
        _readyTimestamp = -1;
        _windowStart = -1;
        _windowEnd = -1;
    }

    /// <summary>
    /// Updates the per-window inference deadline for <paramref name="result"/>. When
    /// <paramref name="result"/> is not <see cref="SpeakerVerificationReason.WaitingForInference"/>
    /// (or is final), the deadline resets and <paramref name="remaining"/> is <see cref="Timeout.InfiniteTimeSpan"/>.
    /// Returns true if the active pending window has exceeded <paramref name="budget"/>.
    /// </summary>
    public bool ObservePendingWindow(in SpeakerVerificationResult result, TimeProvider clock, TimeSpan budget, out TimeSpan remaining)
        => ObservePendingWindow(in result, clock.GetTimestamp(), clock, budget, out remaining);

    public bool ObservePendingWindow(in SpeakerVerificationResult result, long nowTimestamp, TimeProvider clock, TimeSpan budget, out TimeSpan remaining)
    {
        remaining = Timeout.InfiniteTimeSpan;
        if (result.IsFinal || result.Reason != SpeakerVerificationReason.WaitingForInference)
        {
            Reset();
            return false;
        }

        bool hasWindow = result.PendingWindowStartSample >= 0 && result.PendingWindowEndSampleExclusive > result.PendingWindowStartSample;
        if (!_armed || (hasWindow && (_windowStart != result.PendingWindowStartSample || _windowEnd != result.PendingWindowEndSampleExclusive)))
        {
            _armed = true;
            _readyTimestamp = nowTimestamp;
        }

        if (hasWindow)
        {
            _windowStart = result.PendingWindowStartSample;
            _windowEnd = result.PendingWindowEndSampleExclusive;
        }

        remaining = budget - clock.GetElapsedTime(_readyTimestamp, nowTimestamp);
        return remaining <= TimeSpan.Zero;
    }

    /// <summary>
    /// Arms a simple elapsed-time wait on first call and returns true while elapsed time remains
    /// strictly below <paramref name="budget"/>.
    /// </summary>
    public bool IsWithinBudget(TimeProvider clock, TimeSpan budget)
    {
        long now = clock.GetTimestamp();
        if (!_armed)
        {
            _armed = true;
            _readyTimestamp = now;
        }

        return clock.GetElapsedTime(_readyTimestamp, now) < budget;
    }

    public TimeSpan GetRemaining(TimeProvider clock, TimeSpan budget)
    {
        if (!_armed)
            return budget;

        TimeSpan remaining = budget - clock.GetElapsedTime(_readyTimestamp, clock.GetTimestamp());
        return remaining > TimeSpan.Zero ? remaining : TimeSpan.Zero;
    }
}
