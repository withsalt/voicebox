using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Configuration;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Diagnostics.Benchmarking;

/// <summary>
/// Passive observation point for offline benchmarks. It records the exact production DTD
/// decision and never changes runtime state.
/// </summary>
internal sealed class VoiceAssistantBenchmarkProbe
{
    internal readonly record struct ControlTraceEntry(long Sequence, string Stage, long CaptureSamplePosition, long TurnId, long OperationId, string? Detail);

    internal readonly record struct Snapshot(
        BargeInDecision Decision,
        BargeInDecision? AcceptedDecision,
        float PeakNearEndProbability,
        float PeakSmoothedNearEndProbability,
        RenderAwareBargeInSnapshot Detector,
        bool PlaybackActive,
        bool RenderActive,
        ActiveNearEndDiagnosticSnapshot Coordinator,
        AssistantState AssistantState,
        bool IsSpeakingWithoutPendingCandidate);

    internal sealed record BenchmarkTuningOverrides
    {
        public float? WakeupThreshold { get; init; }
        public float? BargeInThreshold { get; init; }
        public float? SingleTalkThreshold { get; init; }
        public float? HighConfidenceThreshold { get; init; }
        public int? InferenceTimeoutMs { get; init; }
        public int? ActiveNearEndWindowMs { get; init; }
        public bool? EnableLinearAecForSpeakerVerification { get; init; }

        public void ApplyTo(AssistantInternalOptions options)
        {
            if (WakeupThreshold is { } wakeup)
                options.Speaker.WakeupThreshold = wakeup;
            if (BargeInThreshold is { } bargeIn)
                options.Speaker.BargeInThreshold = bargeIn;
            if (SingleTalkThreshold is { } singleTalk)
                options.Speaker.SingleTalkThreshold = singleTalk;
            if (HighConfidenceThreshold is { } high)
                options.Speaker.HighConfidenceThreshold = high;
            if (InferenceTimeoutMs is { } timeout)
                options.Speaker.InferenceTimeoutMs = timeout;
            if (ActiveNearEndWindowMs is { } window)
                options.BargeIn.ActiveNearEndWindowMs = window;
            if (EnableLinearAecForSpeakerVerification is { } linearAec)
                options.BargeIn.EnableLinearAecForSpeakerVerification = linearAec;
        }
    }

    private readonly object _lock = new();
    private readonly List<ControlTraceEntry> _controlTrace = [];
    private Func<bool>? _isInterruptionAdmissionsSettled;
    private Func<long>? _getCaptureSamplePosition;
    private long _controlTraceSequence;
    private BargeInDecision _highestDecision;
    private BargeInDecision? _acceptedDecision;
    private float _peakNearEndProbability;
    private float _peakSmoothedNearEndProbability;
    private RenderAwareBargeInSnapshot _detector;
    private ActiveNearEndDiagnosticSnapshot _coordinator;
    private bool _playbackActive;
    private AssistantState _assistantState;
    private bool _isSpeakingWithoutPendingCandidate;

    public bool InterruptionAdmissionsSettled => _isInterruptionAdmissionsSettled?.Invoke() ?? true;

    public void AttachInterruptionAdmissionCheck(Func<bool> isSettled)
        => _isInterruptionAdmissionsSettled = isSettled ?? throw new ArgumentNullException(nameof(isSettled));

    public void AttachCapturePosition(Func<long> getCaptureSamplePosition)
        => _getCaptureSamplePosition = getCaptureSamplePosition ?? throw new ArgumentNullException(nameof(getCaptureSamplePosition));

    public void ObserveAcceptedBargeIn(in BargeInDecision decision)
    {
        lock (_lock)
            _acceptedDecision = decision;
    }

    public void ObserveControlTrace(string stage, long turnId = 0, long operationId = 0, string? detail = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(stage);
        long capturePosition;
        try { capturePosition = _getCaptureSamplePosition?.Invoke() ?? -1; }
        catch (ObjectDisposedException) { capturePosition = -1; }
        lock (_lock)
        {
            _controlTrace.Add(new ControlTraceEntry(Interlocked.Increment(ref _controlTraceSequence), stage, capturePosition, turnId, operationId, detail));
        }
    }

    public ControlTraceEntry[] GetControlTrace()
    {
        lock (_lock)
            return _controlTrace.ToArray();
    }

    public void Observe(
        BargeInDecision decision,
        RenderAwareBargeInSnapshot detector,
        bool startupGuardActive,
        bool playbackActive,
        ActiveNearEndDiagnosticSnapshot coordinator,
        AssistantState assistantState,
        bool isSpeakingWithoutPendingCandidate)
    {
        lock (_lock)
        {
            if (detector.HasObservation)
            {
                _peakNearEndProbability = Math.Max(_peakNearEndProbability, detector.LatestProbability);
                _peakSmoothedNearEndProbability = Math.Max(_peakSmoothedNearEndProbability, detector.LatestSmoothedProbability);
            }

            if (startupGuardActive || decision.PeakScoreDurationMs < _highestDecision.PeakScoreDurationMs)
                return;

            _highestDecision = decision;
            _detector = detector;
            _playbackActive = playbackActive;
            _coordinator = coordinator;
            _assistantState = assistantState;
            _isSpeakingWithoutPendingCandidate = isSpeakingWithoutPendingCandidate;
        }
    }

    public Snapshot GetSnapshot()
    {
        lock (_lock)
        {
            return new Snapshot(
                _highestDecision,
                _acceptedDecision,
                _peakNearEndProbability,
                _peakSmoothedNearEndProbability,
                _detector,
                _playbackActive,
                _detector.RenderStatus == RenderTimelineStatus.Valid,
                _coordinator,
                _assistantState,
                _isSpeakingWithoutPendingCandidate);
        }
    }

    public void ObserveControlPlaneProgress(ActiveNearEndDiagnosticSnapshot coordinator, AssistantState assistantState, bool isSpeakingWithoutPendingCandidate)
    {
        lock (_lock)
        {
            _coordinator = coordinator;
            _assistantState = assistantState;
            _isSpeakingWithoutPendingCandidate = isSpeakingWithoutPendingCandidate;
        }
    }
}
