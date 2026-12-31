using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Runtime.Diagnostics;

/// <summary>
/// 离线基准测试被动观测探针。仅记录真实生产 DTD 与控制面决策，不修改任何运行时状态。
/// 通过 <see cref="IControlLoopObserver"/> 与 <see cref="ICapturePositionProvider"/> 解耦观测来源，零裸委托。
/// </summary>
internal sealed class VoiceAssistantBenchmarkProbe : IControlLoopObserver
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

    private readonly Lock _sync = new();
    private readonly List<ControlTraceEntry> _controlTrace = [];
    private ICapturePositionProvider? _capturePositionProvider;
    private int _pendingInterruptionAdmissions;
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

    public VoiceAssistantBenchmarkProbe(ICapturePositionProvider? capturePositionProvider = null)
    {
        _capturePositionProvider = capturePositionProvider;
    }

    public bool InterruptionAdmissionsSettled => Volatile.Read(ref _pendingInterruptionAdmissions) == 0;

    public void AttachCapturePosition(ICapturePositionProvider provider)
        => Volatile.Write(ref _capturePositionProvider, provider ?? throw new ArgumentNullException(nameof(provider)));

    public void OnInterruptionAdmissionEnqueued() => Interlocked.Increment(ref _pendingInterruptionAdmissions);

    public void OnInterruptionAdmissionSettled() => Interlocked.Decrement(ref _pendingInterruptionAdmissions);

    public void ObserveAcceptedBargeIn(in BargeInDecision decision)
    {
        lock (_sync)
            _acceptedDecision = decision;
    }

    public void ObserveControlTrace(string stage, long turnId = 0, long operationId = 0, string? detail = null)
    {
        ArgumentException.ThrowIfNullOrEmpty(stage);
        long capturePosition = -1;
        ICapturePositionProvider? provider = Volatile.Read(ref _capturePositionProvider);
        if (provider is not null)
        {
            try { capturePosition = provider.CurrentCaptureSamplePosition; }
            catch (ObjectDisposedException) { capturePosition = -1; }
        }

        lock (_sync)
        {
            long seq = Interlocked.Increment(ref _controlTraceSequence);
            _controlTrace.Add(new ControlTraceEntry(seq, stage, capturePosition, turnId, operationId, detail));
        }
    }

    public ControlTraceEntry[] GetControlTrace()
    {
        lock (_sync)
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
        lock (_sync)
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
        lock (_sync)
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
        lock (_sync)
        {
            _coordinator = coordinator;
            _assistantState = assistantState;
            _isSpeakingWithoutPendingCandidate = isSpeakingWithoutPendingCandidate;
        }
    }
}
