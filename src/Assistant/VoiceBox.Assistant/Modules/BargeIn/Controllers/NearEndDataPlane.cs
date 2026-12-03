using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.TurnBoundary.Contracts;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Thin composition facade for the real-time near-end module. Exposes the external ingress and
/// confirmation-store boundaries while delegating state ownership to <see cref="NearEndState"/>,
/// capture and ASR direct feeding to <see cref="NearEndCapturePipeline"/>, endpoint VAD alignment
/// to <see cref="NearEndEndpointCoordinator"/>, confirmation handoff to
/// <see cref="NearEndConfirmationCoordinator"/>, and mode-specific interruption triggering to
/// <see cref="INearEndTriggerStrategy"/>.
/// </summary>
internal sealed class NearEndDataPlane : INearEndConfirmationStore, ISpeechTimelineLocator
{
    private readonly NearEndState _state;
    private readonly INearEndTriggerStrategy _trigger;
    private readonly NearEndConfirmationCoordinator _confirmation;
    private readonly NearEndCapturePipeline _capture;
    private readonly NearEndEndpointCoordinator _endpoint;
    private readonly IActiveNearEndConversationView _conversation;
    private readonly IActiveNearEndDecisionSource _decisions;
    private readonly IRuntimeLivenessView _runtime;
    private readonly NearEndEffectExecutor _effects;

    public NearEndDataPlane(
        NearEndState state,
        INearEndTriggerStrategy trigger,
        NearEndConfirmationCoordinator confirmation,
        NearEndCapturePipeline capture,
        NearEndEndpointCoordinator endpoint,
        IActiveNearEndConversationView conversation,
        IActiveNearEndDecisionSource decisions,
        IRuntimeLivenessView runtime,
        NearEndEffectExecutor effects)
    {
        _state = state ?? throw new ArgumentNullException(nameof(state));
        _trigger = trigger ?? throw new ArgumentNullException(nameof(trigger));
        _confirmation = confirmation ?? throw new ArgumentNullException(nameof(confirmation));
        _capture = capture ?? throw new ArgumentNullException(nameof(capture));
        _endpoint = endpoint ?? throw new ArgumentNullException(nameof(endpoint));
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _decisions = decisions ?? throw new ArgumentNullException(nameof(decisions));
        _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        _effects = effects ?? throw new ArgumentNullException(nameof(effects));
    }

    public long CommandAuthorizedCount => _trigger.CommandAuthorizedCount;

    public long CommandDeniedCount => _trigger.CommandDeniedCount;

    public ActiveNearEndDiagnosticSnapshot GetDiagnosticSnapshot() => _state.GetDiagnosticSnapshot();

    public ActiveNearEndProcessingState GetProcessingState() => _state.GetProcessingState();

    public void ObserveEndpointSpeechStarted() => _endpoint.ObserveSpeechStarted();

    public void ObserveEndpointSpeechAudio(ReadOnlySpan<float> audio) => _endpoint.ObserveSpeechAudio(audio);

    public void ObserveUnownedEndpointSpeechEnded() => _endpoint.ObserveUnownedSpeechEnded();

    public void ObserveEndpointSpeechEnded(bool captureCommittedAfterEndpoint = false) => _endpoint.ObserveSpeechEnded(captureCommittedAfterEndpoint);

    public bool TryLocate(ReadOnlySpan<float> audio, out long streamEpoch, out long startSample, out long endSample)
        => _endpoint.TryLocate(audio, out streamEpoch, out startSample, out endSample);

    public void ObserveDuplexAudio(
        in DuplexAudioFrame frame,
        bool playbackStartupGuardActive,
        bool latestNearEndSpeech,
        out bool decisionEvaluated,
        out BargeInDecision decision)
    {
        decisionEvaluated = false;
        decision = default;
        if (playbackStartupGuardActive || !_state.Options.Enable || _runtime.IsStopping)
        {
            _trigger.OnTriggerSuspended();
            return;
        }

        long activeTurnId = _state.ReadActiveTurnIdVolatile();
        if (activeTurnId != 0)
        {
            // VAD 已接管 (directFeed=false) 时窗口决策不会被使用, 不必逐帧计算;
            // ObserveActiveDuplexFrame 内部仍持锁复核 turn/directFeed, 此处只是快速跳过。
            if (!_capture.IsDirectFeedActive(activeTurnId))
            {
                _trigger.OnTriggerSuspended();
                return;
            }

            decision = GetRecentDecision();
            decisionEvaluated = true;
            _capture.ObserveActiveDuplexFrame(activeTurnId, in frame, decision);
            return;
        }

        // 触发路径 (每帧执行): 先做无副作用的廉价短路, 再算窗口决策/预滚快照。
        if (_state.IsInCooldown())
            return;
        if (!_conversation.IsSpeakingWithoutPendingCandidate)
        {
            _trigger.OnConversationLeftSpeaking();
            return;
        }

        // Speaking 在 LLM 首个文本增量时就会建立，可能早于首个 TTS 音频入队。
        if (!_effects.IsPlaybackActive)
        {
            _trigger.OnPlaybackInactive();
            return;
        }

        if (_confirmation.ObserveQueuedDuplexFrame(in frame, latestNearEndSpeech))
            return;

        decision = GetRecentDecision();
        decisionEvaluated = true;
        _trigger.ProcessDuplexFrame(in frame, decision);
    }

    public void BeginEndpointObservation() => _capture.BeginEndpointObservation();

    public void CompleteEndpointObservation() => _capture.CompleteEndpointObservation();

    public MainAudioObservation ObserveRecognitionAudio(in ProcessedCaptureFrame frame) => _capture.ObserveRecognitionAudio(in frame);

    public void FeedFromRecognitionAudio(ReadOnlySpan<float> audio, MainAudioObservation observation) => _capture.FeedFromRecognitionAudio(audio, observation);

    public bool TryAcquire(long operationId, out NearEndConfirmationLease lease) => _confirmation.TryAcquire(operationId, out lease);

    public bool TryCommit(in NearEndConfirmationLease lease, in SpeakingDecision confirmed) => _confirmation.TryCommit(in lease, in confirmed);

    public void Abort(in NearEndConfirmationLease lease) => _confirmation.Abort(in lease);

    public bool StopCapture(long turnId, bool startCooldown) => _capture.StopCapture(turnId, startCooldown);

    public void Reset() => _capture.Reset();

    public void ClearAudioReservoirs(long playbackTurnId = 0) => _capture.ClearAudioReservoirs(playbackTurnId);

    public void AbortCapture(long turnId) => _capture.AbortCapture(turnId);

    private BargeInDecision GetRecentDecision()
        => _decisions.GetRecentDecision(TimeSpan.FromMilliseconds(_state.Options.ActiveNearEndWindowMs), _state.Options.MinDurationMs, _state.Options.MinRms);
}
