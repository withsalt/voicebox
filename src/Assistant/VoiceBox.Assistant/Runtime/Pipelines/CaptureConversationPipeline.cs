using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Contracts;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;

namespace VoiceBox.Assistant.Runtime.Pipelines;

/// <summary>
/// Wakeup-gated capture conversation path. Speaker evidence is a separate router sink so this
/// pipeline never fans out independently past a wake-word short-circuit; VAD only sees frames
/// the gate routes to conversation.
/// </summary>
internal sealed class CaptureConversationPipeline : IProcessedCaptureFrameSink
{
    private readonly WakeupSessionGate? _wakeup;
    private readonly InputGate _gate;
    private readonly IVoiceActivityDetectService _vad;
    private readonly ActiveNearEndConversationView _conversation;
    private readonly IRuntimeLivenessView _runtime;
    private readonly PlaybackStartupGuard _playbackStartupGuard;
    private readonly ControlMailbox _mailbox;
    private readonly SpeechBoundaryIngress _wakeupReplayAuthorization;
    private readonly NearEndCoordinator? _nearEnd;
    private readonly ILogger _logger;

    public CaptureConversationPipeline(
        WakeupSessionGate? wakeup,
        InputGate gate,
        IVoiceActivityDetectService vad,
        ActiveNearEndConversationView conversation,
        IRuntimeLivenessView runtime,
        PlaybackStartupGuard playbackStartupGuard,
        ControlMailbox mailbox,
        SpeechBoundaryIngress wakeupReplayAuthorization,
        NearEndCoordinator? nearEnd,
        ILogger logger)
    {
        _wakeup = wakeup;
        _gate = gate ?? throw new ArgumentNullException(nameof(gate));
        _vad = vad ?? throw new ArgumentNullException(nameof(vad));
        _conversation = conversation ?? throw new ArgumentNullException(nameof(conversation));
        _runtime = runtime ?? throw new ArgumentNullException(nameof(runtime));
        _playbackStartupGuard = playbackStartupGuard ?? throw new ArgumentNullException(nameof(playbackStartupGuard));
        _mailbox = mailbox ?? throw new ArgumentNullException(nameof(mailbox));
        _wakeupReplayAuthorization = wakeupReplayAuthorization ?? throw new ArgumentNullException(nameof(wakeupReplayAuthorization));
        _nearEnd = nearEnd;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public void OnProcessedCapture(in ProcessedCaptureFrame frame)
    {
        ReadOnlySpan<float> raw = frame.Audio.Span;
        if (_runtime.IsStopping) return;
        if (raw.IsEmpty) return;

        try
        {
            if (_wakeup is not null)
            {
                // 超时只在"真正空闲" (Idle 且无语音候选) 时判定: 回合进行中或候选累积期间
                // 切回待唤醒会把用户语音掐断在半截 (模式切换后音频只进 KWS, VAD 冻在 mid-speech)。
                if (_conversation.IsIdleWithoutCandidate)
                {
                    WakeupTimeoutDecision timeout = _wakeup.CheckIdleTimeout();
                    if (timeout.ModeChanged)
                    {
                        var timeoutDecision = new WakeupAudioDecision(
                            WakeupAudioRoute.WakeDetectorOnly,
                            null,
                            null,
                            WakeupTriggerKind.None,
                            timeout.OldMode,
                            timeout.NewMode,
                            true);
                        _ = _mailbox.TryEnqueueCritical(ControlMessage.WakeupObserved(timeoutDecision));
                    }
                }

                WakeupAudioDecision decision = _wakeup.OnAudio(in frame);
                if (decision.ModeChanged || decision.Wakeup is not null)
                {
                    if (!_mailbox.TryEnqueueCritical(ControlMessage.WakeupObserved(decision)))
                        return;
                    if (decision.TriggerKind == WakeupTriggerKind.InSessionWakeup)
                        return;
                }

                if (decision.Route != WakeupAudioRoute.Conversation)
                    return;

                if (!_gate.IsOpen)
                    return;

                if (decision.TriggerKind == WakeupTriggerKind.InitialWakeup)
                {
                    _vad.Reset();
                    if (decision.ReplayAudio is { Length: > 0 } replay)
                    {
                        _wakeupReplayAuthorization.BeginWakeupReplay();
                        try
                        {
                            _vad.Predict(replay);
                        }
                        finally
                        {
                            _wakeupReplayAuthorization.EndWakeupReplay();
                        }
                    }
                    return;
                }
            }
            else if (!_gate.IsOpen)
            {
                return;
            }

            if (_playbackStartupGuard.IsActive)
            {
                // The startup guard suppresses authorization only. Keep the main-AEC
                // timeline continuous so speech that starts during the guard remains
                // available as recognition pre-roll once barge-in is confirmed.
                _ = _nearEnd?.ObserveRecognitionAudio(in frame);
                return;
            }

            if (_nearEnd is null)
            {
                _vad.Predict(raw);
                return;
            }

            // VAD may resume speech on the very frame that catches up to a pending endpoint.
            // Observe it before clipping the PCM, but hold finalization until both finish so
            // a synchronous endpoint (or a concurrent DTD callback) cannot outrun this feed.
            _nearEnd.BeginEndpointObservation();
            try
            {
                MainAudioObservation observation = _nearEnd.ObserveRecognitionAudio(in frame);
                try
                {
                    // DTD still owns authorization; VAD contributes onset/endpoint timing.
                    _vad.Predict(raw);
                }
                finally
                {
                    _nearEnd.FeedFromRecognitionAudio(raw, observation);
                }
            }
            finally
            {
                _nearEnd.CompleteEndpointObservation();
            }
        }
        catch (ObjectDisposedException ex) when (_runtime.IsStopping)
        {
            _logger.LogDebug(ex, "忽略停止过程中的输入音频回调。");
        }
        catch (Exception ex)
        {
            _logger.LogError(ex, "输入音频处理失败, 已跳过当前音频块。");
        }
    }
}
