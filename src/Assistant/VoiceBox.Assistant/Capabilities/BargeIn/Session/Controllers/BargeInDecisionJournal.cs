using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;

/// <summary>无状态打断决策诊断日志器（仅接收原始值参数，零跨能力依赖）。</summary>
internal sealed class BargeInDecisionJournal
{
    private readonly int _listeningMinDurationMs;
    private readonly float _listeningMinRms;
    private readonly PcmFormat _format;
    private readonly ILogger _logger;

    public BargeInDecisionJournal(int listeningMinDurationMs, float listeningMinRms, PcmFormat format, ILogger logger)
    {
        if (!format.IsValid)
            throw new ArgumentOutOfRangeException(nameof(format), "Audio format must be valid.");
        _listeningMinDurationMs = listeningMinDurationMs;
        _listeningMinRms = listeningMinRms;
        _format = format;
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public void RecordConfirmed(long turnId, in BargeInDecisionDiagnostics diagnostics)
    {
        if (!_logger.IsEnabled(LogLevel.Debug))
            return;

        _logger.LogDebug(
            "Barge-in acoustic authorization: turnId={TurnId}, frames={Frames}, accepted={AcceptedFrames}, echoLike={EchoLikeFrames}, "
            + "acceptedMs={AcceptedMs:F0}, scoreMs={ScoreMs:F0}, peakScoreMs={PeakScoreMs:F0}, reason={Reason}.",
            turnId,
            diagnostics.FrameCount,
            diagnostics.AcceptedFrameCount,
            diagnostics.EchoLikeFrameCount,
            diagnostics.AcceptedDurationMs,
            diagnostics.ScoreDurationMs,
            diagnostics.PeakScoreDurationMs,
            diagnostics.LastRejectReason ?? "none");
    }

    public void LogDiscardedListeningCandidate(long turnId, int discardedSamples, float discardedRms)
    {
        if (!_logger.IsEnabled(LogLevel.Debug))
            return;

        _logger.LogDebug(
            "Discarded listening candidate: turnId={TurnId}, samples={Samples} ({DurationMs:F0}ms), rms={Rms:F4}, threshold={MinDurationMs}ms/{MinRms:F4}.",
            turnId,
            discardedSamples,
            _format.SamplesToMilliseconds(discardedSamples),
            discardedRms,
            _listeningMinDurationMs,
            _listeningMinRms);
    }

    public void RecordDiscardedPlaybackCandidate(long turnId, int discardedSamples, float discardedRms, AssistantState currentState)
    {
        if (!_logger.IsEnabled(LogLevel.Debug))
            return;

        _logger.LogDebug(
            "Discarded barge-in candidate: state={State}, turnId={TurnId}, samples={Samples} ({DurationMs:F0}ms), rms={Rms:F4}.",
            currentState,
            turnId,
            discardedSamples,
            _format.SamplesToMilliseconds(discardedSamples),
            discardedRms);
    }
}