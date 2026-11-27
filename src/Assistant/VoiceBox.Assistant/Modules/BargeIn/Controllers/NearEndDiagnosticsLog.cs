using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.BargeIn.Controllers;

/// <summary>
/// Stateless structured debug logging helpers for <see cref="NearEndDataPlane"/>.
/// Always called outside data-plane locks with pre-snapshotted values.
/// </summary>
internal static class NearEndDiagnosticsLog
{
    public static void LogPendingCaptureRegistered(ILogger logger, long turnId, string planSource, long planStart, long mainEnd, long streamEpoch, int feedsInFlight)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        logger.LogDebug(
            "主动近端 barge-in 登记待采集: turnId={TurnId}, planSource={PlanSource}, planStart={PlanStart}, " +
            "mainEnd={MainEnd}, epoch={StreamEpoch}, feedsInFlight={FeedsInFlight}.",
            turnId,
            planSource,
            planStart,
            mainEnd,
            streamEpoch,
            feedsInFlight);
    }

    public static void LogRebasedAfterStreamEpochChange(ILogger logger, long turnId, long selectedEnd, long rebasedFeedStart, long committedEpoch)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        logger.LogDebug(
            "近端确认在 stream epoch 变化后重定位: turnId={TurnId}, selectedEnd={SelectedEnd}, " +
            "rebasedFeedStart={RebasedFeedStart}, committedEpoch={CommittedEpoch}.",
            turnId,
            selectedEnd,
            rebasedFeedStart,
            committedEpoch);
    }

    public static void LogPendingCaptureActivated(ILogger logger, long turnId, long streamEpoch, long startSample, long endSampleExclusive, bool rebased)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        if (rebased)
        {
            logger.LogDebug(
                "近端待采集在 stream epoch 变化后重定位: turnId={TurnId}, feedStart={FeedStart}, epoch={StreamEpoch}.",
                turnId,
                startSample,
                streamEpoch);
        }
        else
        {
            logger.LogDebug(
                "主动近端 barge-in 开始捕获: turnId={TurnId}, feed=[{FeedStart},{FeedEnd}), epoch={StreamEpoch}, rebased={Rebased}.",
                turnId,
                startSample,
                endSampleExclusive,
                streamEpoch,
                rebased);
        }
    }

    public static void LogPendingCaptureExpired(ILogger logger, long turnId, long planStart, long mainEnd, bool finalized)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        logger.LogDebug(
            "近端待采集超时收尾: turnId={TurnId}, planStart={PlanStart}, mainEnd={MainEnd}, finalized={Finalized}.",
            turnId,
            planStart,
            mainEnd,
            finalized);
    }

    public static void LogCommandDenied(ILogger logger, string outcome, long candidateId, long ownerTurnId, in SpeakerVerificationResult verdict, in BargeInDecision decision)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        logger.LogDebug(
            "{Outcome}: candidate={CandidateId}, ownerTurnId={OwnerTurnId}, status={Status}, reason={Reason}, " +
            "score={Score:F4}, threshold={Threshold:F4}, observed={Observed}, matched={Matched}/{Required}, " +
            "dtdInterrupt={DtdInterrupt}, decisionReason={DecisionReason}, range=[{StartSample},{EndSample}), epoch={StreamEpoch}. 原播放继续。",
            outcome,
            candidateId,
            ownerTurnId,
            verdict.Status,
            verdict.Reason,
            verdict.Score,
            verdict.Threshold,
            verdict.ObservedWindows,
            verdict.MatchedWindows,
            verdict.RequiredMatches,
            decision.Action == BargeInAction.Interrupt,
            decision.Reason,
            decision.StartSample,
            decision.EndSampleExclusive,
            decision.StreamEpoch);
    }

    public static void LogCommandAuthorized(ILogger logger, long ownerTurnId, long streamEpoch, in SpeakerVerificationResult verdict, in BargeInDecision decision)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        logger.LogDebug(
            "command-authorized: candidate={CandidateId}, ownerTurnId={OwnerTurnId}, reason={Reason}, " +
            "score={Score:F4}, threshold={Threshold:F4}, matched={Matched}/{Required}, dtdInterrupt={DtdInterrupt}, " +
            "range=[{StartSample},{EndSample}), epoch={StreamEpoch}.",
            verdict.CandidateId,
            ownerTurnId,
            verdict.Reason,
            verdict.Score,
            verdict.Threshold,
            verdict.MatchedWindows,
            verdict.RequiredMatches,
            decision.Action == BargeInAction.Interrupt,
            verdict.EvidenceStartSample,
            verdict.EvidenceEndSampleExclusive,
            streamEpoch);
    }

    public static void LogSpeakerCandidateCreated(
        ILogger logger,
        SpeakerCandidateId candidateId,
        long ownerTurnId,
        in BargeInDecision decision,
        long mainStartSample,
        bool strongUpstreamEvidence,
        string trigger)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        logger.LogDebug(
            "主动近端 barge-in 创建说话人候选(并行 DTD): candidate={CandidateId}, ownerTurnId={OwnerTurnId}, " +
            "decisionAction={Action}, decisionReason={DecisionReason}, scoreMs={ScoreMs:F0}/{RequiredMs:F0}, " +
            "range=[{StartSample},{EndSample}), speakerAnchor={SpeakerAnchor}, strongUpstream={StrongUpstream}, epoch={StreamEpoch}, trigger={Trigger}.",
            candidateId,
            ownerTurnId,
            decision.Action,
            decision.Reason,
            decision.ScoreDurationMs,
            decision.RequiredDurationMs,
            decision.StartSample,
            decision.EndSampleExclusive,
            mainStartSample,
            strongUpstreamEvidence,
            decision.StreamEpoch,
            trigger);
    }

    public static void LogTimelineCandidateCreated(ILogger logger, in BargeInDecision decision)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        logger.LogDebug(
            "主动近端 barge-in 创建时间线候选: decisionReason={DecisionReason}, " +
            "scoreMs={ScoreMs:F0}/{RequiredMs:F0}, range=[{StartSample},{EndSample}), epoch={StreamEpoch}.",
            decision.Reason,
            decision.ScoreDurationMs,
            decision.RequiredDurationMs,
            decision.StartSample,
            decision.EndSampleExclusive,
            decision.StreamEpoch);
    }

    public static void LogCandidateCannotStart(ILogger logger, string outcome, in BargeInDecision decision)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        logger.LogDebug(
            "主动近端 barge-in 候选无法启动: outcome={Outcome}, decisionReason={DecisionReason}, " +
            "scoreMs={ScoreMs:F0}/{RequiredMs:F0}, range=[{StartSample},{EndSample}), epoch={StreamEpoch}.",
            outcome,
            decision.Reason,
            decision.ScoreDurationMs,
            decision.RequiredDurationMs,
            decision.StartSample,
            decision.EndSampleExclusive,
            decision.StreamEpoch);
    }

    public static void LogConfirmationQueued(ILogger logger, long candidateId, bool ready, in NearEndCapturePlan plan, long mainEnd)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        logger.LogDebug(
            "主动近端 barge-in 已提交确认: candidate={CandidateId}, ready={Ready}, planSource={PlanSource}, " +
            "planStart={PlanStart}, mainEnd={MainEnd}, epoch={StreamEpoch}.",
            candidateId,
            ready,
            plan.Source,
            plan.StartSample,
            mainEnd,
            plan.StreamEpoch);
    }

    public static void LogCaptureStarted(ILogger logger, AssistantAudioFormat audioFormat, long turnId, in ActiveNearEndPreRollSelection preRoll)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        long mainLeadSamples = preRoll.SelectedEndSample - preRoll.DecisionEndSample;
        logger.LogDebug(
            "主动近端 barge-in 开始捕获: turnId={TurnId}, preRollSource={PreRollSource}, " +
            "preRollSamples={PreRollSamples}, preRollMs={PreRollMs:F0}, epoch={StreamEpoch}, " +
            "decision=[{DecisionStart},{DecisionEnd}), selected=[{SelectedStart},{SelectedEnd}), " +
            "mainLead={MainLeadSamples}/{MainLeadMs:F0}ms.",
            turnId,
            preRoll.Source,
            preRoll.Samples,
            audioFormat.SamplesToMilliseconds(preRoll.Samples),
            preRoll.StreamEpoch,
            preRoll.DecisionStartSample,
            preRoll.DecisionEndSample,
            preRoll.SelectedStartSample,
            preRoll.SelectedEndSample,
            mainLeadSamples,
            audioFormat.SamplesToMilliseconds(mainLeadSamples));
    }

    public static void LogCaptureEnded(
        ILogger logger,
        AssistantAudioFormat audioFormat,
        long turnId,
        TimeSpan speechDuration,
        string preRollSource,
        int preRollSamples,
        long directFeedSamples,
        ActiveEndDrainOutcome drainOutcome)
    {
        if (!logger.IsEnabled(LogLevel.Debug))
            return;

        long totalSamples = preRollSamples + directFeedSamples;
        logger.LogDebug(
            "主动近端 barge-in ASR 音频: turnId={TurnId}, preRollSource={PreRollSource}, preRoll={PreRollSamples}/{PreRollMs:F0}ms, direct={DirectSamples}/{DirectMs:F0}ms, total={TotalSamples}/{TotalMs:F0}ms, speechDuration={SpeechDurationMs:F0}ms, drain={DrainReason}, epoch={DrainStreamEpoch}, target={DrainTargetSample}, fedThrough={DrainFedThroughSample}, missing={DrainMissingSamples}/{DrainMissingMs:F0}ms.",
            turnId,
            preRollSource,
            preRollSamples,
            audioFormat.SamplesToMilliseconds(preRollSamples),
            directFeedSamples,
            audioFormat.SamplesToMilliseconds(directFeedSamples),
            totalSamples,
            audioFormat.SamplesToMilliseconds(totalSamples),
            speechDuration.TotalMilliseconds,
            drainOutcome.Reason,
            drainOutcome.StreamEpoch,
            drainOutcome.TargetSample,
            drainOutcome.FedThroughSample,
            drainOutcome.MissingSamples,
            audioFormat.SamplesToMilliseconds(drainOutcome.MissingSamples));
    }
}
