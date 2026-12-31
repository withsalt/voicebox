using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.State;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Session.Policies;

/// <summary>
/// 纯无状态近端采集前滚规划与提交/激活决策器（从可变 <see cref="NearEndCaptureState"/> 剥离）。
/// </summary>
internal static class BargeInCapturePlanner
{
    public static bool TryBuildPlan(
        in BargeInDecision decision,
        NearEndTimeline timeline,
        long candidateStreamEpoch,
        long candidateMainStartSample,
        BargeInRuntimeOptions options,
        PcmFormat format,
        out NearEndCapturePlan plan)
    {
        plan = default;
        int preRollSamples = options.PreRollSamples;
        long maxAgeSamples = options.MaxCandidateAgeSamples;
        long recognitionLimitSamples = options.RecognitionAudioLimitSamples;
        if (timeline.TryGetCandidateStart(in decision, maxAgeSamples, out long vadStreamEpoch, out long vadStartSample, out bool waitForLocation))
        {
            long startSample = ClampStartToRecognitionLimit(Math.Max(0, vadStartSample - preRollSamples), in decision, vadStreamEpoch, recognitionLimitSamples);
            plan = new NearEndCapturePlan(
                vadStreamEpoch,
                startSample,
                "main-vad-timeline",
                !timeline.IsCurrentUnowned,
                PreferEndpointVadStart: false,
                Ready: false);
            return true;
        }

        if (candidateMainStartSample >= 0)
        {
            bool hasTimelineBounds = timeline.TryGetBounds(out long timelineEpoch, out _, out long timelineEnd) && timelineEpoch == candidateStreamEpoch;
            long fallbackEnd = hasTimelineBounds ? timelineEnd : -1;
            long rawStart = Math.Max(0, candidateMainStartSample - preRollSamples);
            long startSample = ClampStartToRecognitionLimit(rawStart, in decision, candidateStreamEpoch, recognitionLimitSamples, fallbackEnd);
            plan = new NearEndCapturePlan(
                candidateStreamEpoch,
                startSample,
                "main-candidate",
                EndpointVadCandidate: false,
                PreferEndpointVadStart: waitForLocation,
                Ready: false);
            return true;
        }

        if (!NearEndDecisionRules.HasUsableTimeline(in decision))
            return false;

        long historyStart = ComputeDecisionHistoryStart(in decision, options, format, preRollSamples);
        long clampedHistoryStart = ClampStartToRecognitionLimit(historyStart, in decision, decision.StreamEpoch, recognitionLimitSamples);
        plan = new NearEndCapturePlan(
            decision.StreamEpoch,
            clampedHistoryStart,
            "main-timeline",
            EndpointVadCandidate: false,
            PreferEndpointVadStart: waitForLocation,
            Ready: false);
        return true;
    }

    public static bool TryResolvePlanSegment(
        in NearEndCapturePlan plan,
        in BargeInDecision decision,
        NearEndTimeline timeline,
        int maxSamples,
        out ActiveNearEndPreRollSelection selection,
        out AudioSegment segment,
        out long trackGeneration)
    {
        segment = AudioSegment.Empty;
        trackGeneration = 0;
        selection = default;
        if (maxSamples <= 0 || !timeline.TryGetBounds(out long streamEpoch, out long retainedStart, out long endSample) || streamEpoch != plan.StreamEpoch)
            return false;

        long selectedStartSample = Math.Max(plan.StartSample, retainedStart);
        if (selectedStartSample >= endSample)
            return false;

        long length = endSample - selectedStartSample;
        if (length > maxSamples)
            return false;

        int samples = checked((int)length);
        segment = new AudioSegment(streamEpoch, selectedStartSample, endSample);
        trackGeneration = timeline.TrackGeneration;
        selection = new ActiveNearEndPreRollSelection(
            plan.Source,
            samples,
            plan.StreamEpoch,
            decision.StartSample,
            decision.EndSampleExclusive,
            selectedStartSample,
            endSample);
        return true;
    }

    public static NearEndCaptureState.CommitIntent PlanCommit(
        in NearEndConfirmationLease lease,
        long committedStreamEpoch,
        long committedTrackGeneration,
        long timelineGeneration,
        long timelineEndSample,
        (long Generation, long StartSample)? locatedVadStart,
        long resumedSpeechEndSample,
        bool endpointUnownedObserved,
        int preRollSamples,
        long recognitionAudioLimitSamples = 0,
        bool initialSegmentDowngraded = false)
    {
        BargeInDecision decision = lease.Decision;
        double speechMs = Math.Max(0, decision.AcceptedDurationMs);
        long originEpoch = decision.StreamEpoch;
        long earliestEndpointSample = decision.LatestFrameAccepted ? decision.EndSampleExclusive : decision.FirstAcceptedStartSample + 1;
        if (resumedSpeechEndSample > 0 && (originEpoch == 0 || originEpoch == committedStreamEpoch))
        {
            originEpoch = committedStreamEpoch;
            earliestEndpointSample = Math.Max(earliestEndpointSample, resumedSpeechEndSample);
        }

        var speechOrigin = new NearEndCaptureState.SpeechOrigin(originEpoch, earliestEndpointSample);
        if (!lease.IsReady)
        {
            NearEndCapturePlan pendingPlan = lease.CapturePlan;
            if (pendingPlan.PreferEndpointVadStart && locatedVadStart is { } located && located.Generation == timelineGeneration)
            {
                long candidateStart = Math.Min(pendingPlan.StartSample, Math.Max(0, located.StartSample - preRollSamples));
                long clampedStart = ClampStartToRecognitionLimit(candidateStart, in decision, pendingPlan.StreamEpoch, recognitionAudioLimitSamples);
                pendingPlan = pendingPlan with
                {
                    StartSample = clampedStart,
                    EndpointVadCandidate = !endpointUnownedObserved,
                    PreferEndpointVadStart = false,
                };
            }
            else if (recognitionAudioLimitSamples > 0)
            {
                long clampedStart = ClampStartToRecognitionLimit(pendingPlan.StartSample, in decision, pendingPlan.StreamEpoch, recognitionAudioLimitSamples);
                if (clampedStart != pendingPlan.StartSample)
                    pendingPlan = pendingPlan with { StartSample = clampedStart };
            }

            return NearEndCaptureState.CommitIntent.Pending(pendingPlan, speechMs, speechOrigin);
        }

        bool trackGenerationChanged = lease.InitialTrackGeneration != 0
            && committedTrackGeneration != 0
            && lease.InitialTrackGeneration != committedTrackGeneration;
        bool rebased = lease.Selection.StreamEpoch != committedStreamEpoch || trackGenerationChanged || initialSegmentDowngraded;
        long firstFeedSample = rebased ? timelineEndSample : lease.Selection.SelectedEndSample;
        return NearEndCaptureState.CommitIntent.Immediate(firstFeedSample, rebased, speechMs, speechOrigin);
    }

    public static NearEndCaptureState.ActivationIntent PlanActivation(
        in NearEndCapturePlan plan,
        in BargeInDecision decision,
        long streamEpoch,
        long retainedStartSample,
        long endSample,
        NearEndTimeline timeline,
        int preRollSamples,
        long maxCandidateAgeSamples,
        bool allowVadFallback,
        long recognitionAudioLimitSamples = 0)
    {
        bool rebased = streamEpoch != plan.StreamEpoch;
        bool locatedVad = false;
        long startSample;
        if (rebased)
        {
            startSample = endSample;
        }
        else
        {
            long desiredStart = plan.StartSample;
            if (plan.PreferEndpointVadStart)
            {
                locatedVad = timeline.TryGetCandidateStart(in decision, maxCandidateAgeSamples, out _, out long vadStart, out bool waiting);
                if (locatedVad)
                    desiredStart = Math.Min(desiredStart, Math.Max(0, vadStart - preRollSamples));
                else if (waiting && !allowVadFallback)
                    return NearEndCaptureState.ActivationIntent.NotReady;
            }

            desiredStart = ClampStartToRecognitionLimit(desiredStart, in decision, plan.StreamEpoch, recognitionAudioLimitSamples);
            startSample = Math.Max(desiredStart, retainedStartSample);
            if (startSample >= endSample)
                return NearEndCaptureState.ActivationIntent.NotReady;
        }

        double speechMs = rebased ? 0 : Math.Max(0, decision.AcceptedDurationMs);
        return NearEndCaptureState.ActivationIntent.Activate(streamEpoch, startSample, endSample, rebased, locatedVad, speechMs);
    }

    public static ActiveNearEndPreRollSelection CreatePendingSelection(in NearEndCapturePlan plan, in BargeInDecision decision)
        => new(
            plan.Source,
            Samples: 0,
            StreamEpoch: plan.StreamEpoch,
            DecisionStartSample: decision.StartSample,
            DecisionEndSample: decision.EndSampleExclusive,
            SelectedStartSample: plan.StartSample,
            SelectedEndSample: plan.StartSample);

    public static double ComputeFrameDurationMs(in DuplexAudioFrame frame)
        => frame.SampleRate <= 0 || frame.FrameCount <= 0 ? 20 : Math.Clamp(frame.FrameCount * 1000.0 / frame.SampleRate, 1, 100);

    public static long SaturatingAdd(long left, long right) => right > 0 && left > long.MaxValue - right ? long.MaxValue : left + right;

    private static long ComputeDecisionHistoryStart(in BargeInDecision decision, BargeInRuntimeOptions options, PcmFormat format, int preRollSamples)
    {
        int candidateMs = Math.Max(options.PlaybackMaxCandidateMs, options.ActiveNearEndWindowMs);
        long candidateSamples = format.SamplesFromMilliseconds(candidateMs);
        long historySamples = SaturatingAdd(candidateSamples, preRollSamples);
        long historyStart = Math.Max(0, decision.EndSampleExclusive - historySamples);
        if (decision.FirstAcceptedStartSample >= 0 && decision.FirstAcceptedStartSample < decision.EndSampleExclusive)
        {
            long onsetStart = Math.Max(0, decision.FirstAcceptedStartSample - preRollSamples);
            historyStart = Math.Min(historyStart, onsetStart);
        }

        return historyStart;
    }

    private static long ClampStartToRecognitionLimit(
        long startSample,
        in BargeInDecision decision,
        long planStreamEpoch,
        long recognitionAudioLimitSamples,
        long fallbackAnchorEndSample = -1)
    {
        long floor = ComputeRecognitionAudioFloor(in decision, planStreamEpoch, recognitionAudioLimitSamples, fallbackAnchorEndSample);
        return Math.Max(startSample, floor);
    }

    private static long ComputeRecognitionAudioFloor(
        in BargeInDecision decision,
        long planStreamEpoch,
        long recognitionAudioLimitSamples,
        long fallbackAnchorEndSample)
    {
        if (recognitionAudioLimitSamples <= 0)
            return 0;

        long anchorEndSample;
        if (NearEndDecisionRules.HasUsableTimeline(in decision) && decision.StreamEpoch == planStreamEpoch)
            anchorEndSample = decision.EndSampleExclusive;
        else if (fallbackAnchorEndSample > 0)
            anchorEndSample = fallbackAnchorEndSample;
        else
            return 0;

        return Math.Max(0, anchorEndSample - recognitionAudioLimitSamples);
    }
}
