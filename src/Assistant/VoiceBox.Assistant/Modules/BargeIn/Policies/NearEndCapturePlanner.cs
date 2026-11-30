using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Buffering;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.State;

namespace VoiceBox.Assistant.Modules.BargeIn.Policies;

/// <summary>
/// Pure stateless capture planning, pre-roll snapshotting, commit branching and pending-capture
/// activation arithmetic. Holds no locks, timers, loggers or external ports.
/// </summary>
internal static class NearEndCapturePlanner
{
    /// <summary>
    /// Resolves the capture start from the frozen decision and current endpoint/candidate evidence
    /// without requiring the main timeline to have reached any particular end.
    /// </summary>
    public static bool TryBuildPlan(
        in BargeInDecision decision,
        NearEndEndpointTracker endpoint,
        long candidateStreamEpoch,
        long candidateMainStartSample,
        BargeInRuntimeOptions options,
        AssistantAudioFormat audioFormat,
        out NearEndCapturePlan plan)
    {
        plan = default;
        int preRollSamples = options.PreRollSamples;
        long maxAgeSamples = AssistantAudioFormat.SamplesFromMilliseconds(
            options.PlaybackMaxCandidateMs,
            audioFormat.AudioSampleRate,
            audioFormat.AudioChannels);
        if (endpoint.TryGetCandidateStart(
            in decision,
            maxAgeSamples,
            out long endpointVadStreamEpoch,
            out long endpointVadStartSample,
            out bool waitForLocation))
        {
            plan = new NearEndCapturePlan(
                endpointVadStreamEpoch,
                Math.Max(0, endpointVadStartSample - preRollSamples),
                "main-vad-timeline",
                !endpoint.UnownedObserved,
                PreferEndpointVadStart: false,
                Ready: false);
            return true;
        }

        if (candidateMainStartSample >= 0)
        {
            plan = new NearEndCapturePlan(
                candidateStreamEpoch,
                Math.Max(0, candidateMainStartSample - preRollSamples),
                "main-candidate",
                EndpointVadCandidate: false,
                PreferEndpointVadStart: waitForLocation,
                Ready: false);
            return true;
        }

        if (!NearEndDecisionRules.HasUsableTimeline(in decision))
            return false;

        plan = new NearEndCapturePlan(
            decision.StreamEpoch,
            NearEndTimelineMath.ComputeDecisionHistoryStart(in decision, options, audioFormat, preRollSamples),
            "main-timeline",
            EndpointVadCandidate: false,
            PreferEndpointVadStart: waitForLocation,
            Ready: false);
        return true;
    }

    /// <summary>
    /// Attempts to snapshot the immediate pre-roll range for <paramref name="plan"/> from the main
    /// timeline buffer. Missing or older history is clamped to the earliest retained sample.
    /// </summary>
    public static bool TrySnapshotPlan(
        in NearEndCapturePlan plan,
        in BargeInDecision decision,
        NearEndTimelineBuffer timeline,
        int maxSamples,
        out ActiveNearEndPreRollSelection selection,
        out IReadOnlyList<float[]> audio)
    {
        audio = [];
        selection = default;
        if (!timeline.TryGetBounds(out long streamEpoch, out long retainedStart, out long endSample))
            return false;
        if (streamEpoch != plan.StreamEpoch)
            return false;

        long selectedStartSample = Math.Max(plan.StartSample, retainedStart);
        if (selectedStartSample >= endSample)
            return false;
        if (!timeline.TrySnapshotFrom(streamEpoch, selectedStartSample, maxSamples, out audio) || audio.Count == 0)
        {
            audio = [];
            return false;
        }

        int samples = NearEndTimelineMath.CountSamples(audio);
        if (samples <= 0)
        {
            audio = [];
            return false;
        }

        long selectedEndSample = selectedStartSample + samples;
        selection = new ActiveNearEndPreRollSelection(
            plan.Source,
            samples,
            plan.StreamEpoch,
            decision.StartSample,
            decision.EndSampleExclusive,
            selectedStartSample,
            selectedEndSample);
        return true;
    }

    /// <summary>
    /// Computes the capture commit intent (deferred pending vs immediate direct feed), incorporating
    /// any late-located VAD onset and queued resumed-speech watermark into the speech origin.
    /// </summary>
    public static NearEndCommitIntent PlanCommit(
        in NearEndCaptureStart captureStart,
        in BargeInDecision decision,
        long committedStreamEpoch,
        long timelineGeneration,
        long timelineEndSample,
        (long Generation, long StartSample)? locatedVadStart,
        long resumedSpeechEndSample,
        bool endpointUnownedObserved,
        int preRollSamples)
    {
        double speechMs = Math.Max(0, decision.AcceptedDurationMs);
        long originEpoch = decision.StreamEpoch;
        long earliestEndpointSample = decision.LatestFrameAccepted ? decision.EndSampleExclusive : decision.FirstAcceptedStartSample + 1;
        if (resumedSpeechEndSample > 0 && (originEpoch == 0 || originEpoch == committedStreamEpoch))
        {
            originEpoch = committedStreamEpoch;
            earliestEndpointSample = Math.Max(earliestEndpointSample, resumedSpeechEndSample);
        }

        var speechOrigin = new NearEndSpeechOrigin(originEpoch, earliestEndpointSample);
        if (!captureStart.IsReady)
        {
            NearEndCapturePlan pendingPlan = captureStart.Plan;
            if (pendingPlan.PreferEndpointVadStart && locatedVadStart is { } located && located.Generation == timelineGeneration)
            {
                pendingPlan = pendingPlan with
                {
                    StartSample = Math.Min(pendingPlan.StartSample, Math.Max(0, located.StartSample - preRollSamples)),
                    EndpointVadCandidate = !endpointUnownedObserved,
                    PreferEndpointVadStart = false,
                };
            }

            return NearEndCommitIntent.Pending(pendingPlan, speechMs, speechOrigin);
        }

        bool rebased = captureStart.Selection.StreamEpoch != committedStreamEpoch;
        long firstFeedSample = rebased ? timelineEndSample : captureStart.Selection.SelectedEndSample;
        return NearEndCommitIntent.Immediate(firstFeedSample, rebased, speechMs, speechOrigin);
    }

    /// <summary>
    /// Computes whether a pending capture can be promoted to <c>DirectFeed</c> given the current
    /// timeline bounds and endpoint VAD location state.
    /// </summary>
    public static NearEndActivationIntent PlanActivation(
        in NearEndCapturePlan plan,
        in BargeInDecision decision,
        long streamEpoch,
        long retainedStartSample,
        long endSample,
        NearEndEndpointTracker endpoint,
        int preRollSamples,
        long maxCandidateAgeSamples,
        bool allowVadFallback)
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
                locatedVad = endpoint.TryGetCandidateStart(in decision, maxCandidateAgeSamples, out _, out long vadStart, out bool waiting);
                if (locatedVad)
                    desiredStart = Math.Min(desiredStart, Math.Max(0, vadStart - preRollSamples));
                else if (waiting && !allowVadFallback)
                    return NearEndActivationIntent.NotReady;
            }

            startSample = Math.Max(desiredStart, retainedStartSample);
            if (startSample >= endSample)
                return NearEndActivationIntent.NotReady;
        }

        double speechMs = rebased ? 0 : Math.Max(0, decision.AcceptedDurationMs);
        return NearEndActivationIntent.Activate(streamEpoch, startSample, endSample, rebased, locatedVad, speechMs);
    }
}
