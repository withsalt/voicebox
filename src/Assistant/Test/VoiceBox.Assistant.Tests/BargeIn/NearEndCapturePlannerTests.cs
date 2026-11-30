using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Buffering;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.State;
using VoiceBox.Assistant.Modules.Playback.Contracts;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// Lock-free pure unit tests for <see cref="NearEndCapturePlanner"/> covering plan priority,
/// pre-roll snapshotting, commit intent resolution, and pending activation decisions.
/// </summary>
public sealed class NearEndCapturePlannerTests
{
    [Fact]
    public void TryBuildPlan_PrefersLocatedVadStartOverCandidateAndDecisionTimeline()
    {
        AssistantAudioFormat format = CreateFormat();
        var bargeInOptions = new VoiceAssistantBargeInOptions
        {
            ActiveNearEndPreRollMs = 100,
        };
        BargeInRuntimeOptions options = BargeInRuntimeOptions.From(bargeInOptions, format, identityRequired: true);
        var timeline = new NearEndTimelineBuffer(32000);
        AddRange(timeline, streamEpoch: 1, startSample: 0, length: 9600);
        var endpoint = new NearEndEndpointTracker(timeline);
        endpoint.BeginCandidate();
        endpoint.ExtendCandidate(streamEpoch: 1, startSample: 3200, endSample: 6400);

        BargeInDecision decision = Decision(streamEpoch: 1, start: 4800, end: 8000);

        bool built = NearEndCapturePlanner.TryBuildPlan(
            in decision,
            endpoint,
            candidateStreamEpoch: 1,
            candidateMainStartSample: 4000,
            options,
            format,
            out NearEndCapturePlan plan);
        Assert.True(built);
        Assert.Equal("main-vad-timeline", plan.Source);
        Assert.Equal(3200 - options.PreRollSamples, plan.StartSample);
        Assert.True(plan.EndpointVadCandidate);
        Assert.False(plan.PreferEndpointVadStart);
    }

    [Fact]
    public void TryBuildPlan_FallsBackToCandidateAndSetsPreferEndpointVadStartWhenOnsetUnattempted()
    {
        AssistantAudioFormat format = CreateFormat();
        var bargeInOptions = new VoiceAssistantBargeInOptions
        {
            ActiveNearEndPreRollMs = 100,
        };
        BargeInRuntimeOptions options = BargeInRuntimeOptions.From(bargeInOptions, format, identityRequired: true);
        var timeline = new NearEndTimelineBuffer(32000);
        AddRange(timeline, streamEpoch: 1, startSample: 0, length: 9600);
        var endpoint = new NearEndEndpointTracker(timeline);
        endpoint.BeginCandidate();

        BargeInDecision decision = Decision(streamEpoch: 1, start: 4800, end: 8000);

        bool built = NearEndCapturePlanner.TryBuildPlan(
            in decision,
            endpoint,
            candidateStreamEpoch: 1,
            candidateMainStartSample: 4000,
            options,
            format,
            out NearEndCapturePlan plan);
        Assert.True(built);
        Assert.Equal("main-candidate", plan.Source);
        Assert.Equal(4000 - options.PreRollSamples, plan.StartSample);
        Assert.False(plan.EndpointVadCandidate);
        Assert.True(plan.PreferEndpointVadStart);
    }

    [Fact]
    public void TryBuildPlan_FallsBackToDecisionTimelineAndRejectsUnusableTimeline()
    {
        AssistantAudioFormat format = CreateFormat();
        var bargeInOptions = new VoiceAssistantBargeInOptions
        {
            ActiveNearEndPreRollMs = 0,
        };
        BargeInRuntimeOptions options = BargeInRuntimeOptions.From(bargeInOptions, format, identityRequired: false);
        var timeline = new NearEndTimelineBuffer(32000);
        var endpoint = new NearEndEndpointTracker(timeline);

        BargeInDecision valid = Decision(streamEpoch: 2, start: 1600, end: 4800);
        bool builtValid = NearEndCapturePlanner.TryBuildPlan(
            in valid,
            endpoint,
            candidateStreamEpoch: 0,
            candidateMainStartSample: -1,
            options,
            format,
            out NearEndCapturePlan plan);
        Assert.True(builtValid);
        Assert.Equal("main-timeline", plan.Source);
        Assert.Equal(2, plan.StreamEpoch);

        BargeInDecision discontinuous = valid with { HasDiscontinuity = true };
        bool builtDiscontinuous = NearEndCapturePlanner.TryBuildPlan(
            in discontinuous,
            endpoint,
            candidateStreamEpoch: 0,
            candidateMainStartSample: -1,
            options,
            format,
            out _);
        Assert.False(builtDiscontinuous);
    }

    [Fact]
    public void TrySnapshotPlan_ClampsStartToRetainedBoundsAndRejectsWrongEpochOrOverLimit()
    {
        var timeline = new NearEndTimelineBuffer(100);
        AddRange(timeline, streamEpoch: 2, startSample: 50, length: 100);
        BargeInDecision decision = Decision(streamEpoch: 2, start: 10, end: 150);
        var plan = new NearEndCapturePlan(
            StreamEpoch: 2,
            StartSample: 10,
            Source: "main-timeline",
            EndpointVadCandidate: false,
            PreferEndpointVadStart: false,
            Ready: false);

        bool snapshotted = NearEndCapturePlanner.TrySnapshotPlan(
            in plan,
            in decision,
            timeline,
            maxSamples: 100,
            out ActiveNearEndPreRollSelection selection,
            out IReadOnlyList<float[]> audio);
        Assert.True(snapshotted);
        Assert.Equal(50, selection.SelectedStartSample);
        Assert.Equal(150, selection.SelectedEndSample);
        Assert.Equal(100, selection.Samples);
        Assert.Equal(100, NearEndTimelineMath.CountSamples(audio));

        Assert.False(NearEndCapturePlanner.TrySnapshotPlan(in plan, in decision, timeline, maxSamples: 50, out _, out _));

        NearEndCapturePlan wrongEpoch = plan with { StreamEpoch = 1 };
        Assert.False(NearEndCapturePlanner.TrySnapshotPlan(in wrongEpoch, in decision, timeline, maxSamples: 100, out _, out _));
    }

    [Fact]
    public void PlanCommit_MergesResumedSpeechIntoSpeechOriginAndAppliesLateVadStartForPending()
    {
        BargeInDecision decision = Decision(streamEpoch: 1, start: 100, end: 500) with { AcceptedDurationMs = 80, LatestFrameAccepted = true };
        var pendingPlan = new NearEndCapturePlan(
            1,
            StartSample: 400,
            Source: "main-candidate",
            EndpointVadCandidate: false,
            PreferEndpointVadStart: true,
            Ready: false);
        NearEndCaptureStart pendingStart = NearEndCaptureStart.Pending(pendingPlan, NearEndTimelineMath.CreatePendingSelection(in pendingPlan, in decision));

        NearEndCommitIntent pending = NearEndCapturePlanner.PlanCommit(
            in pendingStart,
            in decision,
            committedStreamEpoch: 1,
            timelineGeneration: 3,
            timelineEndSample: 600,
            locatedVadStart: (3, 300),
            resumedSpeechEndSample: 720,
            endpointUnownedObserved: false,
            preRollSamples: 50);

        Assert.True(pending.IsPending);
        Assert.Equal(250, pending.PendingPlan.StartSample);
        Assert.True(pending.PendingPlan.EndpointVadCandidate);
        Assert.False(pending.PendingPlan.PreferEndpointVadStart);
        Assert.Equal(80, pending.SpeechDurationMs);
        Assert.Equal(new NearEndSpeechOrigin(1, 720), pending.SpeechOrigin);

        var readyPlan = pendingPlan with { Ready = true };
        var selection = new ActiveNearEndPreRollSelection("main-timeline", 100, StreamEpoch: 1, 100, 500, 400, 500);
        NearEndCaptureStart readyStart = NearEndCaptureStart.Ready(readyPlan, selection, [new float[100]]);

        NearEndCommitIntent rebased = NearEndCapturePlanner.PlanCommit(
            in readyStart,
            in decision,
            committedStreamEpoch: 2,
            timelineGeneration: 4,
            timelineEndSample: 64,
            locatedVadStart: null,
            resumedSpeechEndSample: 0,
            endpointUnownedObserved: false,
            preRollSamples: 50);

        Assert.False(rebased.IsPending);
        Assert.True(rebased.RebasedAfterStreamEpochChange);
        Assert.Equal(64, rebased.FirstFeedSample);
    }

    [Fact]
    public void PlanActivation_WaitsForUnattemptedVadLocationThenFallsBackOnDeadline()
    {
        var timeline = new NearEndTimelineBuffer(1000);
        AddRange(timeline, streamEpoch: 1, startSample: 0, length: 600);
        var endpoint = new NearEndEndpointTracker(timeline);
        endpoint.BeginCandidate();

        BargeInDecision decision = Decision(streamEpoch: 1, start: 200, end: 500) with { AcceptedDurationMs = 45 };
        var plan = new NearEndCapturePlan(
            1,
            StartSample: 200,
            Source: "main-candidate",
            EndpointVadCandidate: false,
            PreferEndpointVadStart: true,
            Ready: false);

        NearEndActivationIntent waiting = NearEndCapturePlanner.PlanActivation(
            in plan,
            in decision,
            1,
            0,
            600,
            endpoint,
            preRollSamples: 40,
            maxCandidateAgeSamples: 5000,
            allowVadFallback: false);
        Assert.False(waiting.CanActivate);

        NearEndActivationIntent fallback = NearEndCapturePlanner.PlanActivation(
            in plan,
            in decision,
            1,
            0,
            600,
            endpoint,
            preRollSamples: 40,
            maxCandidateAgeSamples: 5000,
            allowVadFallback: true);
        Assert.True(fallback.CanActivate);
        Assert.False(fallback.LocatedVad);
        Assert.Equal(200, fallback.StartSample);
        Assert.Equal(600, fallback.EndSampleExclusive);
        Assert.Equal(45, fallback.SpeechDurationMs);

        endpoint.ExtendCandidate(1, startSample: 120, endSample: 300);
        NearEndActivationIntent located = NearEndCapturePlanner.PlanActivation(
            in plan,
            in decision,
            1,
            0,
            600,
            endpoint,
            preRollSamples: 40,
            maxCandidateAgeSamples: 5000,
            allowVadFallback: false);
        Assert.True(located.CanActivate);
        Assert.True(located.LocatedVad);
        Assert.Equal(80, located.StartSample);

        NearEndActivationIntent rebased = NearEndCapturePlanner.PlanActivation(
            in plan,
            in decision,
            streamEpoch: 2,
            0,
            320,
            endpoint,
            preRollSamples: 40,
            maxCandidateAgeSamples: 5000,
            allowVadFallback: false);
        Assert.True(rebased.CanActivate);
        Assert.True(rebased.Rebased);
        Assert.Equal(320, rebased.StartSample);
        Assert.Equal(0, rebased.SpeechDurationMs);
    }

    private static AssistantAudioFormat CreateFormat() => new(new StubAudioInput(), new StubSynthesizer());

    private static void AddRange(NearEndTimelineBuffer timeline, long streamEpoch, long startSample, int length)
    {
        var range = new CaptureRange(streamEpoch, 1, 1, startSample, startSample + length, 1);
        timeline.Add(new float[length], in range, hasDiscontinuity: false);
    }

    private static BargeInDecision Decision(long streamEpoch, long start, long end)
        => new(
            BargeInAction.Interrupt,
            FrameCount: 4,
            AcceptedFrameCount: 4,
            RejectedFrameCount: 0,
            EchoLikeFrameCount: 0,
            TotalDurationMs: 80,
            AcceptedDurationMs: 80,
            RequiredDurationMs: 40,
            ScoreDurationMs: 80,
            PeakScoreDurationMs: 80,
            LastFrameRms: 0.1,
            LastRequiredRms: 0.05,
            MinRequiredRms: 0.05,
            MaxRequiredRms: 0.05,
            Reason: "test",
            StreamEpoch: streamEpoch,
            StartSample: start,
            EndSampleExclusive: end,
            LatestFrameAccepted: true,
            FirstAcceptedStartSample: start);

    private sealed class StubAudioInput : IAssistantAudioInput
    {
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;
        public SampleFormat SampleFormat => SampleFormat.Float32;
        public bool IsCapturing => true;
    }

    private sealed class StubSynthesizer : ISpeechSynthesizer
    {
        public int OutputSampleRate => 16000;
        public int OutputChannels => 1;
        public IAsyncEnumerable<SynthesizedAudioChunk> SynthesizeAsync(string text, CancellationToken cancellationToken)
            => AsyncEnumerable.Empty<SynthesizedAudioChunk>();
    }
}
