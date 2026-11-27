using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Collections.Concurrent;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.State;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// Targeted tests covering Prefix explicit scheduling and range reporting,
/// <see cref="RecentOwnerMatchState"/> lifecycle/epoch/concurrency invariants, deterministic
/// scheduler overload, Wakeup RequiredEvidenceEnd timing, and InvalidWindows vs MissingWindows.
/// </summary>
public sealed class SpeakerPrefixAndPriorTests : IDisposable
{
    private const int Hop = 1600;
    private const int Window = 8000;
    private const int Prefix = 4800;
    private readonly ScriptedSpeakerService _speaker = new();
    private readonly List<SpeechGatedSpeakerVerifier> _verifiers = [];

    [Fact]
    public void RecentOwnerMatchState_EnforcesStartStopEpochMonotonicAndGenerationInvariants()
    {
        var state = new RecentOwnerMatchState();
        var policy = new SpeakerPurposePolicy(
            SpeakerVerificationPurpose.BargeInCommand,
            Enabled: true,
            Threshold: 0.5f,
            HighConfidenceThreshold: 0.8f,
            IndeterminateScoreMargin: 0.08f,
            WindowCount: 3,
            RequiredMatches: 2,
            MinimumSpeechSamples: 4800,
            InferenceTimeout: TimeSpan.FromMilliseconds(250),
            RecentOwnerPriorSamples: 16000,
            AllowStrongUpstreamOneVote: true);

        state.ResetForStart();
        RecentOwnerMatchSnapshot snap1 = state.CaptureSnapshot(currentTimelineEpoch: 1);
        Assert.False(snap1.HasMatch);

        Assert.True(state.TryRecordMatch(snap1.RunGeneration, streamEpoch: 1, evidenceEndSampleExclusive: 8000));
        // Monotonic advance: earlier end in same epoch is ignored.
        Assert.False(state.TryRecordMatch(snap1.RunGeneration, streamEpoch: 1, evidenceEndSampleExclusive: 6400));
        Assert.True(state.TryRecordMatch(snap1.RunGeneration, streamEpoch: 1, evidenceEndSampleExclusive: 9600));

        RecentOwnerMatchSnapshot snapAfter = state.CaptureSnapshot(currentTimelineEpoch: 1);
        Assert.True(snapAfter.HasMatch);
        Assert.Equal(9600, snapAfter.EvidenceEndSampleExclusive);

        // Prior applies strictly after lastEnd and within RecentOwnerPriorSamples.
        var atLastEnd = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 9600, 17600);
        var withinRange = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 9601, 17601);
        var atBoundary = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 9600 + 16000, 9600 + 24000);
        var beyondRange = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 9600 + 16001, 9600 + 24001);
        Assert.False(snapAfter.AppliesTo(in atLastEnd, policy));
        Assert.True(snapAfter.AppliesTo(in withinRange, policy));
        Assert.True(snapAfter.AppliesTo(in atBoundary, policy));
        Assert.False(snapAfter.AppliesTo(in beyondRange, policy));

        // Epoch switch clears old prior and blocks stale epoch writes.
        state.ObserveStreamEpoch(2);
        RecentOwnerMatchSnapshot epoch2 = state.CaptureSnapshot(currentTimelineEpoch: 2);
        Assert.False(epoch2.HasMatch);
        Assert.False(state.TryRecordMatch(snap1.RunGeneration, streamEpoch: 1, evidenceEndSampleExclusive: 20000));

        // Stop + Restart invalidates prior and rejects late writes from older run generation.
        Assert.True(state.TryRecordMatch(epoch2.RunGeneration, streamEpoch: 2, evidenceEndSampleExclusive: 8000));
        state.ResetForStop();
        Assert.False(state.CaptureSnapshot(2).HasMatch);
        Assert.False(state.TryRecordMatch(epoch2.RunGeneration, streamEpoch: 2, evidenceEndSampleExclusive: 12000));

        state.ResetForStart();
        Assert.False(state.CaptureSnapshot(2).HasMatch);
        Assert.False(state.TryRecordMatch(epoch2.RunGeneration, streamEpoch: 2, evidenceEndSampleExclusive: 12000));
    }

    [Fact]
    public async Task ShortCandidatePrefix_RemainsPendingUntilCompleted_ReportsActualPrefixRangeAndUpdatesPrior()
    {
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        options.PrefixHighConfidenceEnabled = true;
        options.PrefixHighConfidenceMs = 300; // 4800 samples < 8000 standard window
        options.Confirmation.RecentOwnerPriorMs = 2000;
        SpeechGatedSpeakerVerifier verifier = Create(options);
        verifier.Prefetch.SetEnabled(false);

        _speaker.ExtractEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _speaker.ExtractBlock = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        // Feed only 4800 samples: zero complete standard windows, one complete prefix window.
        FeedFrames(verifier, count: 3, ownerScore: 0.9f);
        var query = new SpeakerEvidenceQuery(
            SpeakerVerificationPurpose.Wakeup,
            StreamEpoch: 1,
            CandidateStartSample: 0,
            CandidateEndSampleExclusive: Prefix,
            InputComplete: true,
            FocusStartSample: 0,
            FocusEndSampleExclusive: Prefix,
            CandidateId: new SpeakerCandidateId(301));

        try
        {
            SpeakerVerificationResult first = verifier.Evaluate(in query);
            await _speaker.ExtractEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

            // Short candidate with executable Prefix must stay Pending with exact Prefix range.
            Assert.Equal(SpeakerVerificationStatus.Pending, first.Status);
            Assert.Equal(SpeakerVerificationReason.WaitingForInference, first.Reason);
            Assert.Equal(0, first.PendingWindowStartSample);
            Assert.Equal(Prefix, first.PendingWindowEndSampleExclusive);

            // Second poll while Prefix is running keeps waiting on the exact Prefix job.
            SpeakerVerificationResult second = verifier.Evaluate(in query);
            Assert.Equal(SpeakerVerificationStatus.Pending, second.Status);
            Assert.Equal(0, second.PendingWindowStartSample);
            Assert.Equal(Prefix, second.PendingWindowEndSampleExclusive);
        }
        finally
        {
            _speaker.ExtractBlock.TrySetResult();
        }

        SpeakerVerificationResult matched = await verifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Match, matched.Status);
        Assert.Equal(SpeakerVerificationReason.PrefixHighConfidenceMatch, matched.Reason);
        Assert.True(matched.HighConfidenceMatch);
        Assert.Equal(0, matched.EvidenceStartSample);
        Assert.Equal(Prefix, matched.EvidenceEndSampleExclusive);
        Assert.Equal(0.9f, matched.Score, 3);

        // Next utterance strictly after Prefix end receives RecentOwnerPriorMatch with a single normal-score window.
        FeedFrames(verifier, count: 6, ownerScore: 0.6f, startFrame: 3);
        var atBoundary = new SpeakerEvidenceQuery(
            SpeakerVerificationPurpose.BargeInCommand,
            StreamEpoch: 1,
            CandidateStartSample: Prefix,
            CandidateEndSampleExclusive: Prefix + Window,
            InputComplete: true,
            CandidateId: new SpeakerCandidateId(302));
        SpeakerVerificationResult boundaryResult = await verifier.WaitForDecisionAsync(atBoundary, TimeSpan.FromSeconds(2));
        Assert.False(boundaryResult.UsedRecentOwnerPrior);

        var followUp = new SpeakerEvidenceQuery(
            SpeakerVerificationPurpose.BargeInCommand,
            StreamEpoch: 1,
            CandidateStartSample: Prefix + Hop,
            CandidateEndSampleExclusive: Prefix + Hop + Window,
            InputComplete: false,
            CandidateId: new SpeakerCandidateId(303));
        SpeakerVerificationResult priorMatch = await verifier.WaitForDecisionAsync(followUp, TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Match, priorMatch.Status);
        Assert.Equal(SpeakerVerificationReason.RecentOwnerPriorMatch, priorMatch.Reason);
        Assert.True(priorMatch.UsedRecentOwnerPrior);
    }

    [Fact]
    public async Task ShortCandidatePrefix_ProviderFailureReturnsUnavailable_AndLowScoreReturnsInsufficientEvidence()
    {
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        options.PrefixHighConfidenceEnabled = true;
        options.PrefixHighConfidenceMs = 300;

        // 1. Provider exception on sole Prefix evidence -> Unavailable / ProviderError.
        SpeechGatedSpeakerVerifier failingVerifier = Create(options);
        failingVerifier.Prefetch.SetEnabled(false);
        _speaker.ExtractException = new InvalidOperationException("prefix boom");
        FeedFrames(failingVerifier, count: 3, ownerScore: 0.9f);
        var shortQuery = new SpeakerEvidenceQuery(
            SpeakerVerificationPurpose.Wakeup,
            1,
            0,
            Prefix,
            InputComplete: true,
            FocusStartSample: 0,
            FocusEndSampleExclusive: Prefix,
            CandidateId: new SpeakerCandidateId(303));
        SpeakerVerificationResult failed = await failingVerifier.WaitForDecisionAsync(shortQuery, TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, failed.Status);
        Assert.Equal(SpeakerVerificationReason.ProviderError, failed.Reason);

        // 2. Low-score Prefix on sole Prefix evidence -> InsufficientEvidence (never Mismatch).
        _speaker.ExtractException = null;
        SpeechGatedSpeakerVerifier lowScoreVerifier = Create(options);
        lowScoreVerifier.Prefetch.SetEnabled(false);
        FeedFrames(lowScoreVerifier, count: 3, ownerScore: 0.1f);
        SpeakerVerificationResult lowScore = await lowScoreVerifier.WaitForDecisionAsync(
            shortQuery with { CandidateId = new SpeakerCandidateId(304) },
            TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, lowScore.Status);
    }

    [Fact]
    public async Task DeterministicOverload_TriggersRealSchedulerOverload_AndMapsPurposesWithoutFabricatingPendingWindow()
    {
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        options.InferenceQueueCapacity = 1;
        SpeechGatedSpeakerVerifier verifier = Create(options, singleTalk: true);
        verifier.Prefetch.SetEnabled(false);

        _speaker.ExtractEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _speaker.ExtractBlock = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        // Feed three distinct non-overlapping windows for three independent candidates.
        FeedFrames(verifier, count: 15, ownerScore: 0.9f);

        try
        {
            // Candidate 1 occupies the single worker thread.
            SpeakerVerificationResult workerJob = verifier.Evaluate(new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                0,
                Window,
                CandidateId: new SpeakerCandidateId(401)));
            await _speaker.ExtractEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Pending, workerJob.Status);

            // Candidate 2 fills the 1-slot priority queue.
            SpeakerVerificationResult queuedJob = verifier.Evaluate(new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                Window,
                Window * 2,
                CandidateId: new SpeakerCandidateId(402)));
            Assert.Equal(SpeakerVerificationStatus.Pending, queuedJob.Status);
            Assert.Equal(1, verifier.Scheduler.QueueDepth);

            // Candidate 3 (BargeIn) hits real Overloaded -> Unavailable / InferenceOverload, no PendingWindow.
            SpeakerVerificationResult bargeInOverload = verifier.Evaluate(new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.BargeInCommand,
                1,
                Window * 2,
                Window * 2 + Window,
                CandidateId: new SpeakerCandidateId(403)));
            Assert.Equal(SpeakerVerificationStatus.Unavailable, bargeInOverload.Status);
            Assert.Equal(SpeakerVerificationReason.InferenceOverload, bargeInOverload.Reason);
            Assert.Equal(-1, bargeInOverload.PendingWindowStartSample);
            Assert.Equal(-1, bargeInOverload.PendingWindowEndSampleExclusive);
            Assert.True(verifier.Scheduler.OverloadCount >= 1);

            // Candidate 4 (open SingleTalk) hits real Overloaded -> Pending / WaitingForInference, NO fake PendingWindow.
            SpeakerVerificationResult openSingleTalk = verifier.Evaluate(new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                1,
                Window * 2,
                Window * 2 + Window,
                InputComplete: false,
                CandidateId: new SpeakerCandidateId(404)));
            Assert.Equal(SpeakerVerificationStatus.Pending, openSingleTalk.Status);
            Assert.Equal(SpeakerVerificationReason.WaitingForInference, openSingleTalk.Reason);
            Assert.Equal(-1, openSingleTalk.PendingWindowStartSample);
            Assert.Equal(-1, openSingleTalk.PendingWindowEndSampleExclusive);

            // Candidate 5 (completed SingleTalk, even if ring not caught up) hits real Overloaded -> Unavailable.
            SpeakerVerificationResult completeSingleTalk = verifier.Evaluate(new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                1,
                Window * 2,
                Window * 2 + Window + Hop,
                InputComplete: true,
                CandidateId: new SpeakerCandidateId(405)));
            Assert.Equal(SpeakerVerificationStatus.Unavailable, completeSingleTalk.Status);
            Assert.Equal(SpeakerVerificationReason.InferenceOverload, completeSingleTalk.Reason);
            Assert.True(verifier.Scheduler.OverloadCount >= 3);
        }
        finally
        {
            _speaker.ExtractBlock.TrySetResult();
        }
    }

    [Fact]
    public async Task Restart_InvalidatesRecentOwnerPrior()
    {
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        options.Confirmation.RecentOwnerPriorMs = 2000;
        SpeechGatedSpeakerVerifier verifier = Create(options);
        verifier.Prefetch.SetEnabled(false);

        FeedFrames(verifier, count: 5, ownerScore: 0.9f);
        SpeakerVerificationResult run1Match = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, Window, CandidateId: new SpeakerCandidateId(501)),
            TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Match, run1Match.Status);

        await verifier.StopAsync();
        verifier.Start();
        verifier.Prefetch.SetEnabled(false);

        // Even with the same stream epoch and adjacent samples, Run 2 must not inherit Run 1's prior.
        FeedFrames(verifier, count: 5, ownerScore: 0.6f, startFrame: 5);
        SpeakerVerificationResult run2 = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, Window, Window * 2, InputComplete: true, CandidateId: new SpeakerCandidateId(502)),
            TimeSpan.FromSeconds(2));
        Assert.NotEqual(SpeakerVerificationStatus.Match, run2.Status);
        Assert.False(run2.UsedRecentOwnerPrior);
    }

    [Fact]
    public async Task InvalidWindows_ExcludesMissingWindowsAndCountsOnlyIneligibleAndFailed()
    {
        SpeechGatedSpeakerVerifier verifier = Create();
        verifier.Prefetch.SetEnabled(false);

        _speaker.ExtractEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        _speaker.ExtractBlock = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        FeedFrames(verifier, count: 6, ownerScore: 0.6f);

        try
        {
            SpeakerVerificationResult pending = verifier.Evaluate(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, Window + Hop, CandidateId: new SpeakerCandidateId(601)));
            await _speaker.ExtractEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Pending, pending.Status);
            Assert.Equal(2, pending.MissingWindows);
            Assert.Equal(0, pending.InvalidWindows);
        }
        finally
        {
            _speaker.ExtractBlock.TrySetResult();
        }

        // Now verify Failed + Ineligible count into InvalidWindows while MissingWindows is 0.
        SpeechGatedSpeakerVerifier failureVerifier = Create();
        failureVerifier.Prefetch.SetEnabled(false);
        FeedFrames(failureVerifier, count: 5, ownerScore: 0f); // silence -> Ineligible
        await failureVerifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.Wakeup, 1, 0, Window, InputComplete: true, CandidateId: new SpeakerCandidateId(602)),
            TimeSpan.FromSeconds(2));
        SpeakerVerificationResult silent = failureVerifier.Evaluate(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.Wakeup, 1, 0, Window, InputComplete: true, CandidateId: new SpeakerCandidateId(602)));
        Assert.Equal(1, silent.InvalidWindows);
        Assert.Equal(0, silent.MissingWindows);
    }

    [Fact]
    public async Task WakeupRequiredEvidenceEnd_PreservesWakeupAuthorizationTimingWhenRankedWindowsDiffer()
    {
        var clock = new ManualTimerTimeProvider();
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        options.Confirmation.InferenceTimeoutMs = 150;
        SpeechGatedSpeakerVerifier verifier = Create(options);
        verifier.Prefetch.SetEnabled(false);

        var timeline = new WakeupPreRollTimeline(preRollSamples: 32000, sampleRate: 16000, channels: 1, replayLeadInMs: 500);
        var auth = new WakeupSpeakerAuthorization(verifier, clock, strongScoreMargin: 100, postTriggerEvidenceSamples: 8000);

        // Feed 5 frames of ambiguous speech so only 1 window exists (< RequiredEvidenceEnd).
        FeedFrames(verifier, count: 5, ownerScore: 0.47f);
        var wakeup = new WakeupEventArgs("test", score: 50, threshold: 50, durationMs: 400, startTimeMs: 0);
        var range = new CaptureRange(1, 0, 0, 0, Window, 1);
        timeline.SetOrigin(in range);
        timeline.AdvanceSamplesSeen(Window);
        timeline.Append(new float[Window], Window);

        // First evaluation schedules window [0, 8000). Let it finish scoring as Ambiguous.
        Assert.Equal(WakeupAuthorizationOutcome.Waiting, auth.Authorize(wakeup, timeline, Window, clock.GetTimestamp()));
        await WaitUntilAsync(() => verifier.Cache.Count >= 1);

        // Next evaluation sees WaitingForEvidence (not WaitingForInference) with RequiredEvidenceEnd = 11200 > captureEndSample (8000).
        // Wakeup timing must keep waiting for audio rather than starting the inference timeout early.
        clock.Advance(TimeSpan.FromMilliseconds(500));
        WakeupAuthorizationOutcome waiting = auth.Authorize(wakeup, timeline, Window, clock.GetTimestamp());
        Assert.Equal(WakeupAuthorizationOutcome.Waiting, waiting);
        Assert.Equal(11200, auth.LastResult.RequiredEvidenceEndSampleExclusive);
    }

    [Fact]
    public async Task LatestScoredHighConfidence_RemainsDecisiveWhenSubsequentSelectedWindowIsMissingOrFailed()
    {
        SpeechGatedSpeakerVerifier verifier = Create();
        verifier.Prefetch.SetEnabled(false);

        // Window 0 [0, 8000) scores high confidence (0.9); Window 1 [1600, 9600) is uncached (missing).
        FeedFrames(verifier, count: 5, ownerScore: 0.9f);
        SpeakerVerificationResult first = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, Window, CandidateId: new SpeakerCandidateId(701)),
            TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.Match, first.Status);

        FeedFrames(verifier, count: 1, ownerScore: 0.9f, startFrame: 5);
        int extractsBefore = _speaker.ExtractCount;

        // Window 1 [1600, 9600) is missing, but Window 0 [0, 8000) is the latest scored window (high confidence):
        // must match immediately from cache without scheduling Window 1.
        SpeakerVerificationResult withMissing = verifier.Evaluate(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, Window + Hop, CandidateId: new SpeakerCandidateId(702)));
        Assert.Equal(SpeakerVerificationStatus.Match, withMissing.Status);
        Assert.Equal(SpeakerVerificationReason.HighConfidenceMatch, withMissing.Reason);
        Assert.Equal(1, withMissing.MissingWindows);
        Assert.Equal(0, withMissing.InvalidWindows);
        Assert.Equal(extractsBefore, _speaker.ExtractCount);

        // Even when Window 1 is cached as Failed, Window 0 remains the latest scored window.
        verifier.Cache.Store(new SpeakerWindowEvidence(
            1,
            Hop,
            Window + Hop,
            SpeakerWindowEvidenceKind.Failed,
            SpeakerVerificationReason.ProviderError,
            default));
        SpeakerVerificationResult withFailed = verifier.Evaluate(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, Window + Hop, CandidateId: new SpeakerCandidateId(703)));
        Assert.Equal(SpeakerVerificationStatus.Match, withFailed.Status);
        Assert.Equal(SpeakerVerificationReason.HighConfidenceMatch, withFailed.Reason);
        Assert.Equal(0, withFailed.MissingWindows);
        Assert.Equal(1, withFailed.InvalidWindows);
    }

    [Fact]
    public async Task ShortCandidatePrefix_RespectsStoppedAndSingleTalkExclusion()
    {
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        options.PrefixHighConfidenceEnabled = true;
        options.PrefixHighConfidenceMs = 300;
        SpeechGatedSpeakerVerifier verifier = Create(options, singleTalk: true);
        verifier.Prefetch.SetEnabled(false);

        FeedFrames(verifier, count: 3, ownerScore: 0.9f);
        // SingleTalk disallows Prefix: short completed candidate ends as InsufficientEvidence without scheduling Prefix.
        SpeakerVerificationResult singleTalk = verifier.Evaluate(new SpeakerEvidenceQuery(
            SpeakerVerificationPurpose.SingleTalk,
            1,
            0,
            Prefix,
            InputComplete: true,
            CandidateId: new SpeakerCandidateId(704)));
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, singleTalk.Status);
        Assert.Equal(0, _speaker.ExtractCount);

        await verifier.StopAsync();
        SpeakerVerificationResult stopped = verifier.Evaluate(new SpeakerEvidenceQuery(
            SpeakerVerificationPurpose.Wakeup,
            1,
            0,
            Prefix,
            InputComplete: true,
            CandidateId: new SpeakerCandidateId(705)));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, stopped.Status);
        Assert.Equal(SpeakerVerificationReason.NotReady, stopped.Reason);
    }

    [Fact]
    public async Task QualityIneligibility_DistinguishesClippingDcOffsetLowEnergyAndInsufficientSpeech_AndLogsPrefetchClipping()
    {
        var quality = new SpeakerWindowQualityEvaluator(minFrameRms: 0.005f, sampleRate: 16000);

        Assert.Equal(SpeakerVerificationReason.Clipping, quality.ClassifyIneligibility(new SpeakerWindowQuality(true, 0.2, 1.0, 0.01, 0.0, 1.0, 8000, 8000)));
        Assert.Equal(SpeakerVerificationReason.DcOffset, quality.ClassifyIneligibility(new SpeakerWindowQuality(true, 0.1, 0.2, 0.0, 0.05, 1.0, 8000, 8000)));
        Assert.Equal(SpeakerVerificationReason.LowEnergy, quality.ClassifyIneligibility(new SpeakerWindowQuality(true, 0.001, 0.002, 0.0, 0.0, 0.0, 0, 8000)));
        Assert.Equal(SpeakerVerificationReason.InsufficientSpeech, quality.ClassifyIneligibility(new SpeakerWindowQuality(true, 0.02, 0.1, 0.0, 0.0, 0.2, 1600, 8000)));
        Assert.Equal(SpeakerVerificationReason.InvalidEmbedding, quality.ClassifyIneligibility(SpeakerWindowQuality.Invalid));

        var logs = new ConcurrentQueue<string>();
        var logger = new CaptureLogger(logs);
        VoiceAssistantSpeakerOptions options = SpeakerTestProfiles.Options("unused");
        SpeakerVerificationPolicy policy = SpeakerTestProfiles.Policy(_speaker, options);
        var verifier = new SpeechGatedSpeakerVerifier(_speaker, policy, SpeakerTestProfiles.Variant(SpeakerTestProfiles.Descriptor()), logger);
        verifier.Start();
        _verifiers.Add(verifier);

        // Feed clipped audio (>= 0.995f) so prefetch rejects the window with Clipping and emits a debug log.
        FeedFrames(verifier, count: 5, ownerScore: 0.999f);
        await WaitUntilAsync(() => verifier.Cache.Count >= 1);

        Assert.True(verifier.Cache.TryGet(1, 0, Window, out SpeakerWindowEvidence cached));
        Assert.Equal(SpeakerWindowEvidenceKind.Ineligible, cached.Kind);
        Assert.Equal(SpeakerVerificationReason.Clipping, cached.Reason);
        Assert.Contains(logs, message => message.Contains("Speaker prefetch window rejected", StringComparison.Ordinal) && message.Contains("Clipping", StringComparison.Ordinal));
    }

    [Fact]
    public async Task RecentStrategy_CountsSkippedIneligibleWindowsInInvalidWindows_AndInsufficientEvidencePreservesBestScore()
    {
        SpeechGatedSpeakerVerifier verifier = Create();
        verifier.Prefetch.SetEnabled(false);

        // Window 0 [0, 8000) scores 0.47f (Ambiguous); trailing windows [1600, 9600) and [3200, 11200) are cached Ineligible.
        FeedFrames(verifier, count: 7, ownerScore: 0.47f);
        SpeakerVerificationResult afterW0 = await verifier.WaitForDecisionAsync(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, Window, InputComplete: true, CandidateId: new SpeakerCandidateId(801)),
            TimeSpan.FromSeconds(2));
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, afterW0.Status);
        Assert.Equal(SpeakerVerificationReason.AmbiguousEvidence, afterW0.Reason);
        Assert.Equal(0.47f, afterW0.Score, 3);
        Assert.Equal(0, afterW0.LatestEvaluatedWindowStartSample);

        verifier.Cache.Store(new SpeakerWindowEvidence(1, Hop, Window + Hop, SpeakerWindowEvidenceKind.Ineligible, SpeakerVerificationReason.LowEnergy, default));
        verifier.Cache.Store(new SpeakerWindowEvidence(1, 2 * Hop, Window + 2 * Hop, SpeakerWindowEvidenceKind.Ineligible, SpeakerVerificationReason.Clipping, default));

        SpeakerVerificationResult withSkipped = verifier.Evaluate(
            new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, Window + 2 * Hop, InputComplete: true, CandidateId: new SpeakerCandidateId(802)));
        Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, withSkipped.Status);
        Assert.Equal(SpeakerVerificationReason.AmbiguousEvidence, withSkipped.Reason);
        Assert.Equal(1, withSkipped.ObservedWindows);
        Assert.Equal(2, withSkipped.InvalidWindows);
        Assert.Equal(0, withSkipped.MissingWindows);
        Assert.Equal(0.47f, withSkipped.Score, 3);
        Assert.Equal(2 * Hop, withSkipped.LatestEvaluatedWindowStartSample);
    }

    private sealed class CaptureLogger(ConcurrentQueue<string> messages) : ILogger
    {
        public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;
        public bool IsEnabled(LogLevel logLevel) => logLevel >= LogLevel.Debug;

        public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
            => messages.Enqueue(formatter(state, exception));
    }

    private SpeechGatedSpeakerVerifier Create(VoiceAssistantSpeakerOptions? options = null, bool singleTalk = false)
    {
        options ??= SpeakerTestProfiles.Options("unused");
        SpeakerVerificationPolicy policy = SpeakerTestProfiles.Policy(_speaker, options, singleTalk: singleTalk);
        var verifier = new SpeechGatedSpeakerVerifier(_speaker, policy, SpeakerTestProfiles.Variant(SpeakerTestProfiles.Descriptor()), NullLogger.Instance);
        verifier.Start();
        _verifiers.Add(verifier);
        return verifier;
    }

    private static void FeedFrames(SpeechGatedSpeakerVerifier verifier, int count, float ownerScore, int startFrame = 0)
    {
        for (int i = 0; i < count; i++)
        {
            int frame = startFrame + i;
            verifier.OnSpeakerCapture(SpeakerTestProfiles.Frame(1, (long)frame * Hop, ScriptedSpeakerService.OwnerScoreAudio(ownerScore, Hop), sequence: frame));
        }
    }

    private static async Task WaitUntilAsync(Func<bool> condition, int timeoutMs = 3000)
    {
        DateTime deadline = DateTime.UtcNow.AddMilliseconds(timeoutMs);
        while (!condition())
        {
            if (DateTime.UtcNow > deadline)
                throw new TimeoutException("Condition was not met in time.");
            await Task.Delay(5);
        }
    }

    public void Dispose()
    {
        foreach (SpeechGatedSpeakerVerifier verifier in _verifiers)
            verifier.Dispose();
    }
}
