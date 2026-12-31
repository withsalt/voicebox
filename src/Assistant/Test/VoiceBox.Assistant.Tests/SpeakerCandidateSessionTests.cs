using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.Speaker.Controllers;
using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerCandidateSessionTests
{
    [Fact]
    public void UpsertAnchored_ReusesCandidateAndEnforcesPerWindowAndCompletionDeadlines()
    {
        var clock = new ManualTimeProvider();
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromMilliseconds(300));
        var session = new SpeakerCandidateSession(verifier, clock);

        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 4000);
        long gen1 = session.UpsertAnchored(
            new SpeakerCandidateAnchor(SpeakerVerificationPurpose.Wakeup, StreamEpoch: 1, StartSample: 0, EndSampleExclusive: 4000));
        SpeakerCandidateId cid1 = session.CandidateId;
        Assert.True(session.TryEvaluate(gen1, out SpeakerCandidateEvaluation eval1, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Pending, eval1.Result.Status);

        clock.Advance(TimeSpan.FromMilliseconds(200));
        long gen2 = session.UpsertAnchored(
            new SpeakerCandidateAnchor(SpeakerVerificationPurpose.Wakeup, StreamEpoch: 1, StartSample: 0, EndSampleExclusive: 5600));
        Assert.Equal(gen1, gen2);
        Assert.Equal(cid1, session.CandidateId);
        Assert.True(session.TryEvaluate(gen2, out SpeakerCandidateEvaluation eval2, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Pending, eval2.Result.Status);
        Assert.Equal(TimeSpan.FromMilliseconds(100), eval2.RemainingInferenceBudget);

        verifier.NextResult = q => PendingWithWindow(q, windowStart: 2000, windowEnd: 6000);
        clock.Advance(TimeSpan.FromMilliseconds(200));
        Assert.True(session.TryEvaluate(gen2, out SpeakerCandidateEvaluation evalNewWindow, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Pending, evalNewWindow.Result.Status);
        Assert.Equal(TimeSpan.FromMilliseconds(300), evalNewWindow.RemainingInferenceBudget);

        clock.Advance(TimeSpan.FromMilliseconds(300));
        Assert.True(session.TryEvaluate(gen2, out SpeakerCandidateEvaluation evalTimeout, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, evalTimeout.Result.Status);
        Assert.Equal(SpeakerVerificationReason.InferenceTimeout, evalTimeout.Result.Reason);

        session.Reset();
        Assert.Contains(cid1, verifier.CancelledCandidates);

        verifier.NextResult = q => SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        long gen3 = session.UpsertAnchored(
            new SpeakerCandidateAnchor(SpeakerVerificationPurpose.Wakeup, StreamEpoch: 1, StartSample: 0, EndSampleExclusive: 6400, InputComplete: true));
        Assert.True(session.TryEvaluate(gen3, out SpeakerCandidateEvaluation sealedWait1, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Pending, sealedWait1.Result.Status);

        clock.Advance(TimeSpan.FromMilliseconds(300));
        Assert.True(session.TryEvaluate(gen3, out SpeakerCandidateEvaluation sealedTimeout, enforceCompleteBudget: true));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, sealedTimeout.Result.Status);
        Assert.Equal(SpeakerVerificationReason.InferenceTimeout, sealedTimeout.Result.Reason);
    }

    [Fact]
    public void SingleTalk_BeforeInputComplete_SuppressesTransientUnavailableAndTimeout_UntilSealed()
    {
        var clock = new ManualTimeProvider();
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromMilliseconds(200));
        var session = new SpeakerCandidateSession(verifier, clock);

        long gen = session.Begin(SpeakerVerificationPurpose.SingleTalk);
        Assert.True(session.TryExtendContiguousRange(gen, streamEpoch: 1, startSample: 0, endSampleExclusive: 4000, out bool rangeInvalid));
        Assert.False(rangeInvalid);

        verifier.NextResult = q => SpeakerVerificationResult.Unavailable(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation evalUnavail));
        Assert.Equal(SpeakerVerificationStatus.Pending, evalUnavail.Result.Status);

        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 4000);
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation evalPending1));
        Assert.Equal(SpeakerVerificationStatus.Pending, evalPending1.Result.Status);
        clock.Advance(TimeSpan.FromSeconds(10));
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation evalPending2));
        Assert.Equal(SpeakerVerificationStatus.Pending, evalPending2.Result.Status);

        Assert.True(
            session.TryCompleteInput(out long sealedGen, out SpeakerVerificationPurpose purpose, out bool hasRange, out SpeakerEvidenceQuery sealedQuery));
        Assert.Equal(gen, sealedGen);
        Assert.Equal(SpeakerVerificationPurpose.SingleTalk, purpose);
        Assert.True(hasRange);
        Assert.True(sealedQuery.InputComplete);

        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation sealedPending));
        Assert.Equal(SpeakerVerificationStatus.Pending, sealedPending.Result.Status);
        clock.Advance(TimeSpan.FromMilliseconds(200));
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation sealedTimeout));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, sealedTimeout.Result.Status);
        Assert.Equal(SpeakerVerificationReason.InferenceTimeout, sealedTimeout.Result.Reason);
    }

    [Fact]
    public async Task StreamingWait_UpgradesInfiniteWaitToFiniteBudget_ReEvaluatesOnPulse_AndCachesFinalVerdict()
    {
        var clock = new ManualTimeProvider();
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromMilliseconds(500));
        var session = new SpeakerCandidateSession(verifier, clock);

        SpeakerCandidateId cid = verifier.NewCandidateId();
        var anchor = new SpeakerCandidateAnchor(
            SpeakerVerificationPurpose.BargeInCommand,
            StreamEpoch: 1,
            StartSample: 0,
            EndSampleExclusive: 3200,
            MaxEndSampleExclusive: 32000,
            OwnerTurnId: 7);
        long gen = session.BeginDeferred(cid, in anchor, out SpeakerCandidateRetirement initialRetirement);
        Assert.True(initialRetirement.IsEmpty);

        verifier.NextResult = q => SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        Task signal1 = verifier.EvidenceChanged!;
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation eval1));
        Assert.Equal(Timeout.InfiniteTimeSpan, eval1.RemainingInferenceBudget);
        Assert.True(
            session.TryStartStreamingWait(
                gen,
                signal1,
                eval1.RemainingInferenceBudget,
                CancellationToken.None,
                out Task<SpeakerCandidateEvaluation?> infiniteWait));
        Assert.False(session.TryStartStreamingWait(gen, signal1, Timeout.InfiniteTimeSpan, CancellationToken.None, out _));

        Assert.True(session.TryExtendRange(gen, streamEpoch: 1, endSampleExclusive: 6400, hasDiscontinuity: false, out bool invalidFrame));
        Assert.False(invalidFrame);
        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 4000);
        Task signal2 = verifier.EvidenceChanged!;
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation eval2));
        Assert.Equal(TimeSpan.FromMilliseconds(500), eval2.RemainingInferenceBudget);

        Assert.True(
            session.TryStartStreamingWait(
                gen,
                signal2,
                eval2.RemainingInferenceBudget,
                CancellationToken.None,
                out Task<SpeakerCandidateEvaluation?> finiteWait));
        Assert.Null(await infiniteWait.WaitAsync(TimeSpan.FromSeconds(2)));

        verifier.NextResult = q => new SpeakerVerificationResult(
            SpeakerVerificationStatus.Match,
            0.91f,
            0.65f,
            q.StreamEpoch,
            q.CandidateStartSample,
            q.CandidateEndSampleExclusive,
            SpeakerVerificationReason.HighConfidenceMatch,
            CandidateId: q.CandidateId);
        verifier.PulseEvidenceChanged();

        SpeakerCandidateEvaluation? outcome = await finiteWait.WaitAsync(TimeSpan.FromSeconds(2));
        Assert.NotNull(outcome);
        Assert.Equal(gen, outcome.Value.Generation);
        Assert.Equal(7, outcome.Value.OwnerTurnId);
        Assert.Equal(SpeakerVerificationStatus.Match, outcome.Value.Result.Status);

        Assert.True(session.TryExtendRange(gen, streamEpoch: 1, endSampleExclusive: 9600, hasDiscontinuity: false, out bool afterFinalInvalid));
        Assert.False(afterFinalInvalid);
        Assert.True(session.TryGetSnapshot(gen, out SpeakerCandidateSnapshot snap));
        Assert.Equal(6400, snap.EndSampleExclusive);

        int callsBefore = verifier.EvaluateCallCount;
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation cachedEval));
        Assert.Equal(SpeakerVerificationStatus.Match, cachedEval.Result.Status);
        Assert.Equal(callsBefore, verifier.EvaluateCallCount);

        SpeakerCandidateRetirement acceptRetirement = session.ResetDeferred(cancelCandidate: false);
        Assert.True(acceptRetirement.CancelledCandidate.IsNone);
        session.ExecuteRetirement(in acceptRetirement);
        Assert.DoesNotContain(cid, verifier.CancelledCandidates);
    }

    [Fact]
    public async Task StreamingWait_ResetDeferred_CancelsActiveWaitAndRetiresCandidateOutsideLock()
    {
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromSeconds(5));
        var session = new SpeakerCandidateSession(verifier, TimeProvider.System);

        SpeakerCandidateId cid = verifier.NewCandidateId();
        var anchor = new SpeakerCandidateAnchor(
            SpeakerVerificationPurpose.BargeInCommand,
            StreamEpoch: 1,
            StartSample: 0,
            EndSampleExclusive: 4000,
            MaxEndSampleExclusive: 32000,
            OwnerTurnId: 3);
        long gen = session.BeginDeferred(cid, in anchor, out _);

        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 4000);
        Task signal = verifier.EvidenceChanged!;
        Assert.True(session.TryEvaluate(gen, out SpeakerCandidateEvaluation eval));
        Assert.True(
            session.TryStartStreamingWait(
                gen,
                signal,
                eval.RemainingInferenceBudget,
                CancellationToken.None,
                out Task<SpeakerCandidateEvaluation?> waitTask));

        SpeakerCandidateRetirement retirement = session.ResetDeferred();
        Assert.False(session.IsActive);
        Assert.Equal(cid, retirement.CancelledCandidate);
        Assert.NotNull(retirement.WaitToCancel);
        Assert.DoesNotContain(cid, verifier.CancelledCandidates);

        session.ExecuteRetirement(in retirement);
        Assert.Contains(cid, verifier.CancelledCandidates);
        Assert.Null(await waitTask.WaitAsync(TimeSpan.FromSeconds(2)));
    }

    [Fact]
    public void WakeupSessionGate_WithSpeakerCandidateSession_AuthorizesDeniesAndTimesOutViaUnifiedSession()
    {
        var clock = new ManualTimeProvider();
        using var wakeupService = new ControllableWakeupService();
        using var verifier = new ScriptedSpeakerVerifier(inferenceTimeout: TimeSpan.FromMilliseconds(200));
        var speakerSession = new SpeakerCandidateSession(verifier, clock);
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(time: clock),
            wakeupService,
            preRollSamples: 8000,
            idleTimeout: TimeSpan.FromSeconds(10),
            speakerLeadInMs: 50,
            speakerSession,
            wakeupStrongScoreMargin: 15,
            postTriggerEvidenceSamples: 0,
            NullLogger.Instance);
        gate.Start();

        float[] frameAudio = new float[1600];
        long cursor = 0;
        ProcessedCaptureHeader NextHeader()
        {
            long start = cursor;
            cursor += frameAudio.Length;
            return new ProcessedCaptureHeader(
                new CaptureRange(StreamEpoch: 1, 1, 1, start, cursor, clock.GetTimestamp()),
                16000,
                1,
                DelaySamples: 0,
                HasDiscontinuity: false);
        }

        // Case 1: Pending -> Match -> ContinuousConversation.
        verifier.NextResult = q => PendingWithWindow(q, windowStart: 0, windowEnd: 1600);
        wakeupService.ArmWakeupOnNextFeed("你好小智", startTimeMs: 0, durationMs: 100, score: 90, threshold: 50);
        WakeupAudioDecision pendingDecision = gate.OnAudio(NextHeader(), frameAudio);
        Assert.Null(pendingDecision.Wakeup);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);

        verifier.NextResult = q => new SpeakerVerificationResult(
            SpeakerVerificationStatus.Match,
            0.92f,
            0.65f,
            q.StreamEpoch,
            q.CandidateStartSample,
            q.CandidateEndSampleExclusive,
            SpeakerVerificationReason.HighConfidenceMatch,
            CandidateId: q.CandidateId,
            MatchedUserId: "owner");
        WakeupAudioDecision matchDecision = gate.OnAudio(NextHeader(), frameAudio);
        Assert.NotNull(matchDecision.Wakeup);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        // Case 2: Mismatch returns to wake word.
        _ = gate.ReturnToWakeWord();
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        verifier.NextResult = q => new SpeakerVerificationResult(
            SpeakerVerificationStatus.Mismatch,
            0.2f,
            0.65f,
            q.StreamEpoch,
            q.CandidateStartSample,
            q.CandidateEndSampleExclusive,
            SpeakerVerificationReason.MajorityMismatch,
            CandidateId: q.CandidateId);
        wakeupService.ArmWakeupOnNextFeed("你好小智", startTimeMs: 0, durationMs: 100, score: 90, threshold: 50);
        WakeupAudioDecision deniedDecision = gate.OnAudio(NextHeader(), frameAudio);
        Assert.Null(deniedDecision.Wakeup);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);

        // Case 3: Stuck WaitingForInference expires via bounded timeout and rejects wakeup.
        verifier.NextResult = q => PendingWithWindow(q, windowStart: q.CandidateStartSample, windowEnd: q.CandidateEndSampleExclusive);
        wakeupService.ArmWakeupOnNextFeed("你好小智", startTimeMs: 0, durationMs: 100, score: 90, threshold: 50);
        WakeupAudioDecision timeoutWait = gate.OnAudio(NextHeader(), frameAudio);
        Assert.Null(timeoutWait.Wakeup);
        int cancelledBefore = verifier.CancelledCandidates.Count;

        clock.Advance(TimeSpan.FromMilliseconds(250));
        WakeupAudioDecision timeoutExpired = gate.OnAudio(NextHeader(), frameAudio);
        Assert.Null(timeoutExpired.Wakeup);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        Assert.True(verifier.CancelledCandidates.Count > cancelledBefore);
    }

    private static SpeakerVerificationResult PendingWithWindow(SpeakerEvidenceQuery q, long windowStart, long windowEnd)
        => SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForInference) with
        {
            PendingWindowStartSample = windowStart,
            PendingWindowEndSampleExclusive = windowEnd,
        };
}