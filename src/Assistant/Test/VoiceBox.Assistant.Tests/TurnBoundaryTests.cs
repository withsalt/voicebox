using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Buffering;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Policies;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class TurnBoundaryTests
{
    private const int SampleRate = 16000;

    [Fact]
    public void SpeechCandidateAccumulator_UnconfirmedCandidateExceedingMaxPendingSamples_RetainsBoundedTailAndAccurateRms()
    {
        // Arrange (migrated from RecognitionPipelineConcurrencyTests.BargeInDetector_*)
        var track = new AudioTrack(16000);
        var accumulator = new SpeechCandidateAccumulator(track, minDurationMs: 100, minRms: 0.05f, sampleRate: 16000, channels: 1, maxPendingSamples: 2000);
        accumulator.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(100, 0.05f));

        float[] quiet = new float[1200];
        Array.Fill(quiet, 0.01f);
        var s1 = new AudioSegment(1, 0, 1200);
        track.Write(quiet, in s1);
        Assert.False(accumulator.AddSegment(in s1));
        Assert.Equal(1200, accumulator.CandidateSamples);

        var s2 = new AudioSegment(1, 1200, 2400);
        track.Write(quiet, in s2);
        Assert.False(accumulator.AddSegment(in s2));
        Assert.Equal(2000, accumulator.CandidateSamples);

        float[] loud = new float[1000];
        Array.Fill(loud, 0.1f);
        var s3 = new AudioSegment(1, 2400, 3400);
        track.Write(loud, in s3);
        Assert.True(accumulator.AddSegment(in s3));
        Assert.Equal(2000, accumulator.CandidateSamples);

        // Act & Assert
        AudioSegment pending = accumulator.TakePendingSegmentAndClear();
        Assert.Equal(new AudioSegment(1, 1400, 3400), pending);
        float[] flattened = new float[pending.Length];
        Assert.True(track.TryReadRange(in pending, 0, flattened, out int read, out AudioReadStatus status));
        Assert.Equal(AudioReadStatus.Ok, status);
        Assert.Equal(2000, read);
        Assert.Equal(0.01f, flattened[0]);
        Assert.Equal(0.01f, flattened[999]);
        Assert.Equal(0.1f, flattened[1000]);
        Assert.Equal(0.1f, flattened[1999]);
    }

    [Fact]
    public void SpeechCandidateAccumulator_OversizedSingleChunkAndMinSamplesExpansion_StayBoundedAndAccurate()
    {
        // Arrange (migrated from RecognitionPipelineConcurrencyTests.BargeInDetector_*)
        var track = new AudioTrack(16000);
        var accumulator = new SpeechCandidateAccumulator(track, minDurationMs: 100, minRms: 0.05f, sampleRate: 16000, channels: 1, maxPendingSamples: 1000);
        accumulator.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(50, 0.05f));

        float[] seed = new float[700];
        Array.Fill(seed, 0.01f);
        var seed1 = new AudioSegment(1, 0, 700);
        track.Write(seed, in seed1);
        Assert.False(accumulator.AddSegment(in seed1));
        var seed2 = new AudioSegment(1, 700, 1400);
        track.Write(seed, in seed2);
        Assert.False(accumulator.AddSegment(in seed2));

        float[] giant = new float[1500];
        Array.Fill(giant, 0.01f, 0, 500);
        Array.Fill(giant, 0.2f, 500, 1000);
        var giantSeg = new AudioSegment(1, 1400, 2900);
        track.Write(giant, in giantSeg);
        Assert.True(accumulator.AddSegment(in giantSeg));
        Assert.Equal(1000, accumulator.CandidateSamples);
        Assert.InRange(accumulator.ComputeRms(), 0.199, 0.201);

        AudioSegment keptSeg = accumulator.TakePendingSegmentAndClear();
        float[] kept = new float[keptSeg.Length];
        Assert.True(track.TryReadRange(in keptSeg, 0, kept, out _, out _));
        Assert.Equal(1000, kept.Length);
        Assert.All(kept, static sample => Assert.Equal(0.2f, sample));

        accumulator.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(200, 0.05f));
        float[] large = new float[3200];
        Array.Fill(large, 0.1f);
        var largeSeg = new AudioSegment(1, 2900, 6100);
        track.Write(large, in largeSeg);
        Assert.True(accumulator.AddSegment(in largeSeg));
        Assert.Equal(3200, accumulator.CandidateSamples);

        accumulator.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(50, 0.05f));
        Assert.True(accumulator.AddSegment(in largeSeg));
        Assert.Equal(1000, accumulator.CandidateSamples);
    }

    [Fact]
    public void SpeechCandidateAccumulator_BackwardGapAndGenerationShift_ResetsConfirmationCleanly()
    {
        // Arrange (migrated from AudioBufferPipelineRegressionTests.BargeInDetector_*)
        var track = new AudioTrack(16_000);
        var accumulator = new SpeechCandidateAccumulator(track, minDurationMs: 100, minRms: 0.05f, sampleRate: 16_000, channels: 1, maxPendingSamples: 2000);
        accumulator.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(100, 0.05f));
        float[] loud = Enumerable.Repeat(0.2f, 2000).ToArray();
        var fullSeg = new AudioSegment(1, 0, 2000);
        track.Write(loud, in fullSeg);

        var segA = new AudioSegment(1, 100, 2000);
        Assert.True(accumulator.AddSegment(in segA));
        Assert.True(accumulator.IsConfirmationMet);

        var backwardGap = new AudioSegment(1, 0, 50);
        Assert.False(accumulator.AddSegment(in backwardGap));
        Assert.False(accumulator.IsConfirmationMet);
        Assert.Equal(50, accumulator.CandidateSamples);

        var contiguous = new AudioSegment(1, 50, 1700);
        Assert.True(accumulator.AddSegment(in contiguous));
        Assert.True(accumulator.IsConfirmationMet);

        var discSeg = new AudioSegment(1, 1700, 1750);
        track.Write(Enumerable.Repeat(0.3f, 50).ToArray(), in discSeg, hasDiscontinuity: true);
        Assert.False(accumulator.AddSegment(in discSeg));
        Assert.False(accumulator.IsConfirmationMet);
        Assert.Equal(50, accumulator.CandidateSamples);

        track.Reset();
        Assert.Equal(AudioSegment.Empty, accumulator.TakePendingSegmentAndClear());
    }

    [Fact]
    public void SpeechCandidateAccumulator_PeriodicHeadTrimOver300Frames_MaintainsExactRmsWithoutDrift()
    {
        // Arrange (migrated from AudioBufferPipelineRegressionTests.BargeInDetector_*)
        var track = new AudioTrack(16_000);
        var accumulator = new SpeechCandidateAccumulator(track, minDurationMs: 50, minRms: 0.05f, sampleRate: 16_000, channels: 1, maxPendingSamples: 1000);
        accumulator.BeginCandidate(interruptedTurnId: 0, new BargeInConfirmationSettings(50, 0.05f));

        long cursor = 0;
        for (int i = 0; i < 320; i++)
        {
            float amp = i < 280 ? 0.01f : 0.2f;
            float[] frame = Enumerable.Repeat(amp, 100).ToArray();
            var seg = new AudioSegment(1, cursor, cursor + 100);
            cursor += 100;
            track.Write(frame, in seg);
            _ = accumulator.AddSegment(in seg);
        }

        Assert.True(accumulator.IsConfirmationMet);
        Assert.Equal(1000, accumulator.CandidateSamples);
        Assert.InRange(accumulator.ComputeRms(), 0.1999, 0.2001);
        Assert.Equal(new AudioSegment(1, cursor - 1000, cursor), accumulator.TakePendingSegmentAndClear());
    }

    [Fact]
    public void SpeechCandidateGate_IdleListeningAndThinkingBargeIn_EnforceConfirmationAndSpeakerGate()
    {
        // Arrange
        var track = new AudioTrack(16_000);
        var accumulator = new SpeechCandidateAccumulator(track, minDurationMs: 100, minRms: 0.05f, sampleRate: 16_000, channels: 1);
        var gate = new SpeechCandidateGate(
            accumulator,
            thinkingGate: new BargeInConfirmationSettings(100, 0.05f),
            listeningGate: new BargeInConfirmationSettings(100, 0.05f));
        TurnState idle = TurnState.Initial with { ConversationState = AssistantState.Idle };
        TurnState thinking = TurnState.Initial with { ConversationState = AssistantState.Thinking, TurnId = 5 };
        TurnState speaking = TurnState.Initial with { ConversationState = AssistantState.Speaking, TurnId = 5 };

        // Act 1: Idle with listening gate starts ListeningCandidate, discards on brief speech end, confirms on sufficient audio.
        SpeechStartedDecision idleStart = gate.ObserveSpeechStarted(in idle, enableBargeIn: true, proposedTurnId: 1);
        Assert.Equal(SpeechStartedDecisionKind.ListeningCandidate, idleStart.Kind);
        Assert.True(gate.IsCandidateActive);

        Assert.True(gate.TryDiscardOnSpeechEnded(in idle, TimeSpan.FromMilliseconds(40), out SpeechEndedDecision discarded));
        Assert.Equal(SpeechEndedDecisionKind.DiscardedListeningCandidate, discarded.Kind);
        Assert.False(gate.IsCandidateActive);

        _ = gate.ObserveSpeechStarted(in idle, enableBargeIn: true, proposedTurnId: 1);
        var seg = new AudioSegment(1, 0, 1600);
        track.Write(Enumerable.Repeat(0.2f, 1600).ToArray(), in seg);
        Assert.True(gate.TryObserveCandidateSegment(in idle, in seg, BargeInSpeakerGateStatus.Match, proposedTurnId: 1, out SpeakingDecision confirmed));
        Assert.Equal(SpeakingDecisionKind.ConfirmedListening, confirmed.Kind);
        Assert.Equal(1L, confirmed.TurnId);
        Assert.Equal(seg, gate.TakePendingSegmentAndClear());

        // Act 2: Speaking is ignored (handled exclusively by RenderAware BargeInSession); Thinking requires speaker gate.
        Assert.Equal(SpeechStartedDecisionKind.Ignored, gate.ObserveSpeechStarted(in speaking, enableBargeIn: true, proposedTurnId: 6).Kind);
        Assert.Equal(SpeechStartedDecisionKind.BargeInCandidate, gate.ObserveSpeechStarted(in thinking, enableBargeIn: true, proposedTurnId: 6).Kind);
        Assert.True(gate.TryObserveCandidateSegment(in thinking, in seg, BargeInSpeakerGateStatus.Pending, proposedTurnId: 6, out SpeakingDecision pendingDec));
        Assert.Equal(SpeakingDecisionKind.None, pendingDec.Kind);
        Assert.True(gate.IsAwaitingSpeaker);

        SpeakingDecision rejected = gate.ResolveSpeakerGate(in thinking, BargeInSpeakerGateStatus.Rejected, proposedTurnId: 6);
        Assert.Equal(SpeakingDecisionKind.RejectedBySpeaker, rejected.Kind);
        Assert.Equal(5L, rejected.InterruptedTurnId);
        Assert.False(gate.IsCandidateActive);
    }

    [Fact]
    public void UtteranceSegmentBuffer_PreAdmissionBufferingAttachDrainAndOverflow_PreserveExactOrder()
    {
        // Arrange
        var buffer = new UtteranceSegmentBuffer(capacity: 4);
        var sStale = new AudioSegment(1, 0, 160);
        var s1 = new AudioSegment(1, 160, 320);
        var s2 = new AudioSegment(1, 320, 480);
        var s3 = new AudioSegment(1, 480, 640);
        var s4 = new AudioSegment(1, 640, 800);

        // Act 1: Buffer stale utterance 1 + current utterance 2 segments; overflow detected when ring full.
        Assert.True(buffer.TryWriteOrBuffer(1, utteranceId: 1, inSpeech: true, in sStale, out _, out _, out _, out _));
        Assert.True(buffer.TryWriteOrBuffer(1, utteranceId: 2, inSpeech: true, in s1, out _, out _, out _, out _));
        Assert.True(buffer.TryWriteOrBuffer(1, utteranceId: 2, inSpeech: true, in s2, out _, out _, out _, out _));
        Assert.True(buffer.TryWriteOrBuffer(1, utteranceId: 3, inSpeech: true, in s3, out _, out _, out _, out _));
        Assert.False(buffer.TryWriteOrBuffer(1, utteranceId: 3, inSpeech: true, in s4, out _, out _, out bool deferredOverflow, out _));
        Assert.True(deferredOverflow);

        // Act 2: Attach sink for utterance 2 -> drops stale utterance 1, drains utterance 2 [s1, s2], leaves utterance 3 buffered!
        var sink = new RecordingAudioSegmentSink(maxAccepted: 3);
        Assert.True(buffer.AttachDirectSink(
            sink,
            ownerTurnId: 10,
            admissionEpoch: 1,
            utteranceId: 2,
            currentAdmissionEpoch: 1,
            currentUtteranceId: 2,
            inSpeech: true,
            sinkIsClosing: false));
        Assert.Equal([s1, s2], sink.Segments);
        Assert.True(buffer.HasDirectSink);
        Assert.Equal(1, buffer.Count);

        // Act 3: Direct write succeeds for 3rd chunk, reports directOverflow on 4th chunk.
        Assert.True(buffer.TryWriteOrBuffer(
            1,
            utteranceId: 2,
            inSpeech: true,
            in s4,
            out bool directAttempted,
            out bool directOverflow,
            out _,
            out long ownerTurnId));
        Assert.True(directAttempted);
        Assert.False(directOverflow);
        Assert.Equal(10L, ownerTurnId);

        Assert.False(buffer.TryWriteOrBuffer(1, utteranceId: 2, inSpeech: true, in s4, out directAttempted, out directOverflow, out _, out _));
        Assert.True(directAttempted);
        Assert.True(directOverflow);

        // Act 4: ClearDirectSink only clears matching turnId.
        buffer.ClearDirectSink(ownerTurnId: 99);
        Assert.True(buffer.HasDirectSink);
        buffer.ClearDirectSink(ownerTurnId: 10);
        Assert.False(buffer.HasDirectSink);
        Assert.True(buffer.TryReadAdmitted(currentAdmissionEpoch: 1, maxUtteranceId: 3, out AudioSegment remaining));
        Assert.Equal(s3, remaining);
    }

    [Theory]
    [InlineData(500, true, true)]
    [InlineData(501, true, false)]
    [InlineData(700, true, false)]
    [InlineData(701, false, false)]
    public void WakeupReplayGate_FollowUpAndSeamlessWindow_UsesEndSampleExclusiveAndPreservesOnBriefBreath(
        int detectionAfterWakeEndMs,
        bool expectedHasFollowUp,
        bool expectedSeamlessAuth)
    {
        // Arrange (migrated from WakeupFollowUpAndReplayTests.SpeechBoundaryIngress_FollowUpWindow_*)
        var gate = new WakeupReplayGate();
        const long wakeEnd = 10_000;
        var followUp = new WakeupFollowUp(
            Id: 1,
            WakeupGeneration: 1,
            AdmissionEpoch: 0,
            Keyword: "小木小木",
            Duration: TimeSpan.FromMilliseconds(400),
            UserId: "alice",
            StreamEpoch: 1,
            WakeEndSample: wakeEnd,
            DeadlineSample: wakeEnd + Ms(700),
            SeamlessAuthEndSample: wakeEnd + Ms(500));

        long token = gate.ResetForWakeupInterrupt(muteUntilReplay: true);
        Assert.True(gate.IsMuted);
        Assert.False(gate.TryBeginReplay(expectedReplayToken: token + 1, currentAdmissionEpoch: 2, authorizeReplay: false, "alice", in followUp, out _));
        Assert.True(gate.TryBeginReplay(
            expectedReplayToken: token,
            currentAdmissionEpoch: 2,
            authorizeReplay: false,
            "alice",
            in followUp,
            out WakeupFollowUp bound));
        Assert.Equal(2L, bound.AdmissionEpoch);
        Assert.False(gate.IsMuted);

        long detectionSample = wakeEnd + Ms(detectionAfterWakeEndMs);
        long paddedStartSample = Math.Max(0, detectionSample - Ms(300));
        var seg = new AudioSegment(1, paddedStartSample, detectionSample);

        // Act
        WakeupReplayAuthorization auth = gate.EvaluateOnSpeechStarted(currentAdmissionEpoch: 2, in seg);

        // Assert
        Assert.Equal(expectedHasFollowUp, auth.MatchedFollowUp.HasValue);
        Assert.Equal(expectedSeamlessAuth, auth.SeamlessAuthMatched);
        Assert.Equal(expectedSeamlessAuth, auth.WakeupReplayAuthorized);
        if (expectedSeamlessAuth)
            Assert.Equal("alice", auth.AuthorizedUserId);

        // If within follow-up window, a discarded brief breath must NOT strip the follow-up for the next speech!
        if (expectedHasFollowUp)
        {
            WakeupReplayAuthorization secondAuth = gate.EvaluateOnSpeechStarted(currentAdmissionEpoch: 2, in seg);
            Assert.True(secondAuth.MatchedFollowUp.HasValue);
        }
    }

    [Fact]
    public void WakeupReplayGate_ReplayAuthorization_IsScopedToReplayThreadAndSingleSpeechStart()
    {
        // Arrange (migrated from CaptureTimelineAndPipelineTests.SpeechBoundaryIngress_WakeupReplayAuthorization_*)
        var gate = new WakeupReplayGate();
        var seg = new AudioSegment(1, 0, 1600);
        Assert.True(gate.TryBeginReplay(0, currentAdmissionEpoch: 1, authorizeReplay: true, "alice", default, out _));

        // Act 1: Different thread must NOT consume replay authorization (join synchronously so current thread ID stays constant).
        WakeupReplayAuthorization otherThreadAuth = default;
        var otherThread = new Thread(() => otherThreadAuth = gate.EvaluateOnSpeechStarted(currentAdmissionEpoch: 1, in seg));
        otherThread.Start();
        Assert.True(otherThread.Join(TimeSpan.FromSeconds(5)));
        Assert.False(otherThreadAuth.StartedOnReplay);
        Assert.False(otherThreadAuth.WakeupReplayAuthorized);

        // Act 2: Replay thread consumes authorization ONCE; second speech start on same thread is NOT authorized.
        WakeupReplayAuthorization firstAuth = gate.EvaluateOnSpeechStarted(currentAdmissionEpoch: 1, in seg);
        WakeupReplayAuthorization secondAuth = gate.EvaluateOnSpeechStarted(currentAdmissionEpoch: 1, in seg);

        // Assert
        Assert.True(firstAuth.StartedOnReplay);
        Assert.True(firstAuth.WakeupReplayAuthorized);
        Assert.Equal("alice", firstAuth.AuthorizedUserId);
        Assert.False(secondAuth.StartedOnReplay);
        Assert.False(secondAuth.WakeupReplayAuthorized);
    }

    private static int Ms(int milliseconds) => SampleRate * milliseconds / 1000;
}
