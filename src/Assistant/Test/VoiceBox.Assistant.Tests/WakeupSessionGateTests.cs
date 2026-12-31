using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.Wakeup.Adapters;
using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.Capabilities.Wakeup.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.WakeupService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class WakeupSessionGateTests
{
    private const int SampleRate = 16000;
    private static readonly PcmFormat Format16kMono = new(SampleRate, 1);

    [Fact]
    public void Bug13_WakeupSessionGate_BeforeStartAndAfterStop_ModeIsDisabledAndResetsPendingState()
    {
        // Arrange (BUG-13 flipped green: Disabled before Start, WaitingForWakeWord on Start, Disabled on Stop & Dispose)
        using var wakeup = new ControllableWakeupService();
        var clock = new ManualTimeProvider();
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono),
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 50,
            logger: NullLogger.Instance);

        // Assert before Start
        Assert.Equal(AssistantWakeMode.Disabled, gate.Mode);

        // Act 1: Start -> WaitingForWakeWord -> wakeup -> ContinuousConversation.
        gate.Start();
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);

        float[] pcm = new float[1600];
        _ = gate.OnAudio(MakeHeader(1, 0, pcm.Length), pcm);
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        WakeupAudioDecision woke = gate.OnAudio(MakeHeader(2, pcm.Length, pcm.Length), pcm);
        Assert.NotNull(woke.Wakeup);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        // Act 2: Stop resets mode back to Disabled and drops audio frames.
        gate.Stop();
        Assert.Equal(AssistantWakeMode.Disabled, gate.Mode);
        WakeupAudioDecision stoppedDecision = gate.OnAudio(MakeHeader(3, pcm.Length * 2, pcm.Length), pcm);
        Assert.Equal(WakeupAudioRoute.WakeDetectorOnly, stoppedDecision.Route);
        Assert.Equal(AssistantWakeMode.Disabled, stoppedDecision.NewMode);
        Assert.Null(stoppedDecision.Wakeup);

        // Act 3: Restart enters WaitingForWakeWord cleanly and clears stale _waitingEvaluatedCaptureEnd.
        gate.Start();
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        gate.Dispose();
        Assert.Equal(AssistantWakeMode.Disabled, gate.Mode);
    }

    [Fact]
    public void Bug13_WakeupSessionGate_RestartAfterPendingSpeakerWait_ClearsWaitingEvaluatedCaptureEnd()
    {
        using var wakeup = new ControllableWakeupService();
        var clock = new ManualTimeProvider();
        bool returnMatch = false;
        int evaluateCalls = 0;
        var speakerSession = new ScriptedSpeakerCandidateSession(q =>
        {
            evaluateCalls++;
            return returnMatch
                ? new SpeakerVerificationResult(
                    SpeakerVerificationStatus.Match,
                    0.90f,
                    0.65f,
                    q.StreamEpoch,
                    q.CandidateStartSample,
                    q.CandidateEndSampleExclusive,
                    SpeakerVerificationReason.HighConfidenceMatch,
                    1,
                    1,
                    1,
                    HighConfidenceMatch: true,
                    CandidateId: q.CandidateId,
                    MatchedUserId: "owner")
                : SpeakerVerificationResult.Pending(0.65f, in q, SpeakerVerificationReason.WaitingForEvidence);
        });
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono),
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 50,
            speakerSession: speakerSession,
            logger: NullLogger.Instance);

        gate.Start();
        float[] pcm = new float[1600];
        _ = gate.OnAudio(MakeHeader(1, 0, pcm.Length), pcm);
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        // Frame 2 (end=3200) evaluates Pending and caches _waitingEvaluatedCaptureEnd = 3200.
        WakeupAudioDecision pending = gate.OnAudio(MakeHeader(2, pcm.Length, pcm.Length), pcm);
        Assert.Null(pending.Wakeup);
        Assert.Equal(1, evaluateCalls);

        // Stop + Start must clear _waitingEvaluatedCaptureEnd so a new wakeup ending at the exact same captureEnd=3200 evaluates cleanly!
        gate.Stop();
        Assert.Equal(AssistantWakeMode.Disabled, gate.Mode);
        returnMatch = true;
        gate.Start();

        _ = gate.OnAudio(MakeHeader(1, 0, pcm.Length, streamEpoch: 2), pcm);
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        WakeupAudioDecision accepted = gate.OnAudio(MakeHeader(2, pcm.Length, pcm.Length, streamEpoch: 2), pcm);
        Assert.NotNull(accepted.Wakeup);
        Assert.Equal("owner", accepted.MatchedUserId);
        Assert.Equal(2, evaluateCalls);
    }

    [Fact]
    public async Task AsyncStaleOnWakeupStop_DoesNotKillWakeupDetectorAfterConsumption()
    {
        // Arrange (migrated from WakeupSessionGateConcurrencyTests)
        using var wakeup = new ControllableWakeupService();
        var logEntered = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var releaseLog = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var logger = new BlockingDebugLogger("唤醒词命中:", logEntered, releaseLog);

        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(format: Format16kMono),
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 50,
            logger: logger);
        gate.Start();

        float[] audio = new float[1600];
        long cursor = 0;
        long seq = 0;
        ProcessedCaptureHeader NextHeader()
        {
            long start = cursor;
            cursor += audio.Length;
            return MakeHeader(++seq, start, audio.Length);
        }

        _ = gate.OnAudio(NextHeader(), audio);
        Assert.Equal(1, wakeup.FeedCount);

        // Act: Fire OnWakeup asynchronously and pause before StopIfCurrent.
        Task asyncWake = Task.Run(() => wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0)));
        await logEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        WakeupAudioDecision consumed = gate.OnAudio(NextHeader(), audio);
        Assert.NotNull(consumed.Wakeup);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);
        Assert.True(wakeup.IsListening);
        Assert.True(wakeup.StopCount >= 1);
        Assert.True(wakeup.StartCount >= 2);

        releaseLog.TrySetResult();
        await asyncWake.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert: Detector remains listening and accepts subsequent frames.
        Assert.True(wakeup.IsListening);
        int feedsBefore = wakeup.FeedCount;
        _ = gate.OnAudio(NextHeader(), audio);
        Assert.Equal(feedsBefore + 1, wakeup.FeedCount);
    }

    [Fact]
    public async Task WakeupDetectorAdapter_ConcurrentFeedAndDispose_DoesNotThrowObjectDisposedException()
    {
        for (int iteration = 0; iteration < 40; iteration++)
        {
            using var wakeup = new ControllableWakeupService();
            var adapter = new WakeupDetectorAdapter(wakeup);
            adapter.SetGateState(epoch: 1, active: true);
            adapter.StartIfCurrent(epoch: 1);

            using var startBarrier = new Barrier(3);
            float[] samples = new float[160];

            Task feeder = Task.Run(() =>
            {
                startBarrier.SignalAndWait();
                for (int i = 0; i < 20; i++)
                    adapter.FeedIfActive(samples);
            });
            Task stopper = Task.Run(() =>
            {
                startBarrier.SignalAndWait();
                adapter.StopIfCurrent(epoch: 1, requireGateState: true);
            });
            Task disposer = Task.Run(() =>
            {
                startBarrier.SignalAndWait();
                adapter.Dispose();
            });

            await Task.WhenAll(feeder, stopper, disposer).WaitAsync(TimeSpan.FromSeconds(5));
            Assert.False(wakeup.IsListening);
        }
    }

    [Fact]
    public void WakeupSessionGate_AfterSkippedFramesFromPlaybackGuard_ReanchorsAndPreventsClockDrift()
    {
        // Arrange (migrated from WakeupFollowUpAndReplayTests)
        using var kws = new ControllableWakeupService();
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(format: Format16kMono),
            kws,
            preRollSamples: Ms(2500),
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 400,
            logger: NullLogger.Instance);
        gate.Start();

        float[] chunk = new float[Ms(100)];
        long cursor = 0;
        long seq = 0;
        for (int i = 0; i < 4; i++)
        {
            _ = gate.OnAudio(MakeHeader(++seq, cursor, chunk.Length), chunk);
            cursor += chunk.Length;
        }

        kws.ArmWakeupOnNextFeed(keyword: "小木小木", startTimeMs: 0, durationMs: 300);
        WakeupAudioDecision first = gate.OnAudio(MakeHeader(++seq, cursor, chunk.Length), chunk);
        cursor += chunk.Length;
        Assert.NotNull(first.Wakeup);
        Assert.Equal(1, first.WakeupGeneration);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        // Act: Skip 500ms during playback guard.
        cursor += Ms(500);
        long postGuardOrigin = cursor;
        int restartsBeforeGap = kws.StartCount;
        float[] silence100 = new float[Ms(100)];
        _ = gate.OnAudio(MakeHeader(++seq, cursor, silence100.Length), silence100);
        cursor += silence100.Length;
        Assert.True(kws.StartCount > restartsBeforeGap, "Expected KWS restart after skipped capture gap.");

        int guardMs = WakeupSessionGate.DefaultPostWakeTailGuardMs;
        float[] postAudio = new float[Ms(400 + guardMs + 200)];
        kws.ArmWakeupOnNextFeed(keyword: "小木小木", startTimeMs: 100, durationMs: 400);
        WakeupAudioDecision second = gate.OnAudio(MakeHeader(++seq, cursor, postAudio.Length), postAudio);

        // Assert: Zero clock drift relative to AudioBuffer.Processed.
        Assert.NotNull(second.Wakeup);
        Assert.Equal(2, second.WakeupGeneration);
        Assert.Equal(postGuardOrigin + Ms(500), second.WakeEndSample);
        Assert.Equal(new AudioSegment(1, postGuardOrigin + Ms(500 + guardMs), postGuardOrigin + Ms(700 + guardMs)), second.ReplaySegment);
    }

    [Fact]
    public void Bug08_WakeupSessionGate_ReturnToWakeWordDuringFeedAudio_DoesNotLeakConversationRoute()
    {
        // Arrange (migrated from BugFixRegressionTests)
        using var wakeup = new ControllableWakeupService();
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(format: Format16kMono),
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 0,
            logger: NullLogger.Instance);
        gate.Start();

        float[] audio = new float[1600];
        _ = gate.OnAudio(MakeHeader(1, 0, audio.Length), audio);

        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        WakeupAudioDecision woke = gate.OnAudio(MakeHeader(2, 1600, audio.Length), audio);
        Assert.NotNull(woke.Wakeup);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        // Act: ReturnToWakeWord invoked synchronously inside FeedAudio.
        wakeup.ArmCallbackOnNextFeed(() => gate.ReturnToWakeWord());
        WakeupAudioDecision afterReturn = gate.OnAudio(MakeHeader(3, 3200, audio.Length), audio);

        // Assert
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        Assert.Equal(WakeupAudioRoute.WakeDetectorOnly, afterReturn.Route);
    }

    [Fact]
    public void ReviewP2_WakeupSessionGate_ReturnToWakeWordDuringOffLockSpeakerEval_PreservesAlignedTimelineOrigin()
    {
        // Arrange (migrated from BugFixRegressionTests)
        WakeupSessionGate? gateRef = null;
        int evalCalls = 0;
        long? postResetFocusStart = null;
        static SpeakerVerificationResult MakeMatch(in SpeakerEvidenceQuery q)
            => new(
                SpeakerVerificationStatus.Match,
                0.95f,
                0.65f,
                q.StreamEpoch,
                q.CandidateStartSample,
                q.CandidateEndSampleExclusive,
                SpeakerVerificationReason.HighConfidenceMatch,
                ObservedWindows: 1,
                MatchedWindows: 1,
                RequiredMatches: 1,
                HighConfidenceMatch: true,
                CandidateId: q.CandidateId,
                MatchedUserId: "alice");

        var speakerSession = new ScriptedSpeakerCandidateSession(query =>
        {
            int call = Interlocked.Increment(ref evalCalls);
            if (call == 1)
                return MakeMatch(in query);
            if (call == 2)
            {
                gateRef!.ReturnToWakeWord();
                return MakeMatch(in query);
            }

            postResetFocusStart = query.FocusStartSample;
            return MakeMatch(in query);
        });

        using var wakeup = new ControllableWakeupService();
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(format: Format16kMono),
            wakeup,
            preRollSamples: 8000,
            idleTimeout: TimeSpan.FromSeconds(30),
            speakerLeadInMs: 0,
            speakerSession: speakerSession,
            logger: NullLogger.Instance);
        gateRef = gate;
        gate.Start();

        static float[] StampedFrame(long startSample)
        {
            var buf = new float[1600];
            Array.Fill(buf, startSample);
            return buf;
        }

        // Act
        _ = gate.OnAudio(MakeHeader(1, 0, 1600), StampedFrame(0));
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, durationMs: 100, startTimeMs: 0));
        WakeupAudioDecision firstWake = gate.OnAudio(MakeHeader(2, 1600, 1600), StampedFrame(1600));
        Assert.NotNull(firstWake.Wakeup);
        Assert.Equal("alice", firstWake.MatchedUserId);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        _ = gate.OnAudio(MakeHeader(3, 3200, 1600), StampedFrame(3200));
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, durationMs: 100, startTimeMs: 0));

        int restartGenBeforeFrame3 = wakeup.StartCount;
        WakeupAudioDecision frame3Decision = gate.OnAudio(MakeHeader(4, 4800, 1600), StampedFrame(4800));
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        Assert.Equal(WakeupAudioRoute.WakeDetectorOnly, frame3Decision.Route);
        Assert.True(wakeup.StartCount > restartGenBeforeFrame3);
        Assert.Empty(wakeup.CurrentGenerationFirstSampleStarts);

        _ = gate.OnAudio(MakeHeader(5, 6400, 1600), StampedFrame(6400));
        Assert.Single(wakeup.CurrentGenerationFirstSampleStarts);
        Assert.Equal(6400f, wakeup.CurrentGenerationFirstSampleStarts[0]);

        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, durationMs: 100, startTimeMs: 0));
        WakeupAudioDecision postResetWake = gate.OnAudio(MakeHeader(6, 8000, 1600), StampedFrame(8000));

        // Assert
        Assert.NotNull(postResetWake.Wakeup);
        Assert.Equal(6400L, postResetFocusStart);
    }

    [Fact]
    public void WakeupSessionGate_SpeakerRejectedAndIdleTimeout_NotifyObserverAndHonorInjectedClock()
    {
        // Arrange
        var clock = new ManualTimeProvider();
        var observer = new RecordingWakeupGateObserver();
        bool allowSpeaker = false;
        var speakerSession = new ScriptedSpeakerCandidateSession(q => allowSpeaker
            ? new SpeakerVerificationResult(
                SpeakerVerificationStatus.Match, 0.92f, 0.65f, q.StreamEpoch, q.CandidateStartSample, q.CandidateEndSampleExclusive,
                SpeakerVerificationReason.MajorityMatch, 1, 1, 1, false, CandidateId: q.CandidateId, MatchedUserId: "bob")
            : new SpeakerVerificationResult(
                SpeakerVerificationStatus.Mismatch, 0.25f, 0.65f, q.StreamEpoch, q.CandidateStartSample, q.CandidateEndSampleExclusive,
                SpeakerVerificationReason.MajorityMismatch, 1, 0, 1, false, CandidateId: q.CandidateId));

        using var wakeup = new ControllableWakeupService();
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono),
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(10),
            speakerLeadInMs: 0,
            speakerSession: speakerSession,
            logger: NullLogger.Instance,
            observer: observer);
        gate.Start();

        float[] audio = new float[1600];
        _ = gate.OnAudio(MakeHeader(1, 0, audio.Length), audio);

        // Act 1: Speaker rejects wakeup -> observer notified, mode stays WaitingForWakeWord.
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        WakeupAudioDecision rejected = gate.OnAudio(MakeHeader(2, 1600, audio.Length), audio);
        Assert.Null(rejected.Wakeup);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        Assert.Single(observer.Rejections);
        Assert.Equal(SpeakerVerificationReason.MajorityMismatch, observer.Rejections[0].Reason);

        // Act 2: Speaker accepts -> enters ContinuousConversation -> activity touch delays timeout -> timeout returns to WaitingForWakeWord.
        allowSpeaker = true;
        _ = gate.OnAudio(MakeHeader(3, 3200, audio.Length), audio);
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        WakeupAudioDecision accepted = gate.OnAudio(MakeHeader(4, 4800, audio.Length), audio);
        Assert.NotNull(accepted.Wakeup);
        Assert.Equal("bob", accepted.MatchedUserId);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        clock.Advance(TimeSpan.FromSeconds(6));
        gate.MarkUserActivity();
        clock.Advance(TimeSpan.FromSeconds(6));
        Assert.False(gate.CheckIdleTimeout().ModeChanged);

        clock.Advance(TimeSpan.FromSeconds(5));
        WakeupTimeoutDecision timedOut = gate.CheckIdleTimeout();
        Assert.True(timedOut.ModeChanged);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, timedOut.OldMode);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, timedOut.NewMode);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData("stranger")]
    public void Bug13_WakeupSessionGate_MatchWithNullOrUnenrolledUser_IsRejectedAndStaysInWaitingForWakeWord(string? invalidUserId)
    {
        var clock = new ManualTimeProvider();
        var observer = new RecordingWakeupGateObserver();
        var speakerSession = new ScriptedSpeakerCandidateSession(
            q => new SpeakerVerificationResult(
                SpeakerVerificationStatus.Match,
                0.95f,
                0.65f,
                q.StreamEpoch,
                q.CandidateStartSample,
                q.CandidateEndSampleExclusive,
                SpeakerVerificationReason.HighConfidenceMatch,
                1,
                1,
                1,
                HighConfidenceMatch: true,
                CandidateId: q.CandidateId,
                MatchedUserId: invalidUserId),
            enrolledUsers: new HashSet<string>(StringComparer.Ordinal) { "owner" });

        using var wakeup = new ControllableWakeupService();
        using var gate = new WakeupSessionGate(
            TestContextFactory.CreateAssistantContext(time: clock, format: Format16kMono),
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(10),
            speakerLeadInMs: 0,
            speakerSession: speakerSession,
            logger: NullLogger.Instance,
            observer: observer);
        gate.Start();

        float[] audio = new float[1600];
        _ = gate.OnAudio(MakeHeader(1, 0, audio.Length), audio);
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        WakeupAudioDecision decision = gate.OnAudio(MakeHeader(2, 1600, audio.Length), audio);

        Assert.Null(decision.Wakeup);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        Assert.Single(observer.Rejections);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, observer.Rejections[0].Status);
    }

    private static int Ms(int milliseconds) => SampleRate * milliseconds / 1000;

    private static ProcessedCaptureHeader MakeHeader(long seq, long startSample, int length, long streamEpoch = 1)
        => new(new CaptureRange(streamEpoch, seq, seq, startSample, startSample + length, seq), SampleRate, 1, DelaySamples: 0, HasDiscontinuity: false);
}
