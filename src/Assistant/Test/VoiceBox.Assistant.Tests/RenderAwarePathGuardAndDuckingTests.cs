using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Estimation;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.State;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Dtd.RenderAware;
using VoiceBox.Dtd.RenderAware.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class RenderAwarePathGuardAndDuckingTests
{
    [Fact]
    public void AcousticPathChangeGuard_DuckAndRestore_DoesNotTriggerGuard()
    {
        var guard = new AcousticPathChangeGuard(guardSamples: 8000);
        Assert.False(guard.ObservePlaybackGain(1.0f, currentSample: 0));
        Assert.False(guard.ObservePlaybackGain(0.15f, currentSample: 320));
        Assert.False(guard.ObservePlaybackGain(1.0f, currentSample: 640));
        Assert.False(guard.ObservePlaybackGain(0.0f, currentSample: 960));
        Assert.False(guard.ObservePlaybackGain(1.0f, currentSample: 1280));
        Assert.Equal(0, guard.ChangeCount);
        Assert.False(guard.IsActiveAt(1280));
    }

    [Fact]
    public void AcousticPathChangeGuard_VolumeIncreaseAbovePreviousPeak_TriggersGuard()
    {
        var guard = new AcousticPathChangeGuard(guardSamples: 8000);
        Assert.False(guard.ObservePlaybackGain(0.25f, currentSample: 0));
        Assert.False(guard.ObservePlaybackGain(0.35f, currentSample: 320));
        Assert.True(guard.ObservePlaybackGain(0.55f, currentSample: 640));
        Assert.Equal(1, guard.ChangeCount);
        Assert.Equal("playback-gain-change", guard.LastReason);
        Assert.True(guard.IsActiveAt(640));

        guard.Reset();
        Assert.False(guard.ObservePlaybackGain(0.0f, currentSample: 0));
        Assert.True(guard.ObservePlaybackGain(0.5f, currentSample: 320));
        Assert.Equal(1, guard.ChangeCount);
    }

    [Fact]
    public void RenderAwareDtdEvidencePolicy_LowSerDoubleTalkWithHighPreAecCorrelation_PreservesNearEndWithoutPathChange()
    {
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var profile = new RuntimeEchoProfileSnapshot(0.90, 600, 600, 0.08, 0.015, 0.20, 0.18f);
        var doubleTalk = new RenderAwareDtdFrameEvidence(true, true, true, 0.88f, 0.84f, 0.14, 0.12, 0.78, 0.95, true, 0.09, 0.64, 0.09);

        RenderAwareDtdEvidenceDecision decision = policy.Evaluate(in doubleTalk, in profile);

        Assert.True(decision.Accepted);
        Assert.True(decision.PreservedNearEnd);
        Assert.False(decision.AcousticPathChange);
        Assert.False(decision.EchoLike);
    }

    [Fact]
    public void RenderAwareDtdEvidencePolicy_UncancelledPostAecEchoBreak_TriggersPathChange()
    {
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var profile = new RuntimeEchoProfileSnapshot(0.90, 600, 600, 0.08, 0.015, 0.20, 0.18f);
        var pathBreak = new RenderAwareDtdFrameEvidence(true, true, true, 0.70f, 0.68f, 0.14, 0.12, 0.72, 0.95, true, 0.09, 0.64, 0.58);

        RenderAwareDtdEvidenceDecision decision = policy.Evaluate(in pathBreak, in profile);

        Assert.True(decision.AcousticPathChange);
        Assert.False(decision.PreservedNearEnd);
    }

    [Fact]
    public void PlaybackDuckingPolicy_RequiresTwoAcceptedFramesForOnset_AndHoldsDuringSpeech()
    {
        var policy = new PlaybackDuckingPolicy();
        var frame1 = CreateFrame(seq: 1, startSample: 0);
        var oneFrameDecision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: 320);

        PlaybackDuckingPolicy.CommandBatch first = policy.Update(in frame1, in oneFrameDecision, false, ownerTurnId: 1, duckGain: 0.15f, releaseMs: 200);
        Assert.True(first.IsEmpty);
        Assert.False(policy.IsDucked);

        var frame2 = CreateFrame(seq: 2, startSample: 320);
        var twoFrameDecision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 640);
        PlaybackDuckingPolicy.CommandBatch second = policy.Update(in frame2, in twoFrameDecision, false, ownerTurnId: 1, duckGain: 0.15f, releaseMs: 200);
        Assert.Equal(PlaybackDuckingPolicy.Kind.Duck, second.Second.Kind);
        Assert.True(policy.IsDucked);

        var frame3 = CreateFrame(seq: 3, startSample: 640);
        var holdDecision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: 960);
        PlaybackDuckingPolicy.CommandBatch third = policy.Update(in frame3, in holdDecision, false, ownerTurnId: 1, duckGain: 0.15f, releaseMs: 200);
        Assert.True(third.IsEmpty);
        Assert.True(policy.IsDucked);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_DuckRestoreDuringDoubleTalk_DoesNotWipeAccumulatedDecision()
    {
        const int hop = 320;
        var options = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning { AcousticPathChangeGuardMs = 500 };
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f);
        using var detector = new RenderAwarePlaybackBargeInDetector(options, dtd, new ManualTimeProvider(), tuning: bargeInTuning);

        var render = new float[hop];
        var near = new float[hop];
        for (int i = 0; i < hop; i++)
        {
            render[i] = 0.12f * MathF.Sin(2f * MathF.PI * 300f * i / 16000f);
            near[i] = 0.25f * MathF.Sin(2f * MathF.PI * 820f * i / 16000f);
        }

        for (int f = 0; f < 16; f++)
        {
            float gain = f is >= 4 and <= 6 ? 0.15f : 1.0f;
            var scaledRender = new float[hop];
            var mic = new float[hop];
            for (int i = 0; i < hop; i++)
            {
                scaledRender[i] = render[i] * gain;
                mic[i] = scaledRender[i] * 0.5f + near[i];
            }

            long ticks = (f + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(f + 1, ticks, 16000, 1, hop, true, scaledRender, mic, mic, near, 1, f * hop, PlaybackGain: gain);
            detector.Push(in frame, new RenderDelayHint(0, ticks, IsStable: true), decisionEnabled: true);
        }

        RenderAwareBargeInSnapshot snapshot = detector.GetSnapshot();
        Assert.Equal(0, snapshot.AcousticPathChangeCount);
        Assert.False(snapshot.AcousticPathChangeGuardActive);
        BargeInDecision decision = detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(BargeInAction.Interrupt, decision.Action);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_ResetDecisionState_SuppressesDelayedPendingDecisionsWhilePreservingLearning()
    {
        const int hop = 320;
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f);
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider());
        float[] mic = Enumerable.Repeat(0.1f, hop).ToArray();
        float[] render = new float[hop];

        for (int i = 0; i < 26; i++)
        {
            var raw = CreateSignalTimeline(i, hop);
            int delayedIndex = i - 12;
            CaptureSignalTimeline post = delayedIndex < 0 ? default : CreateSignalTimeline(delayedIndex, hop);
            var frame = CreateDelayedFrame(i, hop, render, mic, mic, raw, post, gain: 1.0f);
            if (i == 12)
            {
                detector.ResetDecisionState();
                BargeInDecision atReset = detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
                Assert.Equal(0, atReset.FrameCount);
                Assert.Equal(BargeInAction.Continue, atReset.Action);
            }

            detector.Push(in frame, new RenderDelayHint(0, i + 1, IsStable: true), decisionEnabled: i < 12, echoLearningEnabled: false);
        }

        BargeInDecision afterDelayedResolve = detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(0, afterDelayedResolve.FrameCount);
        Assert.Equal(BargeInAction.Continue, afterDelayedResolve.Action);

        using var recoveryDtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f);
        using var recoveryDetector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), recoveryDtd, new ManualTimeProvider());
        for (int i = 0; i < 35; i++)
        {
            var raw = CreateSignalTimeline(i, hop);
            int delayedIndex = i - 12;
            CaptureSignalTimeline post = delayedIndex < 0 ? default : CreateSignalTimeline(delayedIndex, hop);
            var frame = CreateDelayedFrame(i, hop, render, mic, mic, raw, post, gain: 1.0f);
            if (i == 12)
                recoveryDetector.ResetDecisionState();

            recoveryDetector.Push(in frame, new RenderDelayHint(0, i + 1, IsStable: true), decisionEnabled: true, echoLearningEnabled: false);
            if (i == 23)
                Assert.Equal(0, recoveryDetector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f).FrameCount);
        }

        BargeInDecision recoveredDecision = recoveryDetector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(BargeInAction.Interrupt, recoveredDecision.Action);
        Assert.Equal(11, recoveredDecision.FrameCount);
        Assert.Equal(12 * hop, recoveredDecision.StartSample);

        using var echoDtd = new AlternatingEchoSpeechDtd(echoCount: 20);
        using var learningDetector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), echoDtd, new ManualTimeProvider());
        float[] echoRender = Enumerable.Range(0, hop).Select(static k => 0.2f * MathF.Sin(k * 0.065f)).ToArray();
        float[] cancelled = echoRender.Select(static s => 0.1f * s).ToArray();
        for (int i = 0; i < 20; i++)
        {
            var raw = CreateSignalTimeline(i, hop);
            int delayedIndex = i - 6;
            CaptureSignalTimeline post = delayedIndex < 0 ? default : CreateSignalTimeline(delayedIndex, hop);
            var frame = CreateDelayedFrame(i, hop, echoRender, echoRender, cancelled, raw, post, gain: 1.0f);
            if (i == 6)
                learningDetector.ResetDecisionState();

            learningDetector.Push(in frame, new RenderDelayHint(0, i + 1, IsStable: true), decisionEnabled: i < 6, echoLearningEnabled: i < 6);
        }

        Assert.Equal(0, learningDetector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f).FrameCount);
        Assert.True(learningDetector.GetSnapshot().TrustedEchoObservationCount > 0);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_PlaybackGainChange_SuppressesDelayedPreGainPendingDecisions()
    {
        const int hop = 320;
        var options = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning { AcousticPathChangeGuardMs = 400 };
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f);
        using var detector = new RenderAwarePlaybackBargeInDetector(options, dtd, new ManualTimeProvider(), tuning: bargeInTuning);
        float[] mic = Enumerable.Repeat(0.15f, hop).ToArray();
        float[] render = new float[hop];

        for (int i = 0; i < 16; i++)
        {
            var raw = CreateSignalTimeline(i, hop);
            int delayedIndex = i - 6;
            CaptureSignalTimeline post = delayedIndex < 0 ? default : CreateSignalTimeline(delayedIndex, hop);
            float gain = i < 6 ? 0.25f : 1.0f;
            var frame = CreateDelayedFrame(i, hop, render, mic, mic, raw, post, gain);
            detector.Push(in frame, new RenderDelayHint(0, i + 1, IsStable: true), decisionEnabled: i < 6, echoLearningEnabled: false);
        }

        BargeInDecision decision = detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(0, decision.FrameCount);
        Assert.Equal(BargeInAction.Continue, decision.Action);

        using var recoveryDtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f);
        using var recoveryDetector = new RenderAwarePlaybackBargeInDetector(options, recoveryDtd, new ManualTimeProvider(), tuning: bargeInTuning);
        for (int i = 0; i < 48; i++)
        {
            var raw = CreateSignalTimeline(i, hop);
            int delayedIndex = i - 6;
            CaptureSignalTimeline post = delayedIndex < 0 ? default : CreateSignalTimeline(delayedIndex, hop);
            float gain = i < 6 ? 0.25f : 1.0f;
            var frame = CreateDelayedFrame(i, hop, render, mic, mic, raw, post, gain);
            recoveryDetector.Push(in frame, new RenderDelayHint(0, i + 1, IsStable: true), decisionEnabled: true, echoLearningEnabled: false);
            if (i == 11)
                Assert.Equal(0, recoveryDetector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f).FrameCount);
        }

        BargeInDecision postGuardDecision = recoveryDetector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(BargeInAction.Interrupt, postGuardDecision.Action);
        Assert.True(postGuardDecision.StartSample >= 6 * hop);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_DrainResolvedQualities_AlignsDelayedAndMultiHopCallbacksWithZeroAlloc()
    {
        const int hop = 320;
        float[] signal = Enumerable.Range(0, hop).Select(static k => 0.2f * MathF.Sin(k * 0.065f)).ToArray();
        float[] cancelled = signal.Select(static s => 0.1f * s).ToArray();

        // 1. Delayed AEC (40 ms = 2 hops): echo on [0, 640), high-confidence near-end speech on [640, 1920).
        using (var delayedDetector = new RenderAwarePlaybackBargeInDetector(new(), new AlternatingEchoSpeechDtd(echoCount: 2), new ManualTimeProvider()))
        {
            var drained = new List<ResolvedNearEndQuality>();
            var batch = new ResolvedNearEndQuality[16];
            for (int i = 0; i < 8; i++)
            {
                var raw = CreateSignalTimeline(i, hop);
                int delayedIndex = i - 2;
                CaptureSignalTimeline post = delayedIndex < 0 ? default : CreateSignalTimeline(delayedIndex, hop);
                float[] postAudio = delayedIndex < 2 ? cancelled : signal;
                var frame = CreateDelayedFrame(i, hop, signal, signal, postAudio, raw, post, gain: 1.0f);
                delayedDetector.Push(in frame, new RenderDelayHint(0, i + 1, IsStable: true), decisionEnabled: true, echoLearningEnabled: true);

                int count = delayedDetector.DrainResolvedQualities(batch);
                for (int k = 0; k < count; k++)
                    drained.Add(batch[k]);
            }

            Assert.Equal(6, drained.Count);
            Assert.Equal(new ResolvedNearEndQuality(1, 0, 320, 0.05f, false, true), drained[0]);
            Assert.Equal(new ResolvedNearEndQuality(1, 320, 640, 0.05f, false, true), drained[1]);
            Assert.Equal(new ResolvedNearEndQuality(1, 640, 960, 0.99f, true, false), drained[2]);
            Assert.Equal(new ResolvedNearEndQuality(1, 960, 1280, 0.99f, true, false), drained[3]);
            Assert.Equal(new ResolvedNearEndQuality(1, 1280, 1600, 0.99f, true, false), drained[4]);
            Assert.Equal(new ResolvedNearEndQuality(1, 1600, 1920, 0.99f, true, false), drained[5]);
            Assert.Equal(0, delayedDetector.DrainResolvedQualities(batch));
        }

        // 2. Zero-delay multi-hop callback (4 x 20 ms) + qualityObservationEnabled with decision/learning disabled + 0 B steady state.
        using var multiDetector = new RenderAwarePlaybackBargeInDetector(new(), new AlternatingEchoSpeechDtd(echoCount: 1), new ManualTimeProvider());
        var multiRender = new float[hop * 4];
        var multiPost = new float[hop * 4];
        for (int h = 0; h < 4; h++)
        {
            Array.Copy(signal, 0, multiRender, h * hop, hop);
            Array.Copy(h == 0 ? cancelled : signal, 0, multiPost, h * hop, hop);
        }

        var multiRaw = new CaptureSignalTimeline(new CaptureRange(1, 1, 1, 0, hop * 4, 100), 0, hop * 4);
        var multiFrame = new DuplexAudioFrame(
            1,
            100,
            16000,
            1,
            hop * 4,
            true,
            multiRender,
            multiRender,
            multiRender,
            multiPost,
            1,
            0,
            false,
            new DuplexCaptureTimeline(multiRaw, multiRaw, multiRaw));

        var qualityBuf = new ResolvedNearEndQuality[16];
        var req = new DtdFrameRequest(
            PrimaryAecDelay: new RenderDelayHint(0, 100, IsStable: true),
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            QualityObservationEnabled: true,
            IncludeDecision: true,
            DecisionWindow: TimeSpan.FromMilliseconds(360),
            MinDurationMs: 180,
            MinRms: 0.03f,
            IncludeSnapshot: true);
        DtdFrameResult first = multiDetector.ProcessFrame(in multiFrame, in req, qualityBuf);
        Assert.Equal(4, first.ResolvedQualityCount);
        Assert.Equal(new ResolvedNearEndQuality(1, 0, 320, 0.05f, false, true), qualityBuf[0]);
        Assert.Equal(new ResolvedNearEndQuality(1, 320, 640, 0.99f, true, false), qualityBuf[1]);
        Assert.Equal(new ResolvedNearEndQuality(1, 640, 960, 0.99f, true, false), qualityBuf[2]);
        Assert.Equal(new ResolvedNearEndQuality(1, 960, 1280, 0.99f, true, false), qualityBuf[3]);

        var qualityOnlyReq = req with { DecisionEnabled = false, EchoLearningEnabled = false, IncludeDecision = false };
        // Warm up Tiered PGO on the quality-only branch before measuring steady-state thread allocations.
        for (int f = 4; f < 10; f++)
        {
            long start = f * hop;
            long ticks = 100 + f * 20;
            var tl = new CaptureSignalTimeline(new CaptureRange(1, f, f, start, start + hop, ticks), 0, hop);
            var warmFrame = new DuplexAudioFrame(
                f,
                ticks,
                16000,
                1,
                hop,
                true,
                signal,
                signal,
                signal,
                signal,
                1,
                start,
                false,
                new DuplexCaptureTimeline(tl, tl, tl));
            _ = multiDetector.ProcessFrame(in warmFrame, in qualityOnlyReq, qualityBuf);
        }

        int totalResolved = 0;
        long before = GC.GetAllocatedBytesForCurrentThread();
        for (int f = 10; f < 20; f++)
        {
            long start = f * hop;
            long ticks = 100 + f * 20;
            var tl = new CaptureSignalTimeline(new CaptureRange(1, f, f, start, start + hop, ticks), 0, hop);
            var stepFrame = new DuplexAudioFrame(
                f,
                ticks,
                16000,
                1,
                hop,
                true,
                signal,
                signal,
                signal,
                signal,
                1,
                start,
                false,
                new DuplexCaptureTimeline(tl, tl, tl));
            DtdFrameResult step = multiDetector.ProcessFrame(in stepFrame, in qualityOnlyReq, qualityBuf);
            totalResolved += step.ResolvedQualityCount;
        }
        long allocated = GC.GetAllocatedBytesForCurrentThread() - before;
        Assert.Equal(10, totalResolved);
        Assert.Equal(0L, allocated);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_MinDurationMsZeroOrNegative_ThrowsFailFast()
    {
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f);
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider());
        Assert.Equal(TimeSpan.FromMilliseconds(180), new VoiceAssistantBargeInOptions().MinDuration);
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 0, minRms: 0f));
        Assert.Throws<ArgumentOutOfRangeException>(() => detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: -20, minRms: 0f));
        Assert.Equal(240, detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 240, minRms: 0f).RequiredDurationMs);
    }

    [Fact]
    public void NearEndDecisionRules_IsStrongNearEndDecision_ToleratesMinorEchoWhenNearEndDominates()
    {
        var pureNearEnd = CreateDecision(acceptedFrames: 9, acceptedMs: 180, endSample: 2880) with { Action = BargeInAction.Interrupt, EchoLikeFrameCount = 0 };
        var minorEcho = pureNearEnd with { AcceptedFrameCount = 6, EchoLikeFrameCount = 2 };
        var tooManyEcho = pureNearEnd with { AcceptedFrameCount = 9, EchoLikeFrameCount = 3 };
        var weakRatio = pureNearEnd with { AcceptedFrameCount = 4, EchoLikeFrameCount = 2 };

        Assert.True(NearEndDecisionRules.IsStrongNearEndDecision(in pureNearEnd));
        Assert.True(NearEndDecisionRules.IsStrongNearEndDecision(in minorEcho));
        Assert.False(NearEndDecisionRules.IsStrongNearEndDecision(in tooManyEcho));
        Assert.False(NearEndDecisionRules.IsStrongNearEndDecision(in weakRatio));
    }

    [Fact]
    public void PlaybackDuckingPolicy_AllowDuckOnInterrupt_DucksWhenNotYetDuckedAndHoldsOnceDucked()
    {
        var acousticPolicy = new PlaybackDuckingPolicy();
        var speculativePolicy = new PlaybackDuckingPolicy();
        var frame1 = CreateFrame(seq: 1, startSample: 0);
        var interruptDecision = CreateDecision(acceptedFrames: 3, acceptedMs: 60, endSample: 960) with { Action = BargeInAction.Interrupt };

        PlaybackDuckingPolicy.CommandBatch acousticBatch = acousticPolicy.Update(in frame1, in interruptDecision, false, 1, 0.15f, 200);
        Assert.True(acousticBatch.IsEmpty);
        Assert.False(acousticPolicy.IsDucked);

        PlaybackDuckingPolicy.CommandBatch speculativeBatch = speculativePolicy.Update(
            in frame1,
            in interruptDecision,
            false,
            1,
            0.30f,
            200,
            allowDuckOnInterrupt: true);
        Assert.Equal(PlaybackDuckingPolicy.Kind.Duck, speculativeBatch.Second.Kind);
        Assert.Equal(0.30f, speculativeBatch.Second.Gain);
        Assert.True(speculativePolicy.IsDucked);

        var frame2 = CreateFrame(seq: 2, startSample: 320);
        PlaybackDuckingPolicy.CommandBatch holdBatch = speculativePolicy.Update(
            in frame2,
            in interruptDecision,
            false,
            1,
            0.30f,
            200,
            allowDuckOnInterrupt: true);
        Assert.True(holdBatch.IsEmpty);
        Assert.True(speculativePolicy.IsDucked);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_PathChangeGuard_MarksResolvedQualitiesAsEchoMaskedAndNotNearEnd()
    {
        const int hop = 320;
        var options = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning { AcousticPathChangeGuardMs = 400 };
        float[] render = Enumerable.Range(0, hop).Select(static k => 0.2f * MathF.Sin(k * 0.065f)).ToArray();
        float[] cancelled = render.Select(static s => 0.05f * s).ToArray();

        using var altDtd = new AlternatingEchoSpeechDtd(echoCount: 25);
        using var detector = new RenderAwarePlaybackBargeInDetector(options, altDtd, new ManualTimeProvider(), tuning: bargeInTuning);
        var drained = new List<ResolvedNearEndQuality>();
        var batchBuffer = new ResolvedNearEndQuality[16];
        bool sawGuardBatch = false;
        for (int i = 0; i < 34; i++)
        {
            var timeline = CreateSignalTimeline(i, hop);
            float[] postAudio = i < 25 ? cancelled : render;
            var frame = CreateDelayedFrame(i, hop, render, render, postAudio, timeline, timeline, gain: 1.0f);
            DtdProcessBatch pushBatch = detector.Push(
                in frame,
                new RenderDelayHint(0, i + 1, IsStable: true),
                decisionEnabled: true,
                echoLearningEnabled: i < 25);
            if (i >= 26)
                sawGuardBatch |= pushBatch.AcousticPathChangeGuardActive;

            int count = detector.DrainResolvedQualities(batchBuffer);
            for (int k = 0; k < count; k++)
                drained.Add(batchBuffer[k]);
        }

        Assert.True(sawGuardBatch);
        Assert.True(detector.GetSnapshot().AcousticPathChangeGuardActive);
        Assert.Equal(1, detector.GetSnapshot().AcousticPathChangeCount);

        List<ResolvedNearEndQuality> guardedQualities = drained.Where(static q => q.NearEndProbability > 0.9f).ToList();
        Assert.NotEmpty(guardedQualities);
        foreach (ResolvedNearEndQuality quality in guardedQualities)
        {
            Assert.False(quality.IsNearEndSpeech);
            Assert.True(quality.IsEchoLike);
        }
    }

    [Fact]
    public void Bug07_RenderAwareDetector_PostAecOnlyDiscontinuity_RecoversLocallyWithoutThrowingOrFaulting()
    {
        // BUG-07 flipped green: post-AEC-only timeline jump recovers locally without throwing or marking detector faulted.
        const int hop = 320;
        using var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.92f) { SkipFirstFrame = false };
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider());
        float[] frameAudio = Enumerable.Range(0, hop).Select(static i => 0.2f * MathF.Sin(2f * MathF.PI * 440f * i / 16000f)).ToArray();
        float[] renderAudio = Enumerable.Range(0, hop).Select(static i => 0.1f * MathF.Sin(2f * MathF.PI * 220f * i / 16000f)).ToArray();

        // Frame 1: aligned [0, 320).
        var range1 = new CaptureRange(1, 1, 1, 0, hop, 1000);
        var tl1 = CaptureSignalTimeline.FromWholeBuffer(in range1, hop);
        var frame1 = new DuplexAudioFrame(
            1, 1000, 16000, 1, hop, true, renderAudio, frameAudio, frameAudio, frameAudio, 1, 0, false, new DuplexCaptureTimeline(tl1, tl1, tl1));
        _ = detector.Push(in frame1, new RenderDelayHint(0, 1000, IsStable: true), decisionEnabled: true, echoLearningEnabled: true);

        // Frame 2: pre-AEC & render continuous [320, 640), ONLY post-AEC jumps to [960, 1280).
        var range2 = new CaptureRange(1, 2, 2, hop, hop * 2, 2000);
        var jumpedAfterAec = new CaptureRange(1, 2, 2, hop * 3, hop * 4, 2000);
        var tl2 = CaptureSignalTimeline.FromWholeBuffer(in range2, hop);
        var tlJumped = CaptureSignalTimeline.FromWholeBuffer(in jumpedAfterAec, hop);
        var frame2 = new DuplexAudioFrame(
            2, 2000, 16000, 1, hop, true, renderAudio, frameAudio, frameAudio, frameAudio, 1, hop, false, new DuplexCaptureTimeline(tl2, tl2, tlJumped));
        Exception? pushEx = Record.Exception(() =>
            detector.Push(in frame2, new RenderDelayHint(0, 2000, IsStable: true), decisionEnabled: true, echoLearningEnabled: true));

        // Frame 3: subsequent contiguous post-AEC [1280, 1600) continues smoothly without throwing or faulting.
        var range3 = new CaptureRange(1, 3, 3, hop * 2, hop * 3, 3000);
        var afterAec3 = new CaptureRange(1, 3, 3, hop * 4, hop * 5, 3000);
        var tl3 = CaptureSignalTimeline.FromWholeBuffer(in range3, hop);
        var tlPost3 = CaptureSignalTimeline.FromWholeBuffer(in afterAec3, hop);
        var frame3 = new DuplexAudioFrame(
            3, 3000, 16000, 1, hop, true, renderAudio, frameAudio, frameAudio, frameAudio, 1, hop * 2, false, new DuplexCaptureTimeline(tl3, tl3, tlPost3));
        DtdProcessBatch batch3 = detector.Push(in frame3, new RenderDelayHint(0, 3000, IsStable: true), decisionEnabled: true, echoLearningEnabled: true);

        // Assert
        Assert.Null(pushEx);
        RenderAwareBargeInSnapshot snap = detector.GetSnapshot();
        Assert.False(snap.IsFaulted);
        Assert.Equal(1L, snap.PostAecDiscontinuityRecoveryCount);
        Assert.True(batch3.HasObservation);
        Assert.True(snap.ObservationCount >= 3);
    }

    [Fact]
    public void Bug07_PersistentPostAecEpochMismatch_SuppressesRepeatedRecoverySpamAndRecoversOnceRealigned()
    {
        // Arrange: Post-AEC stream carries persistent mismatched epoch=99 while primary stream uses epoch=1.
        const int hop = 320;
        using var dtd = new DeterministicDtdService(nearEnd: false, probability: 0.1f) { SkipFirstFrame = false };
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider());
        float[] mic = Enumerable.Repeat(0.2f, hop).ToArray();
        float[] render = Enumerable.Repeat(0.1f, hop).ToArray();

        // Act: Push 5 frames with persistent post-AEC epoch mismatch, then 1 frame with realigned epoch=1.
        for (int i = 0; i < 5; i++)
        {
            var rMain = new CaptureRange(1, i + 1, i + 1, i * hop, (i + 1) * hop, (i + 1) * 1000L);
            var rBadPost = new CaptureRange(99, i + 1, i + 1, i * hop, (i + 1) * hop, (i + 1) * 1000L);
            var tlMain = CaptureSignalTimeline.FromWholeBuffer(in rMain, hop);
            var tlBad = CaptureSignalTimeline.FromWholeBuffer(in rBadPost, hop);
            var frame = new DuplexAudioFrame(
                i + 1, (i + 1) * 1000L, 16000, 1, hop, true, render, mic, mic, mic, 1, i * hop, false, new DuplexCaptureTimeline(tlMain, tlMain, tlBad));
            _ = detector.Push(in frame, new RenderDelayHint(0, (i + 1) * 1000L, IsStable: true), decisionEnabled: true);
        }

        RenderAwareBargeInSnapshot duringMismatch = detector.GetSnapshot();

        var rAligned = new CaptureRange(1, 6, 6, 5 * hop, 6 * hop, 6000L);
        var tlAligned = CaptureSignalTimeline.FromWholeBuffer(in rAligned, hop);
        var alignedFrame = new DuplexAudioFrame(
            6, 6000L, 16000, 1, hop, true, render, mic, mic, mic, 1, 5 * hop, false, new DuplexCaptureTimeline(tlAligned, tlAligned, tlAligned));
        _ = detector.Push(in alignedFrame, new RenderDelayHint(0, 6000L, IsStable: true), decisionEnabled: true);

        // Push one more genuine jump after realignment to prove suppression re-armed cleanly (recovery count 1 -> 2).
        var rMain7 = new CaptureRange(1, 7, 7, 6 * hop, 7 * hop, 7000L);
        var rPostJump7 = new CaptureRange(1, 7, 7, 9 * hop, 10 * hop, 7000L);
        var tlMain7 = CaptureSignalTimeline.FromWholeBuffer(in rMain7, hop);
        var tlPostJump7 = CaptureSignalTimeline.FromWholeBuffer(in rPostJump7, hop);
        var jumpFrame7 = new DuplexAudioFrame(
            7, 7000L, 16000, 1, hop, true, render, mic, mic, mic, 1, 6 * hop, false, new DuplexCaptureTimeline(tlMain7, tlMain7, tlPostJump7));
        _ = detector.Push(in jumpFrame7, new RenderDelayHint(0, 7000L, IsStable: true), decisionEnabled: true);

        // Assert: Recovery counted strictly ONCE during persistent mismatch, re-arms after realignment (count == 2), never faults.
        Assert.False(duringMismatch.IsFaulted);
        Assert.Equal(1L, duringMismatch.PostAecDiscontinuityRecoveryCount);
        Assert.False(detector.GetSnapshot().IsFaulted);
        Assert.Equal(2L, detector.GetSnapshot().PostAecDiscontinuityRecoveryCount);
    }

    [Fact]
    public void DetectorProcessFrameValidation_FailedBindAndDisposalIsolation_FailCleanlyWithoutCorruptionOrLeaks()
    {
        // Arrange 1: ProcessFrame with invalid MinDurationMs must fail BEFORE mutating observation count.
        const int hop = 320;
        var dtd = new DeterministicDtdService(nearEnd: true, probability: 0.9f, supportsSpeakerConditioning: true)
        {
            SkipFirstFrame = false,
            NextTargetProbability = 0.99f,
        };
        var primaryDelay = new NullPrimaryDelayEstimator { ThrowOnDispose = true };
        var delayEstimator = new CompositeRenderDelayEstimator(primaryDelay, maxDelayMs: 800);
        var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd, new ManualTimeProvider(), delayEstimator);
        float[] samples = Enumerable.Repeat(0.2f, hop).ToArray();
        var frame = new DuplexAudioFrame(1, 1000, 16000, 1, hop, true, samples, samples, samples, samples, 1, 0);
        var invalidReq = new DtdFrameRequest(
            PrimaryAecDelay: null,
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            QualityObservationEnabled: false,
            IncludeDecision: true,
            DecisionWindow: TimeSpan.FromMilliseconds(360),
            MinDurationMs: 0,
            MinRms: 0.03f,
            IncludeSnapshot: false);

        Assert.Throws<ArgumentOutOfRangeException>(() => detector.ProcessFrame(in frame, in invalidReq));
        Assert.Equal(0L, detector.GetSnapshot().ObservationCount);

        // Act & Assert 2: ApplySpeakerConditioning clears prior target/conditioning & decision state even if SetSpeakerEmbedding throws.
        detector.ApplySpeakerConditioning([0.5f, 0.5f]);
        _ = detector.Push(in frame, new RenderDelayHint(0, 1000, IsStable: true), decisionEnabled: true);
        Assert.True(detector.GetSnapshot().SpeakerConditioningActive);
        Assert.True(detector.GetSnapshot().LatestTargetNearEndSpeech);

        dtd.ThrowOnSetSpeakerEmbedding = true;
        Assert.Throws<ArgumentException>(() => detector.ApplySpeakerConditioning([0.1f]));
        RenderAwareBargeInSnapshot afterFailedBind = detector.GetSnapshot();
        Assert.False(afterFailedBind.SpeakerConditioningActive);
        Assert.Equal(0f, afterFailedBind.LatestTargetProbability);
        Assert.False(afterFailedBind.LatestTargetNearEndSpeech);
        Assert.Equal(0, detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), 40, 0.03f).FrameCount);

        // Act & Assert 3: Throwing delayEstimator.Dispose must NOT leak _dtd.Dispose().
        detector.Dispose();
        Assert.True(primaryDelay.IsDisposed);
        Assert.True(dtd.IsDisposed);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetectorFactory_CreateFailureCleanupAndNullGuards_NeverLeakPrimaryDelayEstimator()
    {
        // Arrange & Act 1: Happy-path factory create + dispose disposes primary delay estimator.
        var delayFactory = new FakeAcousticPathDelayEstimatorFactory();
        var options = new VoiceAssistantBargeInOptions();
        var okFactory = new RenderAwarePlaybackBargeInDetectorFactory(options, delayFactory, new ManualTimeProvider(), enableSpeakerConditioning: true);
        using (IPlaybackBargeInDetector created = okFactory.Create())
        {
            Assert.True(created.SupportsSpeakerConditioning);
            Assert.Single(delayFactory.Created);
            Assert.False(delayFactory.Created[0].IsDisposed);
        }
        Assert.True(delayFactory.Created[0].IsDisposed);

        // Act & Assert 2: Invalid MaxTrackedDelayMs throws in CompositeRenderDelayEstimator and MUST dispose primary estimator.
        var badTuning = new BargeInTuning { RenderAlignment = new RenderAlignmentTuning { MaxTrackedDelayMs = 9999 } };
        var badFactory = new RenderAwarePlaybackBargeInDetectorFactory(options, delayFactory, new ManualTimeProvider(), tuning: badTuning);
        Assert.Throws<ArgumentOutOfRangeException>(() => badFactory.Create());
        Assert.Equal(2, delayFactory.Created.Count);
        Assert.True(delayFactory.Created[1].IsDisposed);

        // Act & Assert 3: Null return from delay factory throws InvalidOperationException; direct detector ctor validates range.
        delayFactory.ReturnNull = true;
        Assert.Throws<InvalidOperationException>(() => okFactory.Create());
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new RenderAwarePlaybackBargeInDetector(options, new DeterministicDtdService(), new ManualTimeProvider(), tuning: badTuning));

        // Act & Assert 4: Constructor null guards.
        Assert.Throws<ArgumentNullException>(() => new RenderAwarePlaybackBargeInDetectorFactory(null!, delayFactory, new ManualTimeProvider()));
        Assert.Throws<ArgumentNullException>(() => new RenderAwarePlaybackBargeInDetectorFactory(options, null!, new ManualTimeProvider()));
        Assert.Throws<ArgumentNullException>(() => new RenderAwarePlaybackBargeInDetectorFactory(options, delayFactory, null!));
    }

    [Fact]
    public void DetectorWithRealLinearAec_ProcessFrameAndStepByStep_AreBitIdenticalAndZeroSteadyAlloc()
    {
        // Migrated from PlaybackSpeakerConditionedBargeInTests + verifies single-lock ProcessFrame parity & atomic speaker conditioning.
        const int hop = 320;
        var dtdA = new DeterministicDtdService(nearEnd: false, probability: 0.05f, supportsSpeakerConditioning: true) { NextTargetProbability = 0.02f };
        var dtdB = new DeterministicDtdService(nearEnd: false, probability: 0.05f, supportsSpeakerConditioning: true) { NextTargetProbability = 0.02f };
        var tuning = new BargeInTuning { EnableLinearAecFrontend = true, EnableLinearAecForSpeakerVerification = true };
        using var detBatch = new RenderAwarePlaybackBargeInDetector(
            new VoiceAssistantBargeInOptions(),
            dtdA,
            new ManualTimeProvider(),
            enableLinearAecForSpeaker: true,
            tuning: tuning);
        using var detStep = new RenderAwarePlaybackBargeInDetector(
            new VoiceAssistantBargeInOptions(),
            dtdB,
            new ManualTimeProvider(),
            enableLinearAecForSpeaker: true,
            tuning: tuning);

        float[] embedding = Enumerable.Repeat(0.0625f, 256).ToArray();
        detBatch.ApplySpeakerConditioning(embedding);
        Assert.Equal(["reset", "set"], dtdA.SpeakerCalls);
        detStep.ApplySpeakerConditioning(embedding);

        float[] renderStream = GenerateLcg(hop * 90, 777UL, 0.25f);
        var micStream = new float[renderStream.Length];
        for (int i = 48; i < micStream.Length; i++)
            micStream[i] = 0.55f * renderStream[i - 48];

        var batchQuality = new ResolvedNearEndQuality[8];
        var stepQuality = new ResolvedNearEndQuality[8];
        var batchLinearSamples = new float[hop * 4];
        var batchLinearMeta = new LinearAecHopMetadata[4];
        var stepLinearHop = new float[hop];
        int convergedCount = 0;

        for (int h = 0; h < 60; h++)
        {
            long ticks = (h + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                h + 1,
                ticks,
                16000,
                1,
                hop,
                true,
                renderStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                1,
                h * hop);
            var hint = new RenderDelayHint(3, ticks, IsStable: true);
            var req = new DtdFrameRequest(hint, true, true, true, true, TimeSpan.FromMilliseconds(360), 180, 0.03f, true);

            DtdFrameResult res = detBatch.ProcessFrame(in frame, in req, batchQuality, batchLinearSamples, batchLinearMeta);
            DtdProcessBatch stepPush = detStep.Push(in frame, hint, decisionEnabled: true, echoLearningEnabled: true, qualityObservationEnabled: true);
            BargeInDecision stepDec = detStep.GetRecentDecision(TimeSpan.FromMilliseconds(360), 180, 0.03f);
            RenderAwareBargeInSnapshot stepSnap = detStep.GetSnapshot();
            int stepQ = detStep.DrainResolvedQualities(stepQuality);

            Assert.Equal(stepPush, res.Batch);
            Assert.Equal(stepDec, res.Decision);
            Assert.Equal(stepSnap, res.Snapshot);
            Assert.Equal(stepQ, res.ResolvedQualityCount);

            int stepLin = 0;
            while (detStep.TryDequeueLinearAecHop(stepLinearHop, out long ep, out long st, out long en, out bool conv))
            {
                Assert.Equal(new LinearAecHopMetadata(ep, st, en, conv), batchLinearMeta[stepLin]);
                Assert.Equal(stepLinearHop, batchLinearSamples.AsSpan(stepLin * hop, hop).ToArray());
                if (conv)
                    convergedCount++;
                stepLin++;
            }
            Assert.Equal(stepLin, res.LinearAecHopCount);
        }

        Assert.True(detBatch.GetSnapshot().LinearAecMainActive);
        Assert.True(convergedCount > 0);
        Assert.True(dtdA.PostAecActiveCallCount > 0);

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int h = 60; h < 85; h++)
        {
            long ticks = (h + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                h + 1,
                ticks,
                16000,
                1,
                hop,
                true,
                renderStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                micStream.AsMemory(h * hop, hop),
                1,
                h * hop);
            var req = new DtdFrameRequest(
                new RenderDelayHint(3, ticks, IsStable: true),
                true,
                true,
                true,
                true,
                TimeSpan.FromMilliseconds(360),
                180,
                0.03f,
                true);
            _ = detBatch.ProcessFrame(in frame, in req, batchQuality, batchLinearSamples, batchLinearMeta);
        }
        Assert.Equal(0L, GC.GetAllocatedBytesForCurrentThread() - allocBefore);

        detBatch.ClearSpeakerConditioning();
        Assert.Equal(["reset", "set", "clear", "reset"], dtdA.SpeakerCalls);
        Assert.False(detBatch.GetSnapshot().SpeakerConditioningActive);
    }

    private static DuplexAudioFrame CreateFrame(long seq, long startSample)
    {
        var silence = new float[320];
        return new DuplexAudioFrame(
            seq, seq * TimeSpan.TicksPerMillisecond * 20, 16000, 1, 320, true, silence, silence, silence, silence, 1, startSample, PlaybackGain: 1.0f);
    }

    private static BargeInDecision CreateDecision(int acceptedFrames, double acceptedMs, long endSample)
        => new(
            BargeInAction.Continue,
            acceptedFrames,
            acceptedFrames,
            0,
            0,
            acceptedMs,
            acceptedMs,
            180,
            acceptedMs,
            acceptedMs,
            0.1,
            0.03,
            0.03,
            0.03,
            "insufficient-score-duration",
            1,
            0,
            endSample,
            false,
            true);

    private static CaptureSignalTimeline CreateSignalTimeline(int index, int hop)
        => new(new CaptureRange(1, index, index, index * hop, (index + 1) * hop, index + 1), 0, hop);

    private static DuplexAudioFrame CreateDelayedFrame(
        int index,
        int hop,
        float[] render,
        float[] mic,
        float[] postAudio,
        in CaptureSignalTimeline raw,
        in CaptureSignalTimeline post,
        float gain)
        => new(
            index,
            index + 1,
            16000,
            1,
            (uint)hop,
            true,
            render,
            mic,
            mic,
            postAudio,
            1,
            index * hop,
            false,
            new DuplexCaptureTimeline(raw, raw, post),
            PlaybackGain: gain);

    private static float[] GenerateLcg(int length, ulong seed, float scale)
    {
        var result = new float[length];
        ulong state = seed;
        for (int i = 0; i < length; i++)
        {
            unchecked { state = state * 6364136223846793005UL + 1442695040888963407UL; }
            double u = (state >> 40) / (double)(1UL << 24);
            result[i] = (float)((u * 2.0 - 1.0) * scale);
        }
        return result;
    }

    private sealed class AlternatingEchoSpeechDtd(int echoCount) : IRenderAwareDtdService
    {
        private long _frameIndex;
        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
        {
            bool isEcho = _frameIndex < echoCount;
            float prob = isEcho ? 0.05f : 0.99f;
            long idx = _frameIndex++;
            return new RenderAwareDtdObservation(prob, prob, !isEcho, idx, TimeSpan.FromMilliseconds(idx * 20), TimeSpan.FromMilliseconds(20));
        }

        public void Reset() => _frameIndex = 0;
        public void Dispose() { }
    }
}
