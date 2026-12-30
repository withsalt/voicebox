using Microsoft.Extensions.Logging.Abstractions;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Diagnostics.Metrics;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.State;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Pipelines;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.DTD.RenderAware;
using VoiceBox.DTD.RenderAware.Models;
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
        // Small step (< 6 dB) does not fire yet, and does not advance the peak reference.
        Assert.False(guard.ObservePlaybackGain(0.35f, currentSample: 320));
        // Crossing >= 6 dB above the 0.25 reference triggers the guard.
        Assert.True(guard.ObservePlaybackGain(0.55f, currentSample: 640));
        Assert.Equal(1, guard.ChangeCount);
        Assert.Equal("playback-gain-change", guard.LastReason);
        Assert.True(guard.IsActiveAt(640));

        // After reset, unmuting from silence also triggers the guard.
        guard.Reset();
        Assert.False(guard.ObservePlaybackGain(0.0f, currentSample: 0));
        Assert.True(guard.ObservePlaybackGain(0.5f, currentSample: 320));
        Assert.Equal(1, guard.ChangeCount);
    }

    [Fact]
    public void RenderAwareDtdEvidencePolicy_LowSerDoubleTalkWithHighPreAecCorrelation_PreservesNearEndWithoutPathChange()
    {
        var policy = new RenderAwareDtdEvidencePolicy(decisionThreshold: 0.55f);
        var profile = new RuntimeEchoProfileSnapshot(
            Reliability: 0.90,
            TrustedEchoDurationMs: 600,
            RelevantEchoDurationMs: 600,
            PredictedCaptureRms: 0.08,
            PredictedPostAecRms: 0.015,
            PredictedResidualRatio: 0.20,
            PureEchoSmoothedProbabilityUpper: 0.18f);

        // During low/mid-SER double-talk, raw mic correlation with render stays high (0.78),
        // while AEC3 continues cancelling the linear echo so post-AEC correlation stays low (0.09).
        var doubleTalk = new RenderAwareDtdFrameEvidence(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: true,
            Probability: 0.88f,
            SmoothedProbability: 0.84f,
            CaptureRms: 0.14,
            RenderRms: 0.12,
            RenderCorrelation: 0.78,
            AlignmentConfidence: 0.95,
            HasPostAecEvidence: true,
            PostAecRms: 0.09,
            PostAecResidualRatio: 0.64,
            PostAecRenderCorrelation: 0.09);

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
        var profile = new RuntimeEchoProfileSnapshot(
            Reliability: 0.90,
            TrustedEchoDurationMs: 600,
            RelevantEchoDurationMs: 600,
            PredictedCaptureRms: 0.08,
            PredictedPostAecRms: 0.015,
            PredictedResidualRatio: 0.20,
            PureEchoSmoothedProbabilityUpper: 0.18f);

        var pathBreak = new RenderAwareDtdFrameEvidence(
            DecisionEnabled: true,
            EchoLearningEnabled: true,
            IsNearEndSpeech: true,
            Probability: 0.70f,
            SmoothedProbability: 0.68f,
            CaptureRms: 0.14,
            RenderRms: 0.12,
            RenderCorrelation: 0.72,
            AlignmentConfidence: 0.95,
            HasPostAecEvidence: true,
            PostAecRms: 0.09,
            PostAecResidualRatio: 0.64,
            PostAecRenderCorrelation: 0.58);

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

        PlaybackDuckingPolicy.CommandBatch first = policy.Update(in frame1, in oneFrameDecision, confirmationPending: false, ownerTurnId: 1, duckGain: 0.15f, releaseMs: 200);
        Assert.True(first.IsEmpty);
        Assert.False(policy.IsDucked);

        var frame2 = CreateFrame(seq: 2, startSample: 320);
        var twoFrameDecision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 640);
        PlaybackDuckingPolicy.CommandBatch second = policy.Update(in frame2, in twoFrameDecision, confirmationPending: false, ownerTurnId: 1, duckGain: 0.15f, releaseMs: 200);
        Assert.Equal(PlaybackDuckingPolicy.Kind.Duck, second.Second.Kind);
        Assert.True(policy.IsDucked);

        // Once ducked, a single accepted frame continues holding the duck cleanly.
        var frame3 = CreateFrame(seq: 3, startSample: 640);
        var holdDecision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: 960);
        PlaybackDuckingPolicy.CommandBatch third = policy.Update(in frame3, in holdDecision, confirmationPending: false, ownerTurnId: 1, duckGain: 0.15f, releaseMs: 200);
        Assert.True(third.IsEmpty);
        Assert.True(policy.IsDucked);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_DuckRestoreDuringDoubleTalk_DoesNotWipeAccumulatedDecision()
    {
        const int hop = 320;
        var options = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning { AcousticPathChangeGuardMs = 500 };
        using var dtd = new StubNearEndDtd();
        using var detector = new RenderAwarePlaybackBargeInDetector(options, dtd, tuning: bargeInTuning);

        var render = new float[hop];
        var near = new float[hop];
        for (int i = 0; i < hop; i++)
        {
            render[i] = 0.12f * MathF.Sin(2f * MathF.PI * 300f * i / 16000f);
            near[i] = 0.25f * MathF.Sin(2f * MathF.PI * 820f * i / 16000f);
        }

        // Start playback at 1.0, duck briefly to 0.15, then restore to 1.0 while near-end speech continues.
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
            var frame = new DuplexAudioFrame(
                SequenceNumber: f + 1,
                TimestampTicks: ticks,
                SampleRate: 16000,
                Channels: 1,
                FrameCount: hop,
                CaptureProcessed: true,
                RenderReference: scaledRender,
                CaptureRaw: mic,
                CaptureBeforeAec: mic,
                CaptureAfterAec: near,
                StreamEpoch: 1,
                StartSample: f * hop,
                PlaybackGain: gain);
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
        using var dtd = new StubNearEndDtd();
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd);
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

        // Verify post-reset enabled observations still accumulate without any pre-reset pending observations ([0, 3840)) leaking in.
        // At 16 kHz mono with zero holdback, frames 0..11 enqueue all 12 pre-reset observations covering [0, 3840);
        // Push(i=12) after ResetDecisionState() completes the first post-reset observation [3840, 4160).
        using var recoveryDtd = new StubNearEndDtd();
        using var recoveryDetector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), recoveryDtd);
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
            {
                // All 12 pre-reset pending observations ([0, 3840)) have resolved by i=23; none may enter _decisions.
                BargeInDecision midDecision = recoveryDetector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
                Assert.Equal(0, midDecision.FrameCount);
            }
        }

        // By i=34, exactly 11 post-reset observations ([3840, 7360) = 220 ms < 360 ms window) have resolved.
        BargeInDecision recoveredDecision = recoveryDetector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(BargeInAction.Interrupt, recoveredDecision.Action);
        Assert.Equal(11, recoveredDecision.FrameCount);
        Assert.Equal(12 * hop, recoveredDecision.StartSample);

        // Verify delayed pre-reset echo frames still feed echo learning after ResetDecisionState while staying out of _decisions.
        using var echoDtd = new AlternatingEchoSpeechDtd(echoCount: 20);
        using var learningDetector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), echoDtd);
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
        using var dtd = new StubNearEndDtd();
        using var detector = new RenderAwarePlaybackBargeInDetector(options, dtd, tuning: bargeInTuning);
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

        // Verify post-guard enabled frames still recover cleanly after the 400 ms path-change guard without leaking pre-gain (< 6*hop) frames.
        using var recoveryDtd = new StubNearEndDtd();
        using var recoveryDetector = new RenderAwarePlaybackBargeInDetector(options, recoveryDtd, tuning: bargeInTuning);
        for (int i = 0; i < 48; i++)
        {
            var raw = CreateSignalTimeline(i, hop);
            int delayedIndex = i - 6;
            CaptureSignalTimeline post = delayedIndex < 0 ? default : CreateSignalTimeline(delayedIndex, hop);
            float gain = i < 6 ? 0.25f : 1.0f;
            var frame = CreateDelayedFrame(i, hop, render, mic, mic, raw, post, gain);
            recoveryDetector.Push(in frame, new RenderDelayHint(0, i + 1, IsStable: true), decisionEnabled: true, echoLearningEnabled: false);
            if (i == 11)
            {
                // Pre-gain pending frames (0..4) resolved by i=11 and must never enter _decisions.
                Assert.Equal(0, recoveryDetector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f).FrameCount);
            }
        }

        BargeInDecision postGuardDecision = recoveryDetector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 180, minRms: 0.03f);
        Assert.Equal(BargeInAction.Interrupt, postGuardDecision.Action);
        Assert.True(postGuardDecision.StartSample >= 6 * hop);
    }

    [Fact]
    public async Task RenderAwarePlaybackBargeInDetector_DrainResolvedQualities_AlignsEchoVerdictAcrossDelayedZeroDelayAndMultiHopCallbacks()
    {
        const int hop = 320;
        float[] signal = Enumerable.Range(0, hop).Select(static k => 0.2f * MathF.Sin(k * 0.065f)).ToArray();
        float[] cancelled = signal.Select(static s => 0.1f * s).ToArray();

        // 1. Delayed AEC (40 ms = 2 hops): echo on [0, 640), high-confidence near-end speech on [640, 2240).
        using (var delayedDetector = new RenderAwarePlaybackBargeInDetector(new(), new AlternatingEchoSpeechDtd(echoCount: 2)))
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

            // 6 hops resolved (0..5) with zero holdback; frames 0..1 are echo, frames 2..5 are near-end speech with no echo mis-tag.
            Assert.Equal(6, drained.Count);
            Assert.Equal(new ResolvedNearEndQuality(1, 0, 320, 0.05f, false, true), drained[0]);
            Assert.Equal(new ResolvedNearEndQuality(1, 320, 640, 0.05f, false, true), drained[1]);
            Assert.Equal(new ResolvedNearEndQuality(1, 640, 960, 0.99f, true, false), drained[2]);
            Assert.Equal(new ResolvedNearEndQuality(1, 960, 1280, 0.99f, true, false), drained[3]);
            Assert.Equal(new ResolvedNearEndQuality(1, 1280, 1600, 0.99f, true, false), drained[4]);
            Assert.Equal(new ResolvedNearEndQuality(1, 1600, 1920, 0.99f, true, false), drained[5]);
            Assert.Equal(0, delayedDetector.DrainResolvedQualities(batch));
        }

        // 2. Zero-delay multi-hop callback (4 x 20 ms -> 4 complete hops in one Push) through RenderReferencePipeline -> ISpeakerVerifier.
        using var multiDetector = new RenderAwarePlaybackBargeInDetector(new(), new AlternatingEchoSpeechDtd(echoCount: 1));
        var recordingSpeaker = new RecordingSpeakerVerifier();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService
        {
            AutoCompletePlayback = false,
        };
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        var options = new VoiceAssistantOptions
        {
            MinSentenceChars = 1,
            PlaybackPreRoll = TimeSpan.Zero,
            PlaybackTailBuffer = TimeSpan.Zero,
            BargeIn = new VoiceAssistantBargeInOptions
            {
                MinDuration = TimeSpan.Zero,
                StartupGuard = TimeSpan.Zero,
            },
        };
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using var mailbox = new ControlMailbox();
        using var slots = new TurnSlots();
        var snapshots = new TurnStateStore();
        await using var events = new AssistantEventPublisher(this, snapshots, NullLogger.Instance, startWorker: false);
        var startupGuard = new PlaybackStartupGuard();
        using var playback = new SpeechPlaybackCoordinator(new FakeTtsService(), frontend.Output, startupGuard, NullLogger.Instance, options, 16000, 1);
        using var playbackCts = new CancellationTokenSource();
        Task playbackWorker = playback.Start(playbackCts.Token);
        var track = new AudioTrack(16000 * 35);
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(track, 180, 0.03f, 16000, 1),
            new BargeInConfirmationSettings(180, 0.03f),
            null,
            snapshots);
        var conversationView = new ActiveNearEndConversationView(snapshots, candidates);
        var recognition = new RecognitionPipeline(new FakeAsrService(), mailbox, track, NullLogger.Instance, slots, tasks, events);
        var nearEnd = NearEndCoordinator.Create(
            options.BargeIn,
            track,
            conversationView,
            multiDetector,
            audioFormat,
            mailbox,
            recognition,
            playback,
            lifecycle,
            NullLogger.Instance);
        var faults = new BargeInDataPlaneController(multiDetector, mailbox, lifecycle);
        var metricsSource = new FixedDelayMetricsSource();
        var aecMetrics = new AecMetricsSampler(metricsSource, NullLogger.Instance);
        var pipeline = new RenderReferencePipeline(
            multiDetector,
            aecMetrics,
            startupGuard,
            conversationView,
            nearEnd,
            benchmarkProbe: null,
            NullLogger.Instance,
            lifecycle,
            playback,
            faults,
            recordingSpeaker);

        // Simulate active playback + Speaking state so decisionEnabled=true, then push one 80 ms (4-hop) callback.
        snapshots.Publish(TurnState.Initial with
        {
            ConversationState = AssistantState.Speaking,
            TurnId = 1,
        });
        var playbackStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle playbackResult = await playback.EnqueueAsync(ownerTurnId: 1, EmitOneSentenceThenHoldAsync(playbackStarted), CancellationToken.None);
        await playbackStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(SpinWait.SpinUntil(() => playback.IsPlaybackActive, TimeSpan.FromSeconds(5)));

        var multiRender = new float[hop * 4];
        var multiPost = new float[hop * 4];
        for (int h = 0; h < 4; h++)
        {
            Array.Copy(signal, 0, multiRender, h * hop, hop);
            Array.Copy(h == 0 ? cancelled : signal, 0, multiPost, h * hop, hop);
        }

        // At 16 kHz mono with zero holdback, 4 x 20 ms = 1280 samples yields all 4 complete hops in one Push.
        long baseTicks = TimeProvider.System.GetTimestamp();
        metricsSource.TimestampTicks = baseTicks;
        var multiRaw = new CaptureSignalTimeline(new CaptureRange(1, 1, 1, 0, hop * 4, baseTicks), 0, hop * 4);
        var multiFrame = new DuplexAudioFrame(
            1,
            baseTicks,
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
        pipeline.OnRenderReference(in multiFrame);

        Assert.Equal(4, recordingSpeaker.Observed.Count);
        Assert.Equal(new SpeakerNearEndFrameQuality(1, 0, 320, 0.05f, false, true), recordingSpeaker.Observed[0]);
        Assert.Equal(new SpeakerNearEndFrameQuality(1, 320, 640, 0.99f, true, false), recordingSpeaker.Observed[1]);
        Assert.Equal(new SpeakerNearEndFrameQuality(1, 640, 960, 0.99f, true, false), recordingSpeaker.Observed[2]);
        Assert.Equal(new SpeakerNearEndFrameQuality(1, 960, 1280, 0.99f, true, false), recordingSpeaker.Observed[3]);

        // Steady-state zero allocation check across subsequent 20 ms callbacks.
        long beforeBytes = GC.GetAllocatedBytesForCurrentThread();
        for (int f = 4; f < 14; f++)
        {
            long start = f * hop;
            long stepTicks = baseTicks + f * TimeSpan.TicksPerMillisecond * 20;
            metricsSource.TimestampTicks = stepTicks;
            var stepTimeline = new CaptureSignalTimeline(new CaptureRange(1, f, f, start, start + hop, stepTicks), 0, hop);
            var stepFrame = new DuplexAudioFrame(
                f,
                stepTicks,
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
                new DuplexCaptureTimeline(stepTimeline, stepTimeline, stepTimeline));
            pipeline.OnRenderReference(in stepFrame);
        }
        long afterBytes = GC.GetAllocatedBytesForCurrentThread();
        Assert.Equal(14, recordingSpeaker.Observed.Count);
        Assert.Equal(0L, afterBytes - beforeBytes);

        // 3. During PlaybackStartupGuard with an active endpoint-VAD pending candidate (decisionEnabled=false AND echoLearningEnabled=false),
        //    qualityObservationEnabled must still resolve and deliver speaker near-end qualities without silent loss.
        startupGuard.Start(500);
        nearEnd.ObserveEndpointSpeechStarted();
        Assert.True(nearEnd.GetProcessingState().HasPendingCandidate);
        int countBeforeGuard = recordingSpeaker.Observed.Count;
        for (int f = 14; f < 17; f++)
        {
            long start = f * hop;
            long stepTicks = baseTicks + f * TimeSpan.TicksPerMillisecond * 20;
            metricsSource.TimestampTicks = stepTicks;
            var stepTimeline = new CaptureSignalTimeline(new CaptureRange(1, f, f, start, start + hop, stepTicks), 0, hop);
            var stepFrame = new DuplexAudioFrame(
                f,
                stepTicks,
                16000,
                1,
                hop,
                true,
                signal,
                signal,
                signal,
                cancelled,
                1,
                start,
                false,
                new DuplexCaptureTimeline(stepTimeline, stepTimeline, stepTimeline));
            pipeline.OnRenderReference(in stepFrame);
        }

        Assert.Equal(countBeforeGuard + 3, recordingSpeaker.Observed.Count);
        Assert.Equal(14 * hop, recordingSpeaker.Observed[countBeforeGuard].StartSample);
        Assert.Equal(17 * hop, recordingSpeaker.Observed[^1].EndSampleExclusive);

        Assert.True(playback.StopOwnedPlayback(1));
        await Assert.ThrowsAnyAsync<OperationCanceledException>(() => playbackResult.Completion);
        playbackCts.Cancel();
        try { await playbackWorker; } catch (OperationCanceledException) { }
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_MinDurationMsZero_FallsBackToDefault180Ms()
    {
        using var dtd = new StubNearEndDtd();
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd);
        float[] mic = Enumerable.Repeat(0.2f, 320).ToArray();
        float[] render = new float[320];
        for (int i = 0; i < 3; i++)
        {
            var frame = new DuplexAudioFrame(i + 1, (i + 1) * TimeSpan.TicksPerMillisecond * 20, 16000, 1, 320, true, render, mic, mic, mic, 1, i * 320);
            detector.Push(in frame, new RenderDelayHint(0, frame.TimestampTicks, IsStable: true), decisionEnabled: true);
        }

        Assert.Equal(TimeSpan.FromMilliseconds(180), new VoiceAssistantBargeInOptions().MinDuration);
        Assert.Equal(180, detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 0, minRms: 0f).RequiredDurationMs);
        Assert.Equal(240, detector.GetRecentDecision(TimeSpan.FromMilliseconds(360), minDurationMs: 240, minRms: 0f).RequiredDurationMs);
    }

    [Fact]
    public void NearEndDecisionRules_IsStrongNearEndDecision_ToleratesMinorEchoWhenNearEndDominates()
    {
        var pureNearEnd = CreateDecision(acceptedFrames: 9, acceptedMs: 180, endSample: 2880) with
        {
            Action = BargeInAction.Interrupt,
            EchoLikeFrameCount = 0,
        };
        var minorEchoDominatedByNearEnd = pureNearEnd with
        {
            AcceptedFrameCount = 6,
            EchoLikeFrameCount = 2,
        };
        var tooManyEchoFrames = pureNearEnd with
        {
            AcceptedFrameCount = 9,
            EchoLikeFrameCount = 3,
        };
        var weakNearEndRatio = pureNearEnd with
        {
            AcceptedFrameCount = 4,
            EchoLikeFrameCount = 2,
        };

        Assert.True(NearEndDecisionRules.IsStrongNearEndDecision(in pureNearEnd));
        Assert.True(NearEndDecisionRules.IsStrongNearEndDecision(in minorEchoDominatedByNearEnd));
        Assert.False(NearEndDecisionRules.IsStrongNearEndDecision(in tooManyEchoFrames));
        Assert.False(NearEndDecisionRules.IsStrongNearEndDecision(in weakNearEndRatio));
    }

    [Fact]
    public void PlaybackDuckingPolicy_AllowDuckOnInterrupt_DucksWhenNotYetDuckedAndHoldsOnceDucked()
    {
        var acousticPolicy = new PlaybackDuckingPolicy();
        var speculativePolicy = new PlaybackDuckingPolicy();
        var frame1 = CreateFrame(seq: 1, startSample: 0);
        var interruptDecision = CreateDecision(acceptedFrames: 3, acceptedMs: 60, endSample: 960) with
        {
            Action = BargeInAction.Interrupt,
        };

        PlaybackDuckingPolicy.CommandBatch acousticBatch = acousticPolicy.Update(
            in frame1,
            in interruptDecision,
            confirmationPending: false,
            ownerTurnId: 1,
            duckGain: 0.15f,
            releaseMs: 200);
        Assert.True(acousticBatch.IsEmpty);
        Assert.False(acousticPolicy.IsDucked);

        PlaybackDuckingPolicy.CommandBatch speculativeBatch = speculativePolicy.Update(
            in frame1,
            in interruptDecision,
            confirmationPending: false,
            ownerTurnId: 1,
            duckGain: 0.30f,
            releaseMs: 200,
            allowDuckOnInterrupt: true);
        Assert.Equal(PlaybackDuckingPolicy.Kind.Duck, speculativeBatch.Second.Kind);
        Assert.Equal(0.30f, speculativeBatch.Second.Gain);
        Assert.True(speculativePolicy.IsDucked);

        // Once ducked, subsequent Interrupt frames continue holding the duck without issuing another command.
        var frame2 = CreateFrame(seq: 2, startSample: 320);
        PlaybackDuckingPolicy.CommandBatch holdBatch = speculativePolicy.Update(
            in frame2,
            in interruptDecision,
            confirmationPending: false,
            ownerTurnId: 1,
            duckGain: 0.30f,
            releaseMs: 200,
            allowDuckOnInterrupt: true);
        Assert.True(holdBatch.IsEmpty);
        Assert.True(speculativePolicy.IsDucked);
    }

    [Fact]
    public async Task NearEndCoordinator_SpeakerSpeculativeDucking_DefaultOffAndOptInDucksAndRestoresOnDeny()
    {
        async Task RunCaseAsync(bool enableSpeculativeDucking, float expectedPendingGain)
        {
            const int hop = 320;
            var detector = new FixedDecisionDetector();
            var speaker = new ControllableSpeakerVerifier();
            var record = new FakeAudioRecordService();
            var play = new FakeAudioPlayService
            {
                AutoCompletePlayback = false,
            };
            using var frontend = new SplitAssistantAudioFrontend(record, play);
            var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
            var options = new VoiceAssistantOptions
            {
                MinSentenceChars = 1,
                PlaybackPreRoll = TimeSpan.Zero,
                PlaybackTailBuffer = TimeSpan.Zero,
                BargeIn = new VoiceAssistantBargeInOptions
                {
                    StartupGuard = TimeSpan.Zero,
                    EnableSpeculativeDucking = enableSpeculativeDucking,
                },
            };
            var bargeInTuning = new BargeInTuning { SpeakerSpeculativeDuckGain = 0.30f };
            var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
            using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
            using var mailbox = new ControlMailbox();
            using var slots = new TurnSlots();
            var snapshots = new TurnStateStore();
            await using var events = new AssistantEventPublisher(this, snapshots, NullLogger.Instance, startWorker: false);
            var startupGuard = new PlaybackStartupGuard();
            using var playback = new SpeechPlaybackCoordinator(new FakeTtsService(), frontend.Output, startupGuard, NullLogger.Instance, options, 16000, 1);
            using var playbackCts = new CancellationTokenSource();
            Task playbackWorker = playback.Start(playbackCts.Token);
            var track = new AudioTrack(16000 * 35);
            var candidates = new SpeechCandidateOwner(
                new BargeInDetector(track, 180, 0.03f, 16000, 1),
                new BargeInConfirmationSettings(180, 0.03f),
                null,
                snapshots);
            var conversationView = new ActiveNearEndConversationView(snapshots, candidates);
            var recognition = new RecognitionPipeline(new FakeAsrService(), mailbox, track, NullLogger.Instance, slots, tasks, events);
            var nearEnd = NearEndCoordinator.Create(
                options.BargeIn,
                track,
                conversationView,
                detector,
                audioFormat,
                mailbox,
                recognition,
                playback,
                lifecycle,
                NullLogger.Instance,
                speaker,
                tuning: bargeInTuning);

            snapshots.Publish(TurnState.Initial with
            {
                ConversationState = AssistantState.Speaking,
                TurnId = 1,
            });
            var playbackStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            SpeechPlaybackHandle playbackResult = await playback.EnqueueAsync(
                ownerTurnId: 1,
                EmitOneSentenceThenHoldAsync(playbackStarted),
                CancellationToken.None);
            await playbackStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.True(SpinWait.SpinUntil(() => playback.IsPlaybackActive, TimeSpan.FromSeconds(5)));

            try
            {
                // Two accepted DTD frames with Pending speaker verification.
                speaker.NextResult = new SpeakerVerificationResult(
                    SpeakerVerificationStatus.Pending,
                    0f,
                    0.65f,
                    1,
                    0,
                    320,
                    SpeakerVerificationReason.WaitingForEvidence);
                detector.CurrentDecision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: hop);
                DuplexAudioFrame frame1 = CreateFrame(seq: 1, startSample: 0);
                nearEnd.ObserveDuplexAudio(
                    in frame1,
                    playbackStartupGuardActive: false,
                    latestNearEndSpeech: true,
                    acousticPathChangeGuardActive: false,
                    out _,
                    out _);
                Assert.Equal(1.0f, play.Gain);

                detector.CurrentDecision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 2 * hop);
                DuplexAudioFrame frame2 = CreateFrame(seq: 2, startSample: hop);
                nearEnd.ObserveDuplexAudio(
                    in frame2,
                    playbackStartupGuardActive: false,
                    latestNearEndSpeech: true,
                    acousticPathChangeGuardActive: false,
                    out _,
                    out _);
                Assert.Equal(expectedPendingGain, play.Gain, precision: 4);

                // Denying the candidate (impostor mismatch) must immediately restore playback gain to 1.0f.
                speaker.NextResult = new SpeakerVerificationResult(
                    SpeakerVerificationStatus.Mismatch,
                    0.2f,
                    0.65f,
                    1,
                    0,
                    3 * hop,
                    SpeakerVerificationReason.MajorityMismatch,
                    1,
                    0,
                    1);
                detector.CurrentDecision = CreateDecision(acceptedFrames: 3, acceptedMs: 60, endSample: 3 * hop);
                DuplexAudioFrame frame3 = CreateFrame(seq: 3, startSample: 2 * hop);
                nearEnd.ObserveDuplexAudio(
                    in frame3,
                    playbackStartupGuardActive: false,
                    latestNearEndSpeech: true,
                    acousticPathChangeGuardActive: false,
                    out _,
                    out _);
                Assert.Equal(1.0f, play.Gain, precision: 4);
            }
            finally
            {
                Assert.True(playback.StopOwnedPlayback(1));
                await Assert.ThrowsAnyAsync<OperationCanceledException>(() => playbackResult.Completion);
                playbackCts.Cancel();
                try { await playbackWorker; } catch (OperationCanceledException) { }
            }
        }

        await RunCaseAsync(enableSpeculativeDucking: false, expectedPendingGain: 1.0f);
        await RunCaseAsync(enableSpeculativeDucking: true, expectedPendingGain: 0.30f);
    }

    [Fact]
    public void RenderAwarePlaybackBargeInDetector_PathChangeGuard_MarksResolvedQualitiesAsEchoMaskedAndNotNearEnd()
    {
        const int hop = 320;
        var options = new VoiceAssistantBargeInOptions();
        var bargeInTuning = new BargeInTuning { AcousticPathChangeGuardMs = 400 };
        float[] render = Enumerable.Range(0, hop).Select(static k => 0.2f * MathF.Sin(k * 0.065f)).ToArray();
        float[] cancelled = render.Select(static s => 0.05f * s).ToArray();

        // First 25 hops: clean cancelled echo to make RuntimeEchoProfile reliable;
        // subsequent hops: uncancelled coherent post-AEC echo break with high DTD probability.
        using var detector = new RenderAwarePlaybackBargeInDetector(options, new AlternatingEchoSpeechDtd(echoCount: 25), tuning: bargeInTuning);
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

        // Guarded coherent echo-break observations (prob=0.99) must be reported to speaker verification as
        // IsNearEndSpeech=false and IsEchoLike=true so StreamingSpeakerLane masks them instead of scoring echo.
        List<ResolvedNearEndQuality> guardedQualities = drained.Where(static q => q.NearEndProbability > 0.9f).ToList();
        Assert.NotEmpty(guardedQualities);
        foreach (ResolvedNearEndQuality quality in guardedQualities)
        {
            Assert.False(quality.IsNearEndSpeech);
            Assert.True(quality.IsEchoLike);
        }
    }

    [Fact]
    public async Task NearEndCoordinator_AcousticPathChangeGuard_ClearsPendingSpeakerCandidateRestoresDuckingAndBlocksReentry()
    {
        const int hop = 320;
        var detector = new FixedDecisionDetector();
        var speaker = new ControllableSpeakerVerifier();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService
        {
            AutoCompletePlayback = false,
        };
        using var frontend = new SplitAssistantAudioFrontend(record, play);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        var options = new VoiceAssistantOptions
        {
            MinSentenceChars = 1,
            PlaybackPreRoll = TimeSpan.Zero,
            PlaybackTailBuffer = TimeSpan.Zero,
            BargeIn = new VoiceAssistantBargeInOptions
            {
                StartupGuard = TimeSpan.Zero,
                EnableSpeculativeDucking = true,
            },
        };
        var bargeInTuning = new BargeInTuning { SpeakerSpeculativeDuckGain = 0.30f };
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using var mailbox = new ControlMailbox();
        using var slots = new TurnSlots();
        var snapshots = new TurnStateStore();
        await using var events = new AssistantEventPublisher(this, snapshots, NullLogger.Instance, startWorker: false);
        var startupGuard = new PlaybackStartupGuard();
        using var playback = new SpeechPlaybackCoordinator(new FakeTtsService(), frontend.Output, startupGuard, NullLogger.Instance, options, 16000, 1);
        using var playbackCts = new CancellationTokenSource();
        Task playbackWorker = playback.Start(playbackCts.Token);
        var track = new AudioTrack(16000 * 35);
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(track, 180, 0.03f, 16000, 1),
            new BargeInConfirmationSettings(180, 0.03f),
            null,
            snapshots);
        var conversationView = new ActiveNearEndConversationView(snapshots, candidates);
        var recognition = new RecognitionPipeline(new FakeAsrService(), mailbox, track, NullLogger.Instance, slots, tasks, events);
        var nearEnd = NearEndCoordinator.Create(
            options.BargeIn,
            track,
            conversationView,
            detector,
            audioFormat,
            mailbox,
            recognition,
            playback,
            lifecycle,
            NullLogger.Instance,
            speaker,
            tuning: bargeInTuning);

        snapshots.Publish(TurnState.Initial with
        {
            ConversationState = AssistantState.Speaking,
            TurnId = 1,
        });
        var playbackStarted = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        SpeechPlaybackHandle playbackResult = await playback.EnqueueAsync(
            ownerTurnId: 1,
            EmitOneSentenceThenHoldAsync(playbackStarted),
            CancellationToken.None);
        await playbackStarted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(SpinWait.SpinUntil(() => playback.IsPlaybackActive, TimeSpan.FromSeconds(5)));

        try
        {
            // Open a pending speaker candidate and trigger speculative ducking.
            speaker.NextResult = new SpeakerVerificationResult(
                SpeakerVerificationStatus.Pending,
                0f,
                0.50f,
                1,
                0,
                320,
                SpeakerVerificationReason.WaitingForEvidence);
            detector.CurrentDecision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: hop);
            DuplexAudioFrame frame1 = CreateFrame(seq: 1, startSample: 0);
            nearEnd.ObserveDuplexAudio(
                in frame1,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: true,
                acousticPathChangeGuardActive: false,
                out _,
                out _);

            detector.CurrentDecision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 2 * hop);
            DuplexAudioFrame frame2 = CreateFrame(seq: 2, startSample: hop);
            nearEnd.ObserveDuplexAudio(
                in frame2,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: true,
                acousticPathChangeGuardActive: false,
                out _,
                out _);
            Assert.True(nearEnd.GetDiagnosticSnapshot().CandidateActive);
            Assert.Equal(0.30f, play.Gain, precision: 4);

            // Acoustic path-change guard triggers: must immediately clear/cancel the pending speaker candidate,
            // restore speculative ducking, and never authorize barge-in even if speaker would return Match.
            speaker.NextResult = new SpeakerVerificationResult(
                SpeakerVerificationStatus.Match,
                0.55f,
                0.50f,
                1,
                0,
                3 * hop,
                SpeakerVerificationReason.RecentSpeakerPriorMatch,
                1,
                1,
                1,
                MatchedUserId: "owner");
            detector.CurrentDecision = CreateDecision(acceptedFrames: 0, acceptedMs: 0, endSample: 3 * hop) with
            {
                LatestFrameAccepted = false,
            };
            DuplexAudioFrame frame3 = CreateFrame(seq: 3, startSample: 2 * hop);
            nearEnd.ObserveDuplexAudio(
                in frame3,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: true,
                acousticPathChangeGuardActive: true,
                out _,
                out _);

            ActiveNearEndDiagnosticSnapshot afterGuard = nearEnd.GetDiagnosticSnapshot();
            Assert.False(afterGuard.CandidateActive);
            Assert.False(afterGuard.ConfirmationPending);
            Assert.Equal("cleared:acoustic-path-change-guard", afterGuard.LastCandidateOutcome);
            Assert.Equal(1.0f, play.Gain, precision: 4);
            Assert.Single(speaker.CancelledCandidates);

            // While guard stays active, even a located endpoint-VAD candidate must NOT open a new speaker candidate.
            float[] leakedEcho = Enumerable.Repeat(0.05f, hop).ToArray();
            var leakedSeg = new AudioSegment(1, 3 * hop, 4 * hop);
            AudioWriteResult written = track.Write(leakedEcho, in leakedSeg);
            _ = nearEnd.ObserveRecognitionAudio(in leakedSeg, written.TimelineGeneration, hasDiscontinuity: false);
            nearEnd.ObserveEndpointSpeechStarted(leakedSeg);
            nearEnd.ObserveEndpointSpeechSegment(in leakedSeg);
            detector.CurrentDecision = CreateDecision(acceptedFrames: 1, acceptedMs: 20, endSample: 4 * hop);
            DuplexAudioFrame frame4 = CreateFrame(seq: 4, startSample: 3 * hop);
            nearEnd.ObserveDuplexAudio(
                in frame4,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: true,
                acousticPathChangeGuardActive: true,
                out _,
                out _);
            Assert.False(nearEnd.GetDiagnosticSnapshot().CandidateActive);
            Assert.False(nearEnd.GetDiagnosticSnapshot().ConfirmationPending);
            Assert.True(mailbox.HasSettledAllInterruptionAdmissions);

            // Once guard expires, genuine speech can open and authorize a fresh candidate normally.
            detector.CurrentDecision = CreateDecision(acceptedFrames: 2, acceptedMs: 40, endSample: 5 * hop);
            DuplexAudioFrame frame5 = CreateFrame(seq: 5, startSample: 4 * hop);
            nearEnd.ObserveDuplexAudio(
                in frame5,
                playbackStartupGuardActive: false,
                latestNearEndSpeech: true,
                acousticPathChangeGuardActive: false,
                out _,
                out _);
            Assert.True(nearEnd.GetDiagnosticSnapshot().ConfirmationPending);
        }
        finally
        {
            Assert.True(playback.StopOwnedPlayback(1));
            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => playbackResult.Completion);
            playbackCts.Cancel();
            try { await playbackWorker; } catch (OperationCanceledException) { }
        }
    }

    private static DuplexAudioFrame CreateFrame(long seq, long startSample)
    {
        var silence = new float[320];
        return new DuplexAudioFrame(
            SequenceNumber: seq,
            TimestampTicks: seq * TimeSpan.TicksPerMillisecond * 20,
            SampleRate: 16000,
            Channels: 1,
            FrameCount: 320,
            CaptureProcessed: true,
            RenderReference: silence,
            CaptureRaw: silence,
            CaptureBeforeAec: silence,
            CaptureAfterAec: silence,
            StreamEpoch: 1,
            StartSample: startSample,
            PlaybackGain: 1.0f);
    }

    private static BargeInDecision CreateDecision(int acceptedFrames, double acceptedMs, long endSample)
        => new(
            BargeInAction.Continue,
            FrameCount: acceptedFrames,
            AcceptedFrameCount: acceptedFrames,
            RejectedFrameCount: 0,
            EchoLikeFrameCount: 0,
            TotalDurationMs: acceptedMs,
            AcceptedDurationMs: acceptedMs,
            RequiredDurationMs: 180,
            ScoreDurationMs: acceptedMs,
            PeakScoreDurationMs: acceptedMs,
            LastFrameRms: 0.1,
            LastRequiredRms: 0.03,
            MinRequiredRms: 0.03,
            MaxRequiredRms: 0.03,
            Reason: "insufficient-score-duration",
            StreamEpoch: 1,
            StartSample: 0,
            EndSampleExclusive: endSample,
            HasDiscontinuity: false,
            LatestFrameAccepted: true);

    private sealed class StubNearEndDtd : IRenderAwareDtdService
    {
        private long _frameIndex;
        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
        {
            _frameIndex++;
            if (_frameIndex == 1)
                return null;
            return new RenderAwareDtdObservation(0.92f, 0.92f, true, _frameIndex - 1, TimeSpan.FromMilliseconds((_frameIndex - 1) * 20), TimeSpan.FromMilliseconds(20));
        }

        public void Reset() => _frameIndex = 0;
        public void Dispose() { }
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

    private static async IAsyncEnumerable<SpeakableTextDelta> EmitOneSentenceThenHoldAsync(
        TaskCompletionSource started,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        yield return new SpeakableTextDelta("测试。");
        started.TrySetResult();
        await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken);
    }

    private sealed class FixedDelayMetricsSource : IAcousticProcessingMetricsSource
    {
        public long TimestampTicks { get; set; }

        public bool TryGetLatestMetrics(out AcousticProcessingMetrics metrics)
        {
            metrics = new AcousticProcessingMetrics(
                HasEchoReturnLoss: false,
                EchoReturnLoss: 0,
                HasEchoReturnLossEnhancement: false,
                EchoReturnLossEnhancement: 0,
                HasDelayMs: true,
                DelayMs: 0,
                HasDelayMedianMs: true,
                DelayMedianMs: 0,
                HasResidualEchoLikelihood: false,
                ResidualEchoLikelihood: 0,
                TimestampTicks: TimestampTicks);
            return true;
        }
    }

    private sealed class RecordingSpeakerVerifier : ISpeakerVerifier
    {
        public SpeakerCaptureDescriptor Descriptor { get; } = new("test", 16000, 1, "none", "none", "none", "test");
        public SpeakerDecisionPolicy Policy => throw new NotSupportedException();
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers { get; } = [new AssistantUserProfile("owner", "Owner")];
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
        {
            embedding = ReadOnlyMemory<float>.Empty;
            return false;
        }
        public List<SpeakerNearEndFrameQuality> Observed { get; } = new(32);

        public void OnSpeakerCapture(in SpeakerCaptureFrame frame) { }
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void ObserveNearEndQuality(in SpeakerNearEndFrameQuality quality) => Observed.Add(quality);
        public SpeakerCandidateId NewCandidateId() => default;
        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query) => default;
        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
            => Task.FromResult(default(SpeakerVerificationResult));
        public void Cancel(SpeakerCandidateId candidateId) { }
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.Zero;
        public void Dispose() { }
    }

    private sealed class FixedDecisionDetector : IPlaybackBargeInDetector
    {
        public BargeInDecision CurrentDecision { get; set; }

        public DtdProcessBatch Push(
            in DuplexAudioFrame frame,
            RenderDelayHint? primaryAecDelay,
            bool decisionEnabled,
            bool echoLearningEnabled,
            bool qualityObservationEnabled = false)
            => default;

        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => CurrentDecision;
        public RenderAwareBargeInSnapshot GetSnapshot() => default;
        public void ResetDecisionState() { }
        public void ResetStream() { }
        public void Dispose() { }
    }

    private sealed class ControllableSpeakerVerifier : ISpeakerVerifier
    {
        private long _nextCandidateId;

        public SpeakerCaptureDescriptor Descriptor { get; } = new("test", 16000, 1, "none", "none", "none", "test");
        public SpeakerDecisionPolicy Policy => throw new NotSupportedException();
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers { get; } = [new AssistantUserProfile("owner", "Owner")];
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
        {
            embedding = ReadOnlyMemory<float>.Empty;
            return false;
        }
        public SpeakerVerificationResult NextResult { get; set; }

        public List<SpeakerCandidateId> CancelledCandidates { get; } = [];

        public void OnSpeakerCapture(in SpeakerCaptureFrame frame) { }
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void ObserveNearEndQuality(in SpeakerNearEndFrameQuality quality) { }
        public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextCandidateId));
        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query) => NextResult;
        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
            => Task.FromResult(NextResult);
        public void Cancel(SpeakerCandidateId candidateId) => CancelledCandidates.Add(candidateId);
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromMilliseconds(500);
        public void Dispose() { }
    }
}
