using Microsoft.Extensions.Logging.Abstractions;
using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;
using VoiceBox.Assistant.Modules.Playback.Buffering;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Playback.Formatting;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Models;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.TTSService;
using VoiceBox.Core.Services.TTSService.Models;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;
using VoiceBox.DTD.RenderAware;
using VoiceBox.DTD.RenderAware.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class BugFixRegressionTests
{
    [Fact]
    public async Task Bug01_SpeakerVerifier_OnSpeakerCapture_WaitForDecisionWakesOnAudioThreshold()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, threshold: 0.65f);
        service.SetCaptureEmbedding([1f, 0f, 0f, 0f]);
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, false, true));
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        SpeakerProfileVariant variant = CreateVariant(descriptor, [1f, 0f, 0f, 0f]);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance);
        verifier.Start();
        try
        {
            // Push 60ms (960 samples < 1280 chunkSamples) -> EvidenceChanged must NOT pulse before a chunk completes.
            Task signalBeforeAudio = verifier.EvidenceChanged;
            float[] frame10ms = CreateSpeechSamples(160, 0.25f);
            for (int i = 0; i < 6; i++)
            {
                var range = new CaptureRange(1, i + 1, i + 1, i * 160L, (i + 1) * 160L, i + 1);
                verifier.OnSpeakerCapture(new SpeakerCaptureFrame(range, 16000, 1, frame10ms, false, descriptor.FrontendFingerprint));
            }
            Assert.False(signalBeforeAudio.IsCompleted);

            // Start WaitForDecisionAsync for [0, 8000) before remaining samples arrive: must wake and Match once audio reaches 8000.
            var query = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                1,
                0,
                8000,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            Task<SpeakerVerificationResult> waitTask = verifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(2));
            await Task.Delay(20);
            Assert.False(waitTask.IsCompleted);

            for (int i = 6; i < 50; i++)
            {
                var range = new CaptureRange(1, i + 1, i + 1, i * 160L, (i + 1) * 160L, i + 1);
                verifier.OnSpeakerCapture(new SpeakerCaptureFrame(range, 16000, 1, frame10ms, false, descriptor.FrontendFingerprint));
            }

            SpeakerVerificationResult result = await waitTask.WaitAsync(TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void Bug04_TimelinePairResampler_44100HzLongStream_MatchesTimelineMonoResamplerWithoutCumulativeDrift()
    {
        const uint sampleRate = 44100;
        const int chunkSize = 441;
        const int chunks = 450; // ~4.5 seconds -> ~72,000 resampled samples
        var mono = new TimelineMonoResampler();
        var pair = new TimelinePairResampler();
        var monoBuf = new BoundedFractionalRenderBuffer(80000);
        var pairSamples = new List<float>(80000);
        TimelinePairResampler.ResampledPairHandler handler = (m, _) => pairSamples.Add(m);

        var chunk = new float[chunkSize];
        for (int c = 0; c < chunks; c++)
        {
            long start = c * (long)chunkSize;
            for (int i = 0; i < chunkSize; i++)
                chunk[i] = MathF.Sin((start + i) * 0.037f) * 0.5f;
            var range = new CaptureRange(1, c + 1, c + 1, start, start + chunkSize, c + 1);
            mono.Append(CaptureSignalTimeline.FromWholeBuffer(in range, chunkSize), chunk, sampleRate, 1, 0, 1, monoBuf);
            pair.Append(chunk, chunk, 1, sampleRate, handler);
        }

        Assert.Equal(monoBuf.Count, pairSamples.Count);
        var monoSamples = new float[monoBuf.Count];
        Assert.True(monoBuf.TryRead(0, monoSamples));
        for (int i = 0; i < monoSamples.Length; i++)
            Assert.Equal(monoSamples[i], pairSamples[i]);
    }

    [Fact]
    public async Task Bug05b_PlaybackDrainWaiter_CompletesImmediatelyOnPlaybackCompletedEventWithoutPolling()
    {
        var clock = new SteppingClock();
        var output = new EventDrivenAudioOutput
        {
            IsPlaying = true,
            QueueSize = 320,
        };
        var waiter = new PlaybackDrainWaiter(output, NullLogger.Instance, tailBufferMs: 0, clock);

        Task waitTask = waiter.WaitAsync(totalSamples: 1600, sampleRate: 16000, CancellationToken.None);
        await Task.Delay(15);
        Assert.False(waitTask.IsCompleted);

        // Fire OnPlaybackCompleted without advancing the virtual clock at all (a 50ms poll would hang forever).
        output.CompletePlayback();
        await waitTask.WaitAsync(TimeSpan.FromSeconds(2));
    }

    [Fact]
    public async Task Bug06_BackgroundResponse_AssistantText_StrictlyFollowsForegroundRepliedAndSpeakingState()
    {
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var asr = new FakeAsrService();
        var conversation = new ForegroundAndBackgroundConversationSession();
        var tts = new SequentialGatedTtsService();
        var timeline = new ConcurrentQueue<string>();
        var bgReplied = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversation)
            .UseTts(tts)
            .UseOptions(o =>
            {
                o.MinSentenceChars = 1;
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.PlaybackTailBuffer = TimeSpan.Zero;
                o.ListeningMinDuration = TimeSpan.Zero;
                o.ListeningMinRms = 0;
            })
            .Build();

        assistant.StateChanged += (_, e) => timeline.Enqueue($"state:{e.From}->{e.To}");
        assistant.ResponseTextDelta += (_, e) => timeline.Enqueue($"text:{e.Text}");
        assistant.ResponsePlayed += (_, e) =>
        {
            timeline.Enqueue($"replied:{e.Text}");
            if (e.Text == "后台完成通知")
                bgReplied.TrySetResult();
        };

        await assistant.StartAsync();

        // Trigger foreground turn: LLM emits "前台回复" and completes, while foreground TTS stays paused.
        asr.ResultText = "测试";
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(CreateSpeechSamples(1600, 0.2f));
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(100));

        await tts.WaitSynthesisCountAsync(1).WaitAsync(TimeSpan.FromSeconds(5));
        await conversation.ForegroundCompleted.WaitAsync(TimeSpan.FromSeconds(5));

        // Publish background message WHILE foreground TTS is still held in Speaking.
        conversation.PublishBackground("后台完成通知");
        await Task.Delay(50);

        // Release foreground TTS, then wait for background TTS and release it.
        tts.ReleaseCurrent();
        await tts.WaitSynthesisCountAsync(2).WaitAsync(TimeSpan.FromSeconds(5));
        tts.ReleaseCurrent();

        await bgReplied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await assistant.StopAsync();

        string[] events = timeline.ToArray();
        int fgRepliedIdx = Array.IndexOf(events, "replied:前台回复");
        int bgTextIdx = Array.IndexOf(events, "text:后台完成通知");
        int bgRepliedIdx = Array.IndexOf(events, "replied:后台完成通知");
        Assert.True(fgRepliedIdx >= 0, $"Missing foreground replied event: {string.Join(", ", events)}");
        Assert.True(bgTextIdx > fgRepliedIdx, $"Background text leaked before foreground replied: {string.Join(", ", events)}");
        Assert.True(bgRepliedIdx > bgTextIdx, $"Background replied preceded background text: {string.Join(", ", events)}");

        // EO-08: Between foreground replied and background text, background turn must transition Thinking -> Speaking.
        int bgSpeakingIdx = Array.IndexOf(events, "state:Thinking->Speaking", fgRepliedIdx + 1);
        Assert.True(bgSpeakingIdx > fgRepliedIdx && bgSpeakingIdx < bgTextIdx, $"Background text preceded Thinking->Speaking: {string.Join(", ", events)}");
    }

    [Fact]
    public void Bug07_TtsTextSanitizer_UnpairedSurrogatesWithoutBlockedChars_ReplacedCleanly()
    {
        Assert.Equal("你好\uFFFD世界", TtsTextSanitizer.Clean("你好\uD800世界"));
        Assert.Equal("你好\uFFFD世界", TtsTextSanitizer.Clean("你好\uDC00世界"));
        Assert.Equal("你好\uFFFD", TtsTextSanitizer.Clean("你好\uD800"));

        const string clean = "你好世界123";
        Assert.Same(clean, TtsTextSanitizer.Clean(clean));
    }

    [Fact]
    public void Bug08_WakeupSessionGate_ReturnToWakeWordDuringFeedAudio_DoesNotLeakConversationRoute()
    {
        WakeupSessionGate? gateRef = null;
        using var wakeup = new CallbackMutatingWakeupService(() => gateRef!.ReturnToWakeWord());
        using var gate = new WakeupSessionGate(
            wakeup,
            preRollSamples: 4000,
            idleTimeout: TimeSpan.FromSeconds(30),
            sampleRate: 16000,
            channels: 1,
            speakerLeadInMs: 50,
            speakerEvidence: null,
            logger: NullLogger.Instance);
        gateRef = gate;
        gate.Start();

        float[] audio = new float[1600];
        var range1 = new CaptureRange(1, 1, 1, 0, 1600, 1);
        _ = gate.OnAudio(new ProcessedCaptureFrame(range1, 16000, 1, audio, 0, false));

        // Wake the gate into ContinuousConversation.
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, 100, 0));
        var range2 = new CaptureRange(1, 2, 2, 1600, 3200, 2);
        WakeupAudioDecision woke = gate.OnAudio(new ProcessedCaptureFrame(range2, 16000, 1, audio, 0, false));
        Assert.NotNull(woke.Wakeup);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        // Next frame calls FeedAudio -> mutates gate back to WaitingForWakeWord mid-call.
        wakeup.ArmCallbackOnNextFeed();
        var range3 = new CaptureRange(1, 3, 3, 3200, 4800, 3);
        WakeupAudioDecision afterReturn = gate.OnAudio(new ProcessedCaptureFrame(range3, 16000, 1, audio, 0, false));
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        Assert.Equal(WakeupAudioRoute.WakeDetectorOnly, afterReturn.Route);
    }

    [Fact]
    public void Bug09c_RenderAwareDetector_LazyEchoProfileSnapshot_ReflectsObservedEchoAndClearsOnReset()
    {
        const int hop = 320;
        var render = new float[hop];
        var capture = new float[hop];
        var postAec = new float[hop];
        for (int i = 0; i < hop; i++)
        {
            float r = 0.25f * MathF.Sin(i * 0.07f);
            render[i] = r;
            capture[i] = 0.6f * r;
            postAec[i] = 0.05f * r;
        }

        using var dtd = new FixedEchoDtdService();
        using var detector = new RenderAwarePlaybackBargeInDetector(new VoiceAssistantBargeInOptions(), dtd);
        for (int f = 0; f < 10; f++)
        {
            long ticks = (f + 1) * TimeSpan.TicksPerMillisecond * 20;
            var frame = new DuplexAudioFrame(
                SequenceNumber: f + 1,
                TimestampTicks: ticks,
                SampleRate: 16000,
                Channels: 1,
                FrameCount: hop,
                CaptureProcessed: true,
                RenderReference: render,
                CaptureRaw: capture,
                CaptureBeforeAec: capture,
                CaptureAfterAec: postAec,
                StreamEpoch: 1,
                StartSample: f * hop);
            detector.Push(in frame, new RenderDelayHint(0, ticks, IsStable: true), decisionEnabled: true, echoLearningEnabled: true);
        }

        RenderAwareBargeInSnapshot snap = detector.GetSnapshot();
        Assert.True(snap.TrustedEchoObservationCount > 0);
        Assert.True(snap.EchoProfileReliability > 0);
        Assert.True(snap.TrustedEchoDurationMs > 0);
        Assert.True(snap.PredictedEchoCaptureRms > 0);

        detector.ResetStream();
        RenderAwareBargeInSnapshot resetSnap = detector.GetSnapshot();
        Assert.Equal(0, resetSnap.TrustedEchoObservationCount);
        Assert.Equal(0, resetSnap.EchoProfileReliability);
        Assert.Equal(0, resetSnap.TrustedEchoDurationMs);
    }

    [Fact]
    public async Task Bug10c_SpeakerVerifier_WaitForDecisionAsync_HonorsInjectedTimeProvider()
    {
        var clock = new SteppingClock();
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, threshold: 0.65f);
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(500) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, false, true));
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        SpeakerProfileVariant variant = CreateVariant(descriptor, [1f, 0f, 0f, 0f]);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance,
            timeProvider: clock);
        verifier.Start();
        try
        {
            // Feed only 100ms (1600 samples < 280ms early exit) so Evaluate stays Pending(CollectingCandidate),
            // then verify a 10-second virtual timeout fires immediately upon advancing the injected clock.
            float[] partial = CreateSpeechSamples(1600, 0.25f);
            var range = new CaptureRange(1, 1, 1, 0, partial.Length, 1);
            verifier.OnSpeakerCapture(new SpeakerCaptureFrame(range, 16000, 1, partial, false, descriptor.FrontendFingerprint));
            var query = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                1,
                0,
                8000,
                InputComplete: false,
                CandidateId: verifier.NewCandidateId());
            Task<SpeakerVerificationResult> waitTask = verifier.WaitForDecisionAsync(query, TimeSpan.FromSeconds(10));
            await Task.Delay(20);
            Assert.False(waitTask.IsCompleted);

            clock.Advance(TimeSpan.FromSeconds(10));
            SpeakerVerificationResult result = await waitTask.WaitAsync(TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Unavailable, result.Status);
            Assert.Equal(SpeakerVerificationReason.InferenceTimeout, result.Reason);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void Bug11c_DuplexAssistantAudioFrontend_DefersHardwareDeviceEnumerationUntilSpeakerCaptureAccessed()
    {
        using var duplex = new CountingAudioDuplexService();
        var frontend = new DuplexAssistantAudioFrontend(duplex);

        Assert.Equal(0, duplex.ListDevicesCalls);
        Assert.Equal(0, duplex.GetDefaultInputCalls);

        SpeakerCaptureDescriptor? first = frontend.SpeakerCapture;
        SpeakerCaptureDescriptor? second = frontend.SpeakerCapture;
        Assert.NotNull(first);
        Assert.Same(first, second);
        Assert.Equal(1, duplex.GetDefaultInputCalls);
        Assert.Equal(1, duplex.ListDevicesCalls);
    }

    [Fact]
    public async Task Bug11bAnd12b_BoundedPlaybackQueue_AndControlMailbox_DisposeAndCancelCleanly()
    {
        // 1. BoundedPlaybackQueue: CancelPendingRequests drains _availableItems without semaphore drift, and Dispose cancels/disposes remaining items.
        var queue = new BoundedPlaybackQueue(capacity: 2);
        queue.Open();
        SpeechPlaybackRequest r1 = await queue.EnqueueAsync(
            1,
            EmptyTextAsync(),
            CancellationToken.None,
            CancellationToken.None,
            SpeechQueuePosition.Tail);
        SpeechPlaybackRequest r2 = await queue.EnqueueAsync(
            2,
            EmptyTextAsync(),
            CancellationToken.None,
            CancellationToken.None,
            SpeechQueuePosition.Tail);
        queue.CancelPendingRequests();
        Assert.True(r1.CompletionSource.Task.IsCanceled);
        Assert.True(r2.CompletionSource.Task.IsCanceled);

        // Verify slots and item semaphore remain perfectly balanced after cancellation.
        SpeechPlaybackRequest r3 = await queue.EnqueueAsync(
            3,
            EmptyTextAsync(),
            CancellationToken.None,
            CancellationToken.None,
            SpeechQueuePosition.Tail);
        SpeechPlaybackRequest? dequeued = await queue.DequeueAsync(CancellationToken.None);
        Assert.Same(r3, dequeued);
        r3.Dispose();
        queue.ReleaseTurn(3);

        SpeechPlaybackRequest r4 = await queue.EnqueueAsync(
            4,
            EmptyTextAsync(),
            CancellationToken.None,
            CancellationToken.None,
            SpeechQueuePosition.Tail);
        queue.Dispose();
        Assert.True(r4.CompletionSource.Task.IsCanceled);
        Assert.Throws<ObjectDisposedException>(() => _ = r4.Cancellation.Token);

        // 2. ControlMailbox: Dispose cancels pending EnqueueAsync callers cleanly without ObjectDisposedException.
        var mailbox = new ControlMailbox();
        ValueTask<ControlVerdict> pendingEnqueue = mailbox.EnqueueAsync(ControlMessage.CaptureDiscontinuity(), CancellationToken.None);
        mailbox.Dispose();
        ControlVerdict verdict = await pendingEnqueue.AsTask().WaitAsync(TimeSpan.FromSeconds(2));
        Assert.False(verdict.Accepted);
    }

    [Fact]
    public async Task ReviewP1_SpeakerVerifier_Short360msUtterance_WakesFromCollectingCandidateAndMatches()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, threshold: 0.65f);
        service.SetCaptureEmbedding([1f, 0f, 0f, 0f]);
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(500) };
        var speakerTuning = new SpeakerTuning { EarlyExitMinSpeechMs = 280 };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(
            service,
            options,
            16000,
            1,
            new SpeakerPurposeSet(false, false, true),
            tuning: speakerTuning);
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        SpeakerProfileVariant variant = CreateVariant(descriptor, [1f, 0f, 0f, 0f]);

        using var verifier = new SpeakerVerifier(
            service,
            policy,
            [new EnrolledSpeakerRecord(new AssistantUserProfile("owner", "Owner"), variant)],
            descriptor,
            NullLogger.Instance);
        verifier.Start();
        try
        {
            // Feed only 100ms first, then start WaitForDecisionAsync for a 360ms short command.
            float[] frame10ms = CreateSpeechSamples(160, 0.25f);
            for (int i = 0; i < 10; i++)
            {
                var range = new CaptureRange(1, i + 1, i + 1, i * 160L, (i + 1) * 160L, i + 1);
                verifier.OnSpeakerCapture(new SpeakerCaptureFrame(range, 16000, 1, frame10ms, false, descriptor.FrontendFingerprint));
            }

            var shortQuery = new SpeakerEvidenceQuery(
                SpeakerVerificationPurpose.SingleTalk,
                1,
                0,
                5760,
                InputComplete: true,
                CandidateId: verifier.NewCandidateId());
            Task<SpeakerVerificationResult> waitTask = verifier.WaitForDecisionAsync(shortQuery, TimeSpan.FromSeconds(2));
            await Task.Delay(20);
            Assert.False(waitTask.IsCompleted);

            for (int i = 10; i < 36; i++)
            {
                var range = new CaptureRange(1, i + 1, i + 1, i * 160L, (i + 1) * 160L, i + 1);
                verifier.OnSpeakerCapture(new SpeakerCaptureFrame(range, 16000, 1, frame10ms, false, descriptor.FrontendFingerprint));
            }

            SpeakerVerificationResult result = await waitTask.WaitAsync(TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
            Assert.True(service.ChunkCallCount >= 1);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void ReviewP2_WakeupSessionGate_ReturnToWakeWordDuringOffLockSpeakerEval_PreservesAlignedTimelineOrigin()
    {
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
                CandidateId: q.CandidateId);

        var speaker = new ScriptedGateSpeakerVerifier(query =>
        {
            int call = Interlocked.Increment(ref evalCalls);
            if (call == 1)
                return MakeMatch(in query);
            if (call == 2)
            {
                // Simulate concurrent ReturnToWakeWord() while off-lock speaker verification is running.
                gateRef!.ReturnToWakeWord();
                return MakeMatch(in query);
            }

            postResetFocusStart = query.FocusStartSample;
            return MakeMatch(in query);
        });

        using var wakeup = new GenerationTrackingWakeupService();
        using var gate = new WakeupSessionGate(
            wakeup,
            preRollSamples: 8000,
            idleTimeout: TimeSpan.FromSeconds(30),
            sampleRate: 16000,
            channels: 1,
            speakerLeadInMs: 0,
            speakerEvidence: speaker,
            logger: NullLogger.Instance);
        gateRef = gate;
        gate.Start();

        // 16kHz, 100ms (1600 samples) per frame, each stamped with its starting sample index.
        ProcessedCaptureFrame MakeFrame(long seq, long startSample)
        {
            var buf = new float[1600];
            Array.Fill(buf, startSample);
            var range = new CaptureRange(1, seq, seq, startSample, startSample + 1600, seq);
            return new ProcessedCaptureFrame(range, 16000, 1, buf, 0, false);
        }

        // Frame 0 [0, 1600): establish origin & enter ContinuousConversation via initial wakeup.
        _ = gate.OnAudio(MakeFrame(1, 0));
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, durationMs: 100, startTimeMs: 0));
        WakeupAudioDecision firstWake = gate.OnAudio(MakeFrame(2, 1600));
        Assert.NotNull(firstWake.Wakeup);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, gate.Mode);

        // Frame 2 [3200, 4800): raise an in-session wakeup so Frame 3 evaluates speaker off-lock.
        _ = gate.OnAudio(MakeFrame(3, 3200));
        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, durationMs: 100, startTimeMs: 0));

        // Frame 3 [4800, 6400): speaker.Evaluate calls ReturnToWakeWord() concurrently.
        // Frame 3 must NOT be fed into the freshly restarted KWS detector.
        int restartGenBeforeFrame3 = wakeup.StartCount;
        WakeupAudioDecision frame3Decision = gate.OnAudio(MakeFrame(4, 4800));
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, gate.Mode);
        Assert.Equal(WakeupAudioRoute.WakeDetectorOnly, frame3Decision.Route);
        Assert.True(wakeup.StartCount > restartGenBeforeFrame3);
        Assert.Empty(wakeup.CurrentGenerationFirstSampleStarts);

        // Frame 4 [6400, 8000): becomes BOTH the restarted detector's sample 0 AND the timeline origin (6400).
        _ = gate.OnAudio(MakeFrame(5, 6400));
        Assert.Single(wakeup.CurrentGenerationFirstSampleStarts);
        Assert.Equal(6400f, wakeup.CurrentGenerationFirstSampleStarts[0]);

        wakeup.RaiseWakeup(new WakeupEventArgs("你好小智", 90, 50, durationMs: 100, startTimeMs: 0));
        WakeupAudioDecision postResetWake = gate.OnAudio(MakeFrame(6, 8000));
        Assert.NotNull(postResetWake.Wakeup);
        Assert.Equal(6400L, postResetFocusStart);
    }

    [Fact]
    public async Task ReviewP2_PlaybackDrainWaiter_BriefHardwareGapBeforeIsPlayingTrue_DoesNotDrainPrematurely()
    {
        var clock = new SteppingClock();
        // Simulate MiniAudio/PortAudio brief gap: buffer already dequeued (QueueSize == 0)
        // before hardware callback sets IsPlaying = true, and OnPlaybackCompleted has not fired.
        var output = new EventDrivenAudioOutput
        {
            IsPlaying = false,
            QueueSize = 0,
        };
        var waiter = new PlaybackDrainWaiter(output, NullLogger.Instance, tailBufferMs: 0, clock);

        Task waitTask = waiter.WaitAsync(totalSamples: 3200, sampleRate: 16000, CancellationToken.None);
        await Task.Delay(15);
        Assert.False(waitTask.IsCompleted);

        // Poll #1 (50ms): hardware callback now sets IsPlaying = true; waiter must keep waiting.
        output.IsPlaying = true;
        clock.Advance(TimeSpan.FromMilliseconds(50));
        await Task.Delay(15);
        Assert.False(waitTask.IsCompleted);

        // Even across multiple subsequent polls while playing, waiter stays blocked.
        clock.Advance(TimeSpan.FromMilliseconds(50));
        clock.Advance(TimeSpan.FromMilliseconds(50));
        await Task.Delay(15);
        Assert.False(waitTask.IsCompleted);

        // Hardware finishes and raises OnPlaybackCompleted -> waiter exits immediately without advancing clock.
        output.CompletePlayback();
        await waitTask.WaitAsync(TimeSpan.FromSeconds(2));
    }

    private static SpeakerProfileVariant CreateVariant(SpeakerCaptureDescriptor descriptor, float[] vector)
    {
        float[] normalized = FakeSpeakerService.Normalize(vector);
        float[] p1 = FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]);
        float[] p2 = FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]);
        var bank = new SpeakerPrototypeBank(normalized, [new SpeakerPrototype("p1", p1, 0.98f), new SpeakerPrototype("p2", p2, 0.98f)]);
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = bank,
            [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
        };
        return new SpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            SpeakerProfileQuality.Empty);
    }

    private static float[] CreateSpeechSamples(int count, float amplitude)
    {
        var samples = new float[count];
        for (int i = 0; i < count; i++)
            samples[i] = amplitude * MathF.Sin(i * 0.11f);
        return samples;
    }

    private static async IAsyncEnumerable<SpeakableTextDelta> EmptyTextAsync()
    {
        await Task.CompletedTask;
        yield break;
    }

    private sealed class EventDrivenAudioOutput : IAssistantAudioOutput
    {
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;
        public SampleFormat SampleFormat => SampleFormat.Float32;
        public bool IsPlaying { get; set; }
        public int QueueSize { get; set; }
        public AudioServiceState State => IsPlaying ? AudioServiceState.Active : AudioServiceState.Idle;
        public event EventHandler? OnPlaybackCompleted;

        public bool TryEnqueue(ReadOnlySpan<float> samples, out int droppedSamples)
        {
            droppedSamples = 0;
            return true;
        }

        public void ClearQueue() => QueueSize = 0;
        public void SetGain(float gain) { }

        public void CompletePlayback()
        {
            QueueSize = 0;
            IsPlaying = false;
            OnPlaybackCompleted?.Invoke(this, EventArgs.Empty);
        }
    }

    private sealed class SteppingClock : TimeProvider
    {
        private readonly object _lock = new();
        private readonly List<SteppingTimer> _timers = [];
        private long _ticks = TimeSpan.TicksPerSecond;

        public override long TimestampFrequency => TimeSpan.TicksPerSecond;

        public override long GetTimestamp() => Volatile.Read(ref _ticks);

        public override ITimer CreateTimer(TimerCallback callback, object? state, TimeSpan dueTime, TimeSpan period)
        {
            var timer = new SteppingTimer(this, callback, state);
            timer.Change(dueTime, period);
            lock (_lock)
                _timers.Add(timer);
            return timer;
        }

        public void Advance(TimeSpan delta)
        {
            long now = Interlocked.Add(ref _ticks, delta.Ticks);
            List<SteppingTimer> due = [];
            lock (_lock)
            {
                foreach (SteppingTimer timer in _timers)
                {
                    if (timer.TryTakeDue(now))
                        due.Add(timer);
                }
            }

            foreach (SteppingTimer timer in due)
                timer.Fire();
        }

        internal void Remove(SteppingTimer timer)
        {
            lock (_lock)
                _timers.Remove(timer);
        }

        internal sealed class SteppingTimer(SteppingClock owner, TimerCallback callback, object? state) : ITimer
        {
            private long _dueTicks = long.MaxValue;
            private bool _disposed;

            public bool Change(TimeSpan dueTime, TimeSpan period)
            {
                if (_disposed)
                    return false;
                if (dueTime == Timeout.InfiniteTimeSpan)
                {
                    Volatile.Write(ref _dueTicks, long.MaxValue);
                    return true;
                }
                long now = owner.GetTimestamp();
                Volatile.Write(ref _dueTicks, checked(now + Math.Max(0, dueTime.Ticks)));
                return true;
            }

            public bool TryTakeDue(long now)
            {
                if (_disposed || Volatile.Read(ref _dueTicks) > now)
                    return false;
                Volatile.Write(ref _dueTicks, long.MaxValue);
                return true;
            }

            public void Fire() => callback(state);

            public void Dispose()
            {
                _disposed = true;
                Volatile.Write(ref _dueTicks, long.MaxValue);
                owner.Remove(this);
            }

            public ValueTask DisposeAsync()
            {
                Dispose();
                return ValueTask.CompletedTask;
            }
        }
    }

    private sealed class ForegroundAndBackgroundConversationSession : IConversationSession, IConversationBackgroundOutput
    {
        private readonly Channel<ConversationBackgroundMessage> _channel = Channel.CreateUnbounded<ConversationBackgroundMessage>();
        private readonly TaskCompletionSource _foregroundCompleted = new(TaskCreationOptions.RunContinuationsAsynchronously);
        private Guid _lastRequestId;

        public string ConversationId => "fg-bg-order-test";

        public Task ForegroundCompleted => _foregroundCompleted.Task;

        public Task StartAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;

        public Task StopAsync()
        {
            _channel.Writer.TryComplete();
            return Task.CompletedTask;
        }

        public void PublishBackground(string text)
            => _channel.Writer.TryWrite(new ConversationBackgroundMessage(Guid.NewGuid(), ConversationId, _lastRequestId, text));

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            _lastRequestId = request.RequestId;
            await Task.Yield();
            yield return new ConversationTextDelta("前台回复");
            yield return new ConversationCompleted("前台回复");
            _foregroundCompleted.TrySetResult();
        }

        public IAsyncEnumerable<ConversationBackgroundMessage> ReadBackgroundMessagesAsync(CancellationToken cancellationToken = default)
            => _channel.Reader.ReadAllAsync(cancellationToken);

        public ValueTask DisposeAsync()
        {
            _channel.Writer.TryComplete();
            return ValueTask.CompletedTask;
        }
    }

    private sealed class SequentialGatedTtsService : IStreamingTtsService
    {
        private readonly object _lock = new();
        private readonly Queue<TaskCompletionSource> _gates = [];
        private readonly List<(int Target, TaskCompletionSource Waiter)> _waiters = [];
        private int _count;

        public int OutputSampleRate => 16000;
        public int OutputChannels => 1;

        public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "test" }];
        public TtsVoice? GetDefaultVoice() => new TtsVoice { Name = "test" };

        public Task WaitSynthesisCountAsync(int target)
        {
            lock (_lock)
            {
                if (_count >= target)
                    return Task.CompletedTask;
                var tcs = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
                _waiters.Add((target, tcs));
                return tcs.Task;
            }
        }

        public void ReleaseCurrent()
        {
            TaskCompletionSource? gate;
            lock (_lock)
                gate = _gates.Count > 0 ? _gates.Dequeue() : null;
            gate?.TrySetResult();
        }

        public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
            string text,
            TtsSynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            var gate = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
            List<TaskCompletionSource>? toSignal = null;
            lock (_lock)
            {
                _count++;
                _gates.Enqueue(gate);
                for (int i = _waiters.Count - 1; i >= 0; i--)
                {
                    if (_count >= _waiters[i].Target)
                    {
                        toSignal ??= [];
                        toSignal.Add(_waiters[i].Waiter);
                        _waiters.RemoveAt(i);
                    }
                }
            }

            if (toSignal is not null)
            {
                foreach (TaskCompletionSource waiter in toSignal)
                    waiter.TrySetResult();
            }

            await gate.Task.WaitAsync(ct).ConfigureAwait(false);
            yield return new TtsAudioChunk
            {
                Samples = new float[320],
                SampleRate = OutputSampleRate,
                Channels = OutputChannels,
                IsFinal = true,
                EmittedSeconds = 320.0 / OutputSampleRate,
            };
        }

        public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
            => Task.FromResult(new TtsResult
            {
                Samples = new float[320],
                SampleRate = OutputSampleRate,
                Channels = OutputChannels,
                Voice = "test",
            });

        public void Dispose() { }
    }

    private sealed class CallbackMutatingWakeupService(Action onFeed) : IWakeupService
    {
        private bool _armed;

        public bool IsListening { get; private set; }
        public event EventHandler<WakeupEventArgs>? WakeupDetected;
        public void Start() => IsListening = true;
        public void Stop() => IsListening = false;
        public void ArmCallbackOnNextFeed() => _armed = true;
        public void RaiseWakeup(WakeupEventArgs args) => WakeupDetected?.Invoke(this, args);

        public void FeedAudio(ReadOnlySpan<float> audioData)
        {
            if (!_armed)
                return;
            _armed = false;
            onFeed();
        }

        public void Dispose() { }
    }

    private sealed class FixedEchoDtdService : IRenderAwareDtdService
    {
        private long _frameIndex;
        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
        {
            _frameIndex++;
            return new RenderAwareDtdObservation(0.05f, 0.05f, false, _frameIndex, TimeSpan.FromMilliseconds(_frameIndex * 20), TimeSpan.FromMilliseconds(20));
        }

        public void Reset() => _frameIndex = 0;
        public void Dispose() { }
    }

    private sealed class CountingAudioDuplexService : IAudioDuplexService
    {
        public int ListDevicesCalls { get; private set; }
        public int GetDefaultInputCalls { get; private set; }
        public AudioOptionsBase Options { get; } = new TestAudioOptions();
        public bool IsRecording { get; private set; }
        public bool IsPlaying { get; private set; }
        public int QueueSize => 0;
        public AudioServiceState State => AudioServiceState.Idle;
        public bool EnableAec { get; set; } = true;
        public bool EnableDnr { get; set; }
        public bool EnableHpf { get; set; }
        public event Action<ReadOnlySpan<float>>? AudioCaptured { add { } remove { } }
        public event EventHandler<AudioErrorEventArgs>? ErrorOccurred { add { } remove { } }
        public event EventHandler<AudioXrunEventArgs>? XrunOccurred { add { } remove { } }
        public event EventHandler? PlaybackCompleted { add { } remove { } }
        public event EventHandler<AudioQueueOverflowEventArgs>? QueueOverflowed { add { } remove { } }
        public event DuplexAudioFrameHandler? DuplexFrameCaptured { add { } remove { } }
        public event ProcessedCaptureFrameHandler? ProcessedCaptureFrameReady { add { } remove { } }

        public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool includeAllBackends = false)
        {
            ListDevicesCalls++;
            return [new AudioDevice(0, "TestMic", true, 1, 0, 16000, AudioDeviceType.Input, default)];
        }

        public int GetDefaultInputDevice()
        {
            GetDefaultInputCalls++;
            return 0;
        }

        public int GetDefaultOutputDevice() => 0;
        public Task StartRecordingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopRecordingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StartPlayingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopPlayingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void ClearQueue() { }
        public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples) { droppedSamples = 0; return true; }
        public Task StartAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void Dispose() { }
    }

    private sealed class GenerationTrackingWakeupService : IWakeupService
    {
        private readonly object _lock = new();
        private readonly List<float> _currentGenFirstSamples = [];
        private int _startCount;

        public bool IsListening { get; private set; }
        public int StartCount => Volatile.Read(ref _startCount);

        public float[] CurrentGenerationFirstSampleStarts
        {
            get { lock (_lock) return _currentGenFirstSamples.ToArray(); }
        }

        public event EventHandler<WakeupEventArgs>? WakeupDetected;

        public void Start()
        {
            lock (_lock)
            {
                IsListening = true;
                _currentGenFirstSamples.Clear();
                Interlocked.Increment(ref _startCount);
            }
        }

        public void Stop()
        {
            lock (_lock)
                IsListening = false;
        }

        public void RaiseWakeup(WakeupEventArgs args) => WakeupDetected?.Invoke(this, args);

        public void FeedAudio(ReadOnlySpan<float> audioData)
        {
            if (audioData.IsEmpty)
                return;

            lock (_lock)
                _currentGenFirstSamples.Add(audioData[0]);
        }

        public void Dispose() { }
    }

    private sealed class ScriptedGateSpeakerVerifier : ISpeakerVerifier
    {
        private readonly Func<SpeakerEvidenceQuery, SpeakerVerificationResult> _evaluate;
        private long _nextId;

        public ScriptedGateSpeakerVerifier(Func<SpeakerEvidenceQuery, SpeakerVerificationResult> evaluate)
        {
            _evaluate = evaluate;
            using var service = new FakeSpeakerService();
            var options = new VoiceAssistantSpeakerOptions();
            Policy = SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(true, false, false));
            Descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        }

        public SpeakerCaptureDescriptor Descriptor { get; }
        public SpeakerDecisionPolicy Policy { get; }
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers { get; } = [new AssistantUserProfile("owner", "Owner")];
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
        {
            embedding = ReadOnlyMemory<float>.Empty;
            return false;
        }
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void OnSpeakerCapture(in SpeakerCaptureFrame frame) { }
        public void SetPlaybackActive(bool active) { }
        public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextId));
        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query) => _evaluate(query);
        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
            => Task.FromResult(_evaluate(query));
        public void Cancel(SpeakerCandidateId candidateId) { }
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromMilliseconds(500);
        public void Dispose() { }
    }
}
