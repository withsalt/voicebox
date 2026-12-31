using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Policies;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class AudioPipelineRoutersAndIngressTests
{
    private const int SampleRate = 16000;

    [Fact]
    public void Bug14_VadIngressBridge_ResetForVadReset_AdvancesAdmissionEpochAndHasNoPendingProjection()
    {
        // Arrange (BUG-14(①))
        Assert.Null(typeof(VadIngressBridge).GetProperty("HasPendingListeningProjection"));
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var state = new StateStore();
        var runtime = TestContextFactory.CreateRuntimeContext(state: state, control: control, stopSignal: stopSignal);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd: null, speakerGate);

        long epochBefore = ingress.AdmissionEpoch;
        var seg = new AudioSegment(1, 0, 320);
        ingress.OnSpeechStarted(null, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg, seg, TimeSpan.Zero));
        ingress.OnSpeaking(null, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, seg, seg, TimeSpan.FromMilliseconds(20)));
        Assert.True(ingress.IsInSpeech);
        Assert.True(ingress.HasDeferredSpeakingAudioFor(1));

        // Act
        ingress.ResetForVadReset();

        // Assert
        Assert.False(ingress.IsInSpeech);
        Assert.False(ingress.HasDeferredSpeakingAudioFor(1));
        Assert.Equal(epochBefore + 1, ingress.AdmissionEpoch);
        Assert.False(ingress.IsCurrentAdmissionEpoch(epochBefore));
    }

    [Fact]
    public void Bug06_VadIngressBridge_ResetForUnownedPlaybackInterruption_AdvancesEpochAndEmitsCaptureInterrupted()
    {
        // Arrange (BUG-06)
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Recognizing,
            TurnId = 1,
        }, out _, out _));

        var runtime = TestContextFactory.CreateRuntimeContext(state: state, control: control, stopSignal: stopSignal);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd: null, speakerGate);
        long epochBefore = ingress.AdmissionEpoch;

        // Act
        ingress.ResetForUnownedPlaybackInterruption();

        // Assert
        Assert.Equal(epochBefore + 1, ingress.AdmissionEpoch);
        Assert.True(control.TryReadCriticalForTest(out ControlMessage msg));
        Assert.Equal(ControlMessageKind.CaptureInterrupted, msg.Kind);
        Assert.Equal(ingress.AdmissionEpoch, msg.Value);
    }

    [Fact]
    public void Bug06_VadIngressBridge_BackToBackSuppressedFrames_PreserveCaptureInterruptedEpochAndCoalesce()
    {
        // Arrange 1 (P1-8): Idle with active speech candidate -> 2 back-to-back suppressed frames before ControlLoop drains.
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        var runtime = TestContextFactory.CreateRuntimeContext(state: state, control: control, stopSignal: stopSignal);
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd: null, speakerGate);

        var seg = new AudioSegment(1, 0, 320);
        ingress.OnSpeechStarted(null, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg, seg, TimeSpan.Zero));
        Assert.True(control.TryReadCriticalForTest(out _)); // drain SpeechStarted

        // Act 1: Frame 1 interrupts and advances epoch; Frame 2 sees Idle + no local capture and MUST NOT advance epoch again.
        ingress.ResetForUnownedPlaybackInterruption();
        long epochAfterFrame1 = ingress.AdmissionEpoch;
        ingress.ResetForUnownedPlaybackInterruption();

        // Assert 1
        Assert.Equal(epochAfterFrame1, ingress.AdmissionEpoch);
        Assert.True(control.TryReadCriticalForTest(out ControlMessage interruptMsg));
        Assert.Equal(ControlMessageKind.CaptureInterrupted, interruptMsg.Kind);
        Assert.True(ingress.IsCurrentAdmissionEpoch(interruptMsg.Value));
        Assert.False(control.TryReadCriticalForTest(out _));
        ingress.ReleaseCaptureInterruptSchedule(interruptMsg.Value);

        // Arrange 2: Active Listening state -> 2 back-to-back suppressed frames coalesce to 1 CaptureInterrupted without epoch thrashing.
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Listening,
            TurnId = 1,
        }, out _, out _));
        ingress.ResetForUnownedPlaybackInterruption();
        long listeningEpoch = ingress.AdmissionEpoch;
        ingress.ResetForUnownedPlaybackInterruption();

        // Assert 2
        Assert.Equal(listeningEpoch, ingress.AdmissionEpoch);
        Assert.True(control.TryReadCriticalForTest(out ControlMessage listeningMsg));
        Assert.Equal(ControlMessageKind.CaptureInterrupted, listeningMsg.Kind);
        Assert.True(ingress.IsCurrentAdmissionEpoch(listeningMsg.Value));
        Assert.False(control.TryReadCriticalForTest(out _));
    }

    [Fact]
    public void Bug18_AudioFrameRouter_ThrowingIdentitySink_IsIsolatedAndRenderSinkStillRuns()
    {
        // Arrange (BUG-18(①))
        using PipelineFixture f = CreatePipelineFixture(detector: new StubDetector(), speaker: null);
        var descriptor = IdentityCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, false, false, null);
        var router = new AudioFrameRouter(
            f.Runtime.AudioBuffer,
            f.CaptureRouter,
            NullLogger.Instance,
            renderReference: [f.RenderRouter],
            identitySinks: [new ThrowingIdentitySink()],
            identityFrames: new IdentityCaptureFrameFactory(descriptor));

        f.Output.AutoComplete = false;
        f.Output.TryEnqueue(CreateTone(160), out _);
        float[] samples = CreateTone(320);
        var range = new CaptureRange(1, 1, 1, 0, 320, 1000);
        var timeline = new DuplexCaptureTimeline(
            CaptureSignalTimeline.FromWholeBuffer(range, 320),
            CaptureSignalTimeline.FromWholeBuffer(range, 320),
            CaptureSignalTimeline.FromWholeBuffer(range, 320));
        var frame = new DuplexAudioFrame(
            1,
            1000,
            SampleRate,
            1,
            320,
            true,
            samples,
            samples,
            samples,
            samples,
            StreamEpoch: 1,
            StartSample: 0,
            Timeline: timeline);

        // Act: Throwing identity sink must NOT throw out of RouteDuplexFrame or block render sink.
        router.RouteDuplexFrame(in frame);

        // Assert
        Assert.Equal(1, f.Detector.PushCount);
        Assert.Null(f.NearEnd.FatalDetectorFault);
    }

    [Fact]
    public void Bug18_RenderReferenceRouter_ThrowingSpeakerQualityAndLinearAec_DegradesWithoutFatalDtdFault()
    {
        // Arrange (BUG-18(②))
        var detector = new StubDetector { EmitQuality = true, EmitLinearAec = true };
        var throwingSpeaker = new ThrowingSpeakerVerifier();
        using PipelineFixture f = CreatePipelineFixture(detector: detector, speaker: throwingSpeaker);
        f.Output.AutoComplete = false;
        f.Output.TryEnqueue(CreateTone(160), out _);

        float[] samples = CreateTone(320);
        var frame = new DuplexAudioFrame(1, 1000, SampleRate, 1, 320, true, samples, samples, samples, samples, StreamEpoch: 1, StartSample: 0);

        // Act
        f.RenderRouter.OnRenderReference(in frame);

        // Assert: Both speaker hooks were attempted and isolated; detector never escalated to VBX-CTRL-006.
        Assert.Equal(1, detector.PushCount);
        Assert.Equal(1, throwingSpeaker.QualityCalls);
        Assert.Equal(1, throwingSpeaker.LinearAecCalls);
        Assert.Null(f.NearEnd.FatalDetectorFault);
        Assert.Empty(f.BargeInObserver.Faults);
    }

    [Fact]
    public void Bug01_CaptureConversationRouter_ClosedInputGate_DropsLiveFeedWithoutFeedingVad()
    {
        // Arrange
        using PipelineFixture f = CreatePipelineFixture(detector: new StubDetector(), speaker: null);
        Assert.False(f.Runtime.InputGate.IsOpen);
        float[] samples = CreateTone(320);
        var range = new CaptureRange(1, 1, 1, 0, 320, 1000);
        var header = new ProcessedCaptureHeader(range, SampleRate, 1, 0, HasDiscontinuity: false);
        var router = new AudioFrameRouter(f.Runtime.AudioBuffer, f.CaptureRouter, NullLogger.Instance);

        // Act
        router.RouteProcessedCapture(in header, samples);
        Assert.Equal(0, f.Vad.FeedCount);

        // Open gate -> frame now reaches VAD.
        f.Runtime.InputGate.Open();
        var range2 = new CaptureRange(1, 2, 2, 320, 640, 2000);
        var header2 = new ProcessedCaptureHeader(range2, SampleRate, 1, 0, HasDiscontinuity: false);
        router.RouteProcessedCapture(in header2, samples);

        // Assert
        Assert.Equal(1, f.Vad.FeedCount);
    }

    [Fact]
    public void Bug14_BargeInSessionCoordinator_TryObserveEndpointSpeechEnded_AtomicallyHandlesUnownedAndActivePaths()
    {
        // Arrange (BUG-14(③))
        using PipelineFixture f = CreatePipelineFixture(detector: new StubDetector(), speaker: null);
        var seg = new AudioSegment(1, 0, 320);
        f.Ingress.OnSpeechStarted(null, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg, seg, TimeSpan.Zero));
        Assert.True(f.Runtime.Control.TryReadCriticalForTest(out _));

        // Act: No active capture -> TryObserveEndpointSpeechEnded atomically records unowned endpoint and returns false.
        f.Ingress.OnSpeechEnded(null, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, seg, AudioSegment.Empty, TimeSpan.FromMilliseconds(20)));

        // Assert
        Assert.True(f.Runtime.Control.TryReadCriticalForTest(out ControlMessage endMsg));
        Assert.Equal(ControlMessageKind.SpeechEnded, endMsg.Kind);
        Assert.False(endMsg.Flag);
    }

    [Fact]
    public void VadSpeakerGate_BeginEvaluateCompleteAndReset_EmitsTypedVerdict()
    {
        // Arrange: Use real SpeakerCandidateSession backed by a deterministic ScriptedSpeakerVerifier.
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var verifier = new ScriptedSpeakerVerifier(TimeSpan.FromMilliseconds(200))
        {
            EnrolledUsers = [new AssistantUserProfile("alice", "Alice")],
            NextResult = query => new SpeakerVerificationResult(
                SpeakerVerificationStatus.Match,
                0.95f,
                0.5f,
                query.StreamEpoch,
                query.CandidateStartSample,
                query.CandidateEndSampleExclusive,
                SpeakerVerificationReason.None,
                ObservedWindows: 2,
                MatchedWindows: 2,
                RequiredMatches: 1,
                CandidateId: query.CandidateId,
                MatchedUserId: "alice"),
        };
        var candidateSession = new SpeakerCandidateSession(verifier, clock);
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks, stopSignal: stopSignal),
            control: control,
            stopSignal: stopSignal);
        var gate = new VadSpeakerGate(runtime, candidateSession, singleTalkEffective: true, NullLogger.Instance);

        // Act
        long gen = gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        Assert.True(gen > 0);
        BargeInSpeakerGateStatus eval = gate.Evaluate(new AudioSegment(1, 0, 6400));
        Assert.Equal(BargeInSpeakerGateStatus.Match, eval);
        Assert.Equal("alice", gate.LastMatchedUserId);

        gate.CompleteInput(TimeSpan.FromMilliseconds(400));

        // Assert
        Assert.True(control.TryReadCriticalForTest(out ControlMessage msg));
        Assert.Equal(ControlMessageKind.SpeakerGateResolved, msg.Kind);
        var verdict = Assert.IsType<VadSpeakerGateVerdict>(msg.Payload);
        Assert.Equal(BargeInSpeakerGateStatus.Match, verdict.Status);
        Assert.Equal("alice", verdict.MatchedUserId);
        Assert.True(gate.TryConsumeVerdict(verdict.Generation));
        Assert.False(gate.TryConsumeVerdict(verdict.Generation));
    }

    [Theory]
    [InlineData(null)]
    [InlineData("")]
    [InlineData("   ")]
    [InlineData("stranger")]
    public void Bug13_VadSpeakerGate_MatchWithNullOrUnenrolledUser_IsRejected(string? invalidUserId)
    {
        var clock = new ManualTimeProvider();
        using var stopSignal = new AssistantStopSignal();
        using var control = new ControlChannel();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var verifier = new ScriptedSpeakerVerifier(TimeSpan.FromMilliseconds(200))
        {
            EnrolledUsers = [new AssistantUserProfile("alice", "Alice")],
            NextResult = query => new SpeakerVerificationResult(
                SpeakerVerificationStatus.Match,
                0.95f,
                0.5f,
                query.StreamEpoch,
                query.CandidateStartSample,
                query.CandidateEndSampleExclusive,
                SpeakerVerificationReason.HighConfidenceMatch,
                ObservedWindows: 2,
                MatchedWindows: 2,
                RequiredMatches: 1,
                CandidateId: query.CandidateId,
                MatchedUserId: invalidUserId),
        };
        var candidateSession = new SpeakerCandidateSession(verifier, clock);
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: clock, tasks: tasks, stopSignal: stopSignal),
            control: control,
            stopSignal: stopSignal);
        var gate = new VadSpeakerGate(runtime, candidateSession, singleTalkEffective: true, NullLogger.Instance);

        Assert.True(gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk) > 0);
        Assert.Equal(BargeInSpeakerGateStatus.Rejected, gate.Evaluate(new AudioSegment(1, 0, 6400)));
        Assert.Null(gate.LastMatchedUserId);
        Assert.Equal(SpeakerVerificationStatus.Mismatch, gate.LastDeniedStatus);
    }

    [Fact]
    public void RenderReferenceRouter_UsesSingleLockProcessFrameWithoutRedundantStandaloneCalls()
    {
        var detector = new StubDetector { EmitQuality = true, EmitLinearAec = true };
        var speaker = new ScriptedSpeakerVerifier(TimeSpan.FromMilliseconds(200));
        using PipelineFixture f = CreatePipelineFixture(detector: detector, speaker: speaker);
        f.Output.AutoComplete = false;
        f.Output.TryEnqueue(CreateTone(160), out _);

        float[] samples = CreateTone(320);
        var frame = new DuplexAudioFrame(1, 1000, SampleRate, 1, 320, true, samples, samples, samples, samples, StreamEpoch: 1, StartSample: 0);

        f.RenderRouter.OnRenderReference(in frame);

        // Single-lock ProcessFrame handles push + decision + quality + linear-AEC in one lock; zero standalone calls!
        Assert.Equal(1, detector.ProcessFrameCount);
        Assert.Equal(0, detector.StandalonePushCount);
        Assert.Equal(0, detector.StandaloneGetRecentDecisionCount);
        Assert.Equal(0, detector.StandaloneGetSnapshotCount);
    }

    [Fact]
    public void Bug18_RenderReferenceRouter_ThrowingSpeakerEvaluateInObserveDuplexAudio_DoesNotTriggerFatalDtdFault()
    {
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var format = new PcmFormat(SampleRate, 1);
        var assistant = new AssistantContext(format, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var state = new StateStore();
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Starting, out _, out _));
        Assert.True(state.TryAdvancePhase(LifecyclePhase.Running, out _, out AssistantSnapshot running));
        Assert.True(state.TryCommitTurnState(running.TurnVersion, TurnState.Initial with
        {
            ConversationState = AssistantState.Speaking,
            TurnId = 1,
        }, out _, out _));
        var buffer = new AudioBuffer(SampleRate * 4);
        var gate = new InputGate();
        var faults = new RuntimeFaultSignal(state, gate, stopSignal, NullLogger.Instance);
        using var control = new ControlChannel();
        var runtime = new RuntimeContext(assistant, state, buffer, gate, faults, control);

        var accumulator = new SpeechCandidateAccumulator(buffer.Processed, 180, 0.01f, SampleRate, 1);
        var candidateGate = new SpeechCandidateGate(accumulator, new BargeInConfirmationSettings(180, 0.01f), listeningGate: null);
        var conversation = new ActiveNearEndConversationView(state, candidateGate);
        var startupGuard = new PlaybackStartupGuard(clock);
        var output = new ControllableAudioOutput { AutoComplete = false };
        var playbackConfig = PlaybackConfig.Create(format, minSentenceChars: 1);
        using var playback = new PlaybackCoordinator(assistant, playbackConfig, new FakeTtsService(), output, startupGuard, logger: NullLogger.Instance);
        var observer = new RecordingBargeInSessionObserver();
        using var detector = new StubDetector { EmitNearEndSpeechDecision = true };
        var throwingSession = new ScriptedSpeakerCandidateSession(_ => throw new InvalidOperationException("speaker-eval-boom"));
        var nearEnd = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero, MinDuration = TimeSpan.FromMilliseconds(180) },
            assistant,
            buffer.Processed,
            conversation,
            detector,
            observer,
            new NoopNearEndRecognitionFeed(),
            playback,
            speakerSession: throwingSession,
            logger: NullLogger.Instance);
        var renderRouter = new RenderReferenceRouter(
            runtime,
            detector,
            new AecMetricsSampler(source: null, NullLogger.Instance, clock),
            startupGuard,
            conversation,
            nearEnd,
            playback,
            speaker: null,
            benchmarkProbe: null,
            NullLogger.Instance);

        output.TryEnqueue(CreateTone(160), out _);
        float[] samples = CreateTone(320);
        var frame = new DuplexAudioFrame(1, 1000, SampleRate, 1, 320, true, samples, samples, samples, samples, StreamEpoch: 1, StartSample: 0);

        renderRouter.OnRenderReference(in frame);

        Assert.Equal(1, detector.ProcessFrameCount);
        Assert.Null(nearEnd.FatalDetectorFault);
        Assert.Empty(observer.Faults);
    }

    private static float[] CreateTone(int samples, float amp = 0.25f)
    {
        var buffer = new float[samples];
        for (int i = 0; i < samples; i++)
            buffer[i] = amp * MathF.Sin(2f * MathF.PI * 440f * i / SampleRate);
        return buffer;
    }

    private static PipelineFixture CreatePipelineFixture(StubDetector detector, ISpeakerVerifier? speaker)
    {
        var clock = new ManualTimeProvider();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var stopSignal = new AssistantStopSignal();
        var format = new PcmFormat(SampleRate, 1);
        var assistant = new AssistantContext(format, clock, NullLoggerFactory.Instance, tasks, stopSignal);
        var state = new StateStore();
        var buffer = new AudioBuffer(SampleRate * 4);
        var gate = new InputGate();
        var faults = new RuntimeFaultSignal(state, gate, stopSignal, NullLogger.Instance);
        var control = new ControlChannel();
        var runtime = new RuntimeContext(assistant, state, buffer, gate, faults, control);

        var accumulator = new SpeechCandidateAccumulator(buffer.Processed, 180, 0.01f, SampleRate, 1);
        var candidateGate = new SpeechCandidateGate(accumulator, new BargeInConfirmationSettings(180, 0.01f), listeningGate: null);
        var conversation = new ActiveNearEndConversationView(state, candidateGate);
        var startupGuard = new PlaybackStartupGuard(clock);
        var output = new ControllableAudioOutput();
        var playbackConfig = PlaybackConfig.Create(format, minSentenceChars: 1);
        var playback = new PlaybackCoordinator(assistant, playbackConfig, new FakeTtsService(), output, startupGuard, logger: NullLogger.Instance);
        var observer = new RecordingBargeInSessionObserver();
        var nearEnd = BargeInSessionCoordinator.Create(
            new VoiceAssistantBargeInOptions { StartupGuard = TimeSpan.Zero, MinDuration = TimeSpan.FromMilliseconds(180) },
            assistant,
            buffer.Processed,
            conversation,
            detector,
            observer,
            new NoopNearEndRecognitionFeed(),
            playback,
            logger: NullLogger.Instance);
        var vad = new RecordingVadService();
        var speakerGate = new VadSpeakerGate(runtime, session: null, singleTalkEffective: false, NullLogger.Instance);
        var ingress = new VadIngressBridge(control, state, nearEnd, speakerGate, buffer.Processed, format);
        var captureRouter = new CaptureConversationRouter(
            runtime,
            vad,
            wakeup: null,
            conversation,
            startupGuard,
            ingress,
            nearEnd,
            NullLogger.Instance,
            playback);
        var renderRouter = new RenderReferenceRouter(
            runtime,
            detector,
            new AecMetricsSampler(source: null, NullLogger.Instance, clock),
            startupGuard,
            conversation,
            nearEnd,
            playback,
            speaker,
            benchmarkProbe: null,
            NullLogger.Instance);

        return new PipelineFixture(runtime, stopSignal, playback, output, detector, observer, nearEnd, vad, ingress, captureRouter, renderRouter);
    }

    private sealed class PipelineFixture(
        RuntimeContext runtime,
        AssistantStopSignal stopSignal,
        PlaybackCoordinator playback,
        ControllableAudioOutput output,
        StubDetector detector,
        RecordingBargeInSessionObserver bargeInObserver,
        BargeInSessionCoordinator nearEnd,
        RecordingVadService vad,
        VadIngressBridge ingress,
        CaptureConversationRouter captureRouter,
        RenderReferenceRouter renderRouter) : IDisposable
    {
        public RuntimeContext Runtime { get; } = runtime;
        public PlaybackCoordinator Playback { get; } = playback;
        public ControllableAudioOutput Output { get; } = output;
        public StubDetector Detector { get; } = detector;
        public RecordingBargeInSessionObserver BargeInObserver { get; } = bargeInObserver;
        public BargeInSessionCoordinator NearEnd { get; } = nearEnd;
        public RecordingVadService Vad { get; } = vad;
        public VadIngressBridge Ingress { get; } = ingress;
        public CaptureConversationRouter CaptureRouter { get; } = captureRouter;
        public RenderReferenceRouter RenderRouter { get; } = renderRouter;

        public void Dispose()
        {
            Playback.Dispose();
            Runtime.Control.Dispose();
            stopSignal.Dispose();
        }
    }

    private sealed class NoopNearEndRecognitionFeed : INearEndRecognitionFeed
    {
        public bool TryAdvanceAudio(long turnId, in AudioSegment segment, long expectedTrackGeneration) => true;

        public bool HasAttachedSession(long turnId) => false;

        public void ResetAudio(long turnId) { }
    }

    private sealed class ThrowingIdentitySink : IIdentityCaptureSink
    {
        public void OnIdentityCapture(in IdentityCaptureFrame frame) => throw new InvalidOperationException("identity-sink-boom");
    }

    private sealed class ThrowingSpeakerVerifier : ISpeakerVerifier
    {
        private readonly ScriptedSpeakerVerifier _inner = new(TimeSpan.FromMilliseconds(200));
        public int QualityCalls { get; private set; }
        public int LinearAecCalls { get; private set; }
        public IdentityCaptureDescriptor Descriptor => _inner.Descriptor;
        public SpeakerDecisionPolicy Policy => _inner.Policy;
        public AudioRetentionRequirement RetentionRequirement => _inner.RetentionRequirement;
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers => _inner.EnrolledUsers;
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding)
            => _inner.TryGetConditioningEmbedding(userId, out embedding);
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void OnIdentityCapture(in IdentityCaptureFrame frame) { }
        public void ObserveNearEndQuality(in ResolvedNearEndQuality quality)
        {
            QualityCalls++;
            throw new InvalidOperationException("speaker-quality-boom");
        }

        public void ObserveLinearAecAudio(
            long streamEpoch,
            long startSample,
            long endSampleExclusive,
            ReadOnlySpan<float> audio,
            bool isConverged)
        {
            LinearAecCalls++;
            throw new InvalidOperationException("linear-aec-boom");
        }
        public SpeakerCandidateId NewCandidateId() => _inner.NewCandidateId();
        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query) => _inner.Evaluate(in query);
        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
            => _inner.WaitForDecisionAsync(query, timeout, cancellationToken);
        public void Cancel(SpeakerCandidateId candidateId) { }
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => _inner.GetInferenceTimeout(purpose);
        public void Dispose() => _inner.Dispose();
    }

    private sealed class StubDetector : IPlaybackBargeInDetector
    {
        private bool _qualityDrained;
        private bool _linearDrained;
        public int ProcessFrameCount { get; private set; }
        public int StandalonePushCount { get; private set; }
        public int StandaloneGetRecentDecisionCount { get; private set; }
        public int StandaloneGetSnapshotCount { get; private set; }
        public int PushCount => ProcessFrameCount + StandalonePushCount;
        public bool EmitQuality { get; set; }
        public bool EmitLinearAec { get; set; }
        public bool EmitNearEndSpeechDecision { get; set; }

        public DtdFrameResult ProcessFrame(
            in DuplexAudioFrame frame,
            in DtdFrameRequest request,
            Span<ResolvedNearEndQuality> qualityDestination = default,
            Span<float> linearAecSamplesDestination = default,
            Span<LinearAecHopMetadata> linearAecMetadataDestination = default)
        {
            ProcessFrameCount++;
            _qualityDrained = false;
            _linearDrained = false;
            var batch = new DtdProcessBatch(1, 1, true, false, false, RenderTimelineStatus.Valid);
            BargeInDecision decision = request.IncludeDecision && EmitNearEndSpeechDecision
                ? new BargeInDecision(
                    Action: BargeInAction.Continue,
                    FrameCount: 2,
                    AcceptedFrameCount: 2,
                    RejectedFrameCount: 0,
                    EchoLikeFrameCount: 0,
                    TotalDurationMs: 40,
                    AcceptedDurationMs: 40,
                    RequiredDurationMs: request.MinDurationMs,
                    ScoreDurationMs: 40,
                    PeakScoreDurationMs: 40,
                    LastFrameRms: 0.25,
                    LastRequiredRms: request.MinRms,
                    MinRequiredRms: request.MinRms,
                    MaxRequiredRms: request.MinRms,
                    Reason: "near-end",
                    StreamEpoch: frame.StreamEpoch,
                    StartSample: frame.StartSample,
                    EndSampleExclusive: frame.EndSampleExclusive,
                    LatestFrameAccepted: true,
                    FirstAcceptedStartSample: frame.StartSample)
                : default;
            int qCount = !qualityDestination.IsEmpty ? DrainResolvedQualities(qualityDestination) : 0;
            int lCount = 0;
            if (!linearAecMetadataDestination.IsEmpty
                && linearAecSamplesDestination.Length >= 320
                && TryDequeueLinearAecHop(linearAecSamplesDestination[..320], out long e, out long s, out long end, out bool conv))
            {
                linearAecMetadataDestination[lCount++] = new LinearAecHopMetadata(e, s, end, conv);
            }

            return new DtdFrameResult(batch, decision, default, qCount, lCount);
        }

        public DtdProcessBatch Push(
            in DuplexAudioFrame frame,
            RenderDelayHint? primaryAecDelay,
            bool decisionEnabled,
            bool echoLearningEnabled = true,
            bool qualityObservationEnabled = false)
        {
            StandalonePushCount++;
            _qualityDrained = false;
            _linearDrained = false;
            return new DtdProcessBatch(1, 1, true, false, false, RenderTimelineStatus.Valid);
        }

        public int DrainResolvedQualities(Span<ResolvedNearEndQuality> destination)
        {
            if (!EmitQuality || _qualityDrained || destination.IsEmpty)
                return 0;

            _qualityDrained = true;
            destination[0] = new ResolvedNearEndQuality(1, 0, 320, 0.8f, true, false);
            return 1;
        }

        public bool TryDequeueLinearAecHop(
            Span<float> destination,
            out long streamEpoch,
            out long startSample,
            out long endSampleExclusive,
            out bool isConverged)
        {
            if (!EmitLinearAec || _linearDrained || destination.Length < 320)
            {
                streamEpoch = 0;
                startSample = 0;
                endSampleExclusive = 0;
                isConverged = false;
                return false;
            }

            _linearDrained = true;
            streamEpoch = 1;
            startSample = 0;
            endSampleExclusive = 320;
            isConverged = true;
            return true;
        }

        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms)
        {
            StandaloneGetRecentDecisionCount++;
            return default;
        }

        public RenderAwareBargeInSnapshot GetSnapshot()
        {
            StandaloneGetSnapshotCount++;
            return default;
        }

        public void ResetDecisionState() { }
        public void ResetStream() { }
        public void Dispose() { }
    }
}
