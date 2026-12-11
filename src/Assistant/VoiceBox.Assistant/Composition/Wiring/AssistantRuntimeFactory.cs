using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Composition.Wiring.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Diagnostics.Metrics;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Response.Adapters;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary.Adapters;
using VoiceBox.Assistant.Modules.TurnBoundary.Contracts;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Realtime.Routing;
using VoiceBox.Assistant.Runtime;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Engine;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Pipelines;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;

namespace VoiceBox.Assistant.Composition.Wiring;

internal static class AssistantRuntimeFactory
{
    public static VoiceAssistantCompositionServices Create(VoiceAssistantBuildContext context, object eventSender)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(eventSender);

        VoiceAssistantOptions options = context.Options;
        ILogger logger = context.Logger;
        TimeProvider timeProvider = context.TimeProvider;

        IPlaybackBargeInDetector? detector = null;
        ISpeakerVerifier? speaker = null;
        WakeupSessionGate? wakeup = null;
        List<IDisposable> ownedResources = [];
        AssistantEventPublisher? eventsForCleanup = null;

        try
        {
            SpeakerPurposeSet effectivePurposes = VoiceAssistantCompositionValidator.Validate(context);
            var audioFormat = new AssistantAudioFormat(context.Audio.Input, context.SpeechSynthesis.OutputSampleRate, context.SpeechSynthesis.OutputChannels);
            detector = CreateBargeInDetector(context, options, logger, timeProvider);
            if (effectivePurposes.Any)
            {
                SpeakerCaptureDescriptor identityTap = context.Audio.SpeakerCapture
                    ?? throw new InvalidOperationException("Online speaker verification is planned but the audio frontend exposes no identity tap.");
                speaker = SpeakerVerifier.Create(
                    context.Speaker!,
                    options.Speaker,
                    effectivePurposes,
                    identityTap,
                    audioFormat.AudioSampleRate,
                    audioFormat.AudioChannels,
                    logger);
            }

            if (context.Wakeup is not null)
                wakeup = WakeupSessionGate.Create(context.Wakeup, audioFormat, options, speaker, timeProvider, logger);

            return WireRuntime(context, eventSender, audioFormat, wakeup, speaker, detector, ownedResources, out eventsForCleanup);
        }
        catch
        {
            for (int i = ownedResources.Count - 1; i >= 0; i--)
                try { ownedResources[i].Dispose(); } catch { }
            try { eventsForCleanup?.DisposeAsync().AsTask().GetAwaiter().GetResult(); } catch { }
            try { wakeup?.Dispose(); } catch { }
            try { speaker?.Dispose(); } catch { }
            try { detector?.Dispose(); } catch { }
            try { (context.Audio as SplitAssistantAudioFrontend)?.Dispose(); } catch { }
            throw;
        }
    }

    private static IPlaybackBargeInDetector? CreateBargeInDetector(
        VoiceAssistantBuildContext context,
        VoiceAssistantOptions options,
        ILogger logger,
        TimeProvider timeProvider)
    {
        IPlaybackBargeInDetectorFactory? detectorFactory = context.PlaybackBargeInDetectorFactory;
        if (detectorFactory is null && options.BargeIn.Enable)
        {
            detectorFactory = new RenderAwarePlaybackBargeInDetectorFactory(
                options.BargeIn,
                context.AcousticPathDelayEstimatorFactory!,
                context.DetectorLogger ?? logger,
                timeProvider);
        }

        if (detectorFactory is null)
            return null;

        return detectorFactory.Create() ?? throw new InvalidOperationException("The playback barge-in detector factory returned null.");
    }

    private static VoiceAssistantCompositionServices WireRuntime(
        VoiceAssistantBuildContext context,
        object eventSender,
        AssistantAudioFormat audioFormat,
        WakeupSessionGate? wakeup,
        ISpeakerVerifier? speaker,
        IPlaybackBargeInDetector? detector,
        List<IDisposable> ownedResources,
        out AssistantEventPublisher? eventsForCleanup)
    {
        eventsForCleanup = null;
        VoiceAssistantOptions options = context.Options;
        VoiceAssistantBargeInOptions bargeInOptions = options.BargeIn;
        VoiceAssistantListeningOptions listeningOptions = options.Listening;
        ILogger logger = context.Logger;
        TimeProvider timeProvider = context.TimeProvider;

        // --- Runtime infrastructure: clean single-owner control & lifecycle. -----------------------
        AssistantTaskSupervisor tasks = new(logger);
        AssistantLifecycle lifecycle = new(tasks, logger);
        InputGate inputGate = new();
        ControlMailbox mailbox = new();
        ownedResources.Add(mailbox);
        context.BenchmarkProbe?.AttachInterruptionAdmissionView(mailbox);
        TurnSlots turnSlots = new();
        ownedResources.Add(turnSlots);
        TurnStateStore snapshots = new();
        AssistantEventPublisher events = new(eventSender, snapshots, logger, faults: mailbox, startWorker: false);
        eventsForCleanup = events;

        // --- Shared value objects and playback/diagnostics collaborators. --------------------------
        PlaybackStartupGuard startupGuard = new(timeProvider);
        PlaybackTextEchoGuard echoGuard = new();
        BargeInDecisionJournal journal = new(listeningOptions, audioFormat, logger);
        AecMetricsSampler aecMetrics = new(context.AcousticDiagnostics, logger, timeProvider);
        ConversationResponseAdapter conversation = new(context.Conversation, audioFormat.AudioSampleRate, audioFormat.AudioChannels);
        BargeInDataPlaneController bargeInDataPlane = new(detector, mailbox, lifecycle);

        // --- Turn observation owners & capability modules. -----------------------------------------
        BargeInDetector candidateDetector = new(bargeInOptions.MinDurationMs, bargeInOptions.MinRms, audioFormat.AudioSampleRate, audioFormat.AudioChannels);
        BargeInConfirmationSettings thinkingGate = new(bargeInOptions.MinDurationMs, bargeInOptions.MinRms);
        BargeInConfirmationSettings? listeningGate =
            listeningOptions.MinDurationMs > 0 || listeningOptions.MinRms > 0
                ? new BargeInConfirmationSettings(listeningOptions.MinDurationMs, listeningOptions.MinRms)
                : null;

        SpeechCandidateOwner candidates = new(candidateDetector, thinkingGate, listeningGate, snapshots);
        RecognitionPipeline recognition = new(context.Recognition, mailbox, logger, turnSlots, tasks, events);
        ActiveNearEndConversationView conversationView = new(snapshots, candidates);

        SpeechPlaybackCoordinator playbackSessions = new(
            context.SpeechSynthesis,
            context.Audio.Output,
            startupGuard,
            logger,
            options,
            audioFormat.AudioSampleRate,
            audioFormat.AudioChannels,
            mailbox.NotifyPlaybackTransportStarted,
            echoGuard.AppendScheduledSpeech);
        ownedResources.Add(playbackSessions);

        ResponseCoordinator responses = new(
            options,
            detector is not null,
            conversation,
            playbackSessions,
            mailbox,
            snapshots,
            turnSlots,
            inputGate,
            lifecycle,
            events,
            startupGuard,
            logger,
            bargeInDataPlane,
            echoGuard);
        ownedResources.Add(responses);

        ConversationBackgroundBridge? backgroundBridge =
            context.Conversation is IConversationBackgroundOutput backgroundOutput
                ? new ConversationBackgroundBridge(
                    backgroundOutput,
                    conversation,
                    new BackgroundResponsePlayback(snapshots, mailbox, responses, lifecycle),
                    events,
                    logger)
                : null;

        // --- Data-plane near-end & speaker-gate collaborators. -------------------------------------
        NearEndCoordinator? nearEnd = detector is null
            ? null
            : NearEndCoordinator.Create(
                bargeInOptions,
                conversationView,
                detector,
                audioFormat,
                mailbox,
                recognition,
                playbackSessions,
                lifecycle,
                logger,
                speaker,
                timeProvider,
                tasks);

        bool singleTalkEffective = speaker is not null && speaker.Policy.IsEnabled(SpeakerVerificationPurpose.SingleTalk);
        ProcessedSpeechTimelineLocator? standaloneSpeechTimeline = detector is null && singleTalkEffective
            ? new ProcessedSpeechTimelineLocator(
                audioFormat.SamplesFromMillisecondsToInt32(options.Speaker.AudioRetentionMs, audioFormat.AudioSampleRate, audioFormat.AudioChannels))
            : null;
        ISpeechTimelineLocator? speechTimeline = (ISpeechTimelineLocator?)standaloneSpeechTimeline ?? nearEnd;

        VadSpeakerGateHost speakerGateHost = new(mailbox, tasks, lifecycle);
        VadSpeakerGate speakerGate = new(speaker, speakerGateHost, speechTimeline, logger, timeProvider);
        SpeechBoundaryIngress speechIngress = new(mailbox, snapshots, recognition, listeningOptions, nearEnd, speakerGate);
        ownedResources.Add(speechIngress);
        WakeupObservationQueue wakeupObservations = new(mailbox);

        // --- Control-plane engine (single consumer, pure TurnStateMachine). ------------------------
        TurnEngine engine = new(new TurnEngineDependencies
        {
            Mailbox = mailbox,
            StateStore = snapshots,
            Slots = turnSlots,
            Lifecycle = lifecycle,
            Tasks = tasks,
            Events = events,
            Gate = inputGate,
            Recognition = recognition,
            Responses = responses,
            Playback = playbackSessions,
            StartupGuard = startupGuard,
            EchoGuard = echoGuard,
            Candidates = candidates,
            SpeechIngress = speechIngress,
            TurnBoundary = context.TurnBoundary,
            SpeakerGate = speakerGate,
            SpeakerGateHost = speakerGateHost,
            BargeInDataPlane = bargeInDataPlane,
            Journal = journal,
            WakeupObservations = wakeupObservations,
            Options = options,
            IdentityRequired = speaker is not null,
            Logger = logger,
            NearEnd = nearEnd,
            Wakeup = wakeup,
            BenchmarkProbe = context.BenchmarkProbe,
        });
        mailbox.Bind(engine);

        // --- Data-plane routing and lifecycle. -----------------------------------------------------
        List<IProcessedCaptureFrameSink> captureSinks = new(2);
        if (standaloneSpeechTimeline is not null)
            captureSinks.Add(standaloneSpeechTimeline);
        List<ISpeakerCaptureFrameSink> speakerSinks = new(1);
        SpeakerCaptureFrameFactory? speakerFrames = null;
        if (speaker is not null)
        {
            speakerSinks.Add(new SpeakerCapturePipeline(speaker, playbackSessions));
            speakerFrames = new SpeakerCaptureFrameFactory(speaker.Descriptor);
        }

        captureSinks.Add(new CaptureConversationPipeline(
            wakeup,
            inputGate,
            context.TurnBoundary,
            conversationView,
            lifecycle,
            startupGuard,
            wakeupObservations,
            speechIngress,
            nearEnd,
            logger));

        RenderReferencePipeline[] renderSinks = detector is { } renderDetector
            ? [new RenderReferencePipeline(
                renderDetector,
                aecMetrics,
                startupGuard,
                bargeInOptions,
                conversationView,
                nearEnd!,
                context.BenchmarkProbe,
                logger,
                lifecycle,
                playbackSessions,
                bargeInDataPlane,
                speaker,
                timeProvider)]
            : [];
        AudioFrameRouter router = new(captureSinks, renderSinks, speakerSinks, speakerFrames);

        lifecycle.BindRuntime(new AssistantLifecycle.RuntimeBindings
        {
            Mailbox = mailbox,
            Engine = engine,
            TurnSlots = turnSlots,
            Events = events,
            AudioFrontend = context.Audio,
            OwnsAudioFrontend = context.Audio is SplitAssistantAudioFrontend,
            SubscribeDuplexFrames = router.HasDuplexSinks && context.Audio.SupportsRenderReference,
            TurnBoundary = context.TurnBoundary,
            OnProcessedCapture = router.RouteProcessedCapture,
            OnDuplexFrame = router.RouteDuplexFrame,
            OnSpeechStarted = speechIngress.OnSpeechStarted,
            OnSpeaking = speechIngress.OnSpeaking,
            OnSpeechEnded = speechIngress.OnSpeechEnded,
            SpeechIngress = speechIngress,
            Recognition = recognition,
            SpeakerGate = speakerGate,
            BargeInDataPlane = bargeInDataPlane,
            NearEnd = nearEnd,
            Responses = responses,
            Playback = playbackSessions,
            Gate = inputGate,
            Wakeup = wakeup,
            Speaker = speaker,
            BargeInDetector = detector,
            ConversationSession = context.Conversation,
            BackgroundBridge = backgroundBridge,
        }, eventSender);

        return new VoiceAssistantCompositionServices
        {
            Lifecycle = lifecycle,
            Events = events,
            TurnState = snapshots,
            SpeechBoundary = speechIngress,
            Wakeup = wakeup,
            SpeechPlayback = playbackSessions,
        };
    }
}