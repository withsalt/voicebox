using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Composition.Exceptions;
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
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Realtime.Buffering;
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
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Composition.Wiring;

internal static class AssistantRuntimeFactory
{
    public static VoiceAssistantCompositionServices Create(VoiceAssistantBuildContext context, object eventSender)
    {
        ArgumentNullException.ThrowIfNull(context);
        ArgumentNullException.ThrowIfNull(eventSender);

        VoiceAssistantOptions options = context.Options;
        AssistantTuning tuning = context.Tuning;
        ILogger logger = context.Logger;
        TimeProvider timeProvider = context.TimeProvider;

        IPlaybackBargeInDetector? detector = null;
        ISpeakerVerifier? speaker = null;
        WakeupSessionGate? wakeup = null;
        List<IDisposable> ownedResources = [];
        AssistantEventPublisher? eventsForCleanup = null;

        try
        {
            SpeakerPurposeSet effectivePurposes = VoiceAssistantValidator.ValidateComposition(context);
            var audioFormat = new AssistantAudioFormat(context.Audio.Input, context.SpeechSynthesis.OutputSampleRate, context.SpeechSynthesis.OutputChannels);
            detector = CreateBargeInDetector(context, options, tuning.BargeIn, effectivePurposes, logger, timeProvider);
            if (effectivePurposes.Any)
            {
                SpeakerCaptureDescriptor identityTap = context.Audio.SpeakerCapture
                    ?? throw new InvalidOperationException("Online speaker verification is planned but the audio frontend exposes no identity tap.");
                speaker = SpeakerVerifier.Create(
                    (IStreamSpeakerService)context.Speaker!,
                    options.Speaker,
                    effectivePurposes,
                    identityTap,
                    audioFormat.AudioSampleRate,
                    audioFormat.AudioChannels,
                    logger,
                    timeProvider,
                    options.WakeupPreRollMs,
                    tuning.Speaker);
                ConfigureSpeakerConditionedDtd(detector, speaker, logger);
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
        BargeInTuning bargeInTuning,
        SpeakerPurposeSet effectivePurposes,
        ILogger logger,
        TimeProvider timeProvider)
    {
        IPlaybackBargeInDetectorFactory? detectorFactory = context.PlaybackBargeInDetectorFactory;
        if (detectorFactory is null && context.BargeInEnabled)
        {
            bool enableSpeakerConditioning = effectivePurposes.BargeInCommand;
            bool enableLinearAecForSpeaker = effectivePurposes.BargeInCommand && bargeInTuning.EnableLinearAecForSpeakerVerification;
            detectorFactory = new RenderAwarePlaybackBargeInDetectorFactory(
                options.BargeIn,
                context.AcousticPathDelayEstimatorFactory!,
                context.DetectorLogger ?? logger,
                timeProvider,
                enableSpeakerConditioning,
                enableLinearAecForSpeaker,
                bargeInTuning);
        }

        if (detectorFactory is null)
            return null;

        return detectorFactory.Create() ?? throw new InvalidOperationException("The playback barge-in detector factory returned null.");
    }

    private static void ConfigureSpeakerConditionedDtd(IPlaybackBargeInDetector? detector, ISpeakerVerifier speaker, ILogger logger)
    {
        if (detector is null || !detector.SupportsSpeakerConditioning)
            return;

        ReadOnlyMemory<float> ownerEmbedding = speaker.OwnerConditioningEmbedding;
        if (ownerEmbedding.IsEmpty)
        {
            throw new AssistantCompositionException(
                "VBX-COMP-014",
                "Speaker-conditioned DTD is enabled, but the owner speaker profile has no usable conditioning embedding.");
        }

        if (ownerEmbedding.Length != detector.SpeakerEmbeddingDimension)
        {
            throw new AssistantCompositionException(
                "VBX-COMP-014",
                $"Speaker-conditioned DTD expects {detector.SpeakerEmbeddingDimension}-dim speaker embeddings, " +
                $"but the active speaker profile provides {ownerEmbedding.Length}-dim embeddings.");
        }

        if (!SpeakerEmbeddingMath.IsFiniteNonZero(ownerEmbedding.Span))
            throw new AssistantCompositionException("VBX-COMP-014", "Speaker-conditioned DTD conditioning embedding is zero or contains non-finite values.");

        if (!string.IsNullOrWhiteSpace(detector.ExpectedSpeakerEncoderId)
            && !string.Equals(speaker.OwnerConditioningModelId, detector.ExpectedSpeakerEncoderId, StringComparison.OrdinalIgnoreCase))
        {
            throw new AssistantCompositionException(
                "VBX-COMP-014",
                $"Speaker-conditioned DTD expects encoder '{detector.ExpectedSpeakerEncoderId}', " +
                $"but active speaker service reports '{speaker.OwnerConditioningModelId ?? "unknown"}'.");
        }

        if (!string.IsNullOrWhiteSpace(detector.ExpectedSpeakerEncoderSha256)
            && !string.Equals(speaker.OwnerConditioningModelDigest, detector.ExpectedSpeakerEncoderSha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new AssistantCompositionException(
                "VBX-COMP-014",
                $"Speaker-conditioned DTD expects encoder SHA-256 '{detector.ExpectedSpeakerEncoderSha256}', " +
                $"but active speaker service reports '{speaker.OwnerConditioningModelDigest ?? "unknown"}'.");
        }

        detector.SetSpeakerEmbedding(ownerEmbedding.Span);
        logger.LogDebug(
            "Speaker-conditioned render-aware DTD activated ({EmbeddingDim}-dim owner, encoder={EncoderId}, sha256={EncoderSha256}).",
            ownerEmbedding.Length,
            speaker.OwnerConditioningModelId ?? "unspecified",
            detector.ExpectedSpeakerEncoderSha256 ?? "unspecified");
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
        BargeInTuning bargeInTuning = context.Tuning.BargeIn;
        ILogger logger = context.Logger;
        TimeProvider timeProvider = context.TimeProvider;

        // --- Runtime infrastructure: clean single-owner control & lifecycle. -----------------------
        AssistantTaskSupervisor tasks = new(logger);
        AssistantLifecycle lifecycle = new(tasks, logger);
        InputGate inputGate = new();
        ControlMailbox mailbox = new();
        ownedResources.Add(mailbox);
        context.BenchmarkProbe?.AttachInterruptionAdmissionCheck(() => mailbox.HasSettledAllInterruptionAdmissions);
        TurnSlots turnSlots = new();
        ownedResources.Add(turnSlots);
        TurnStateStore snapshots = new();
        AssistantEventPublisher events = new(eventSender, snapshots, logger, faults: mailbox, startWorker: false);
        eventsForCleanup = events;

        // --- Shared value objects and playback/diagnostics collaborators. --------------------------
        PlaybackStartupGuard startupGuard = new(timeProvider);
        PlaybackTextEchoGuard echoGuard = new();
        BargeInDecisionJournal journal = new(options.ListeningMinDurationMs, options.ListeningMinRms, audioFormat, logger);
        AecMetricsSampler aecMetrics = new(context.AcousticDiagnostics, logger, timeProvider);
        ConversationResponseAdapter conversation = new(context.Conversation, audioFormat.AudioSampleRate, audioFormat.AudioChannels);
        BargeInDataPlaneController bargeInDataPlane = new(detector, mailbox, lifecycle);

        // --- Shared audio buffer (single-writer processed capture track). --------------------------
        int minIdentityCandidateMs = speaker is not null ? Math.Max(options.Speaker.MinimumSpeechMs, SpeakerDecisionPolicy.HalfSplitMinSpeechMs) : 0;
        BargeInRuntimeOptions? bargeInRuntimeOptions = detector is null
            ? null
            : BargeInRuntimeOptions.From(bargeInOptions, audioFormat, identityRequired: speaker is not null, minIdentityCandidateMs, bargeInTuning);
        bool singleTalkEffective = speaker is not null && speaker.Policy.IsEnabled(SpeakerVerificationPurpose.SingleTalk);
        int processedCapacitySamples = AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(
            audioFormat,
            options,
            bargeInRuntimeOptions,
            singleTalkEffective);
        AudioBuffer audioBuffer = new(processedCapacitySamples);

        // --- Turn observation owners & capability modules. -----------------------------------------
        int bargeInMinDurationMs = BargeInTuning.NormalizeMinDurationMs(bargeInOptions.MinDurationMs);
        BargeInDetector candidateDetector = new(
            audioBuffer.Processed,
            bargeInMinDurationMs,
            bargeInOptions.MinRms,
            audioFormat.AudioSampleRate,
            audioFormat.AudioChannels);
        BargeInConfirmationSettings thinkingGate = new(bargeInMinDurationMs, bargeInOptions.MinRms);
        BargeInConfirmationSettings? listeningGate =
            options.ListeningMinDurationMs > 0 || options.ListeningMinRms > 0
                ? new BargeInConfirmationSettings(options.ListeningMinDurationMs, options.ListeningMinRms)
                : null;

        SpeechCandidateOwner candidates = new(candidateDetector, thinkingGate, listeningGate, snapshots);
        RecognitionPipeline recognition = new(context.Recognition, mailbox, audioBuffer.Processed, logger, turnSlots, tasks, events);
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
            echoGuard.AppendScheduledSpeech,
            timeProvider);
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
                    logger)
                : null;

        // --- Data-plane near-end & speaker-gate collaborators. -------------------------------------
        NearEndCoordinator? nearEnd = detector is null
            ? null
            : NearEndCoordinator.Create(
                bargeInOptions,
                audioBuffer.Processed,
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
                tasks,
                minIdentityCandidateMs,
                bargeInTuning,
                bargeInRuntimeOptions);

        VadSpeakerGate speakerGate = new(speaker, mailbox, tasks, lifecycle, logger, timeProvider);
        SpeechBoundaryIngress speechIngress = new(
            mailbox,
            snapshots,
            options.ListeningMinDurationMs,
            options.ListeningMinRms,
            nearEnd,
            speakerGate,
            startupGuard);
        int maxDeferredSamples = (int)Math.Clamp(
            AssistantAudioFormat.SamplesFromMilliseconds(5_000, audioFormat.AudioSampleRate, audioFormat.AudioChannels),
            1L,
            int.MaxValue);
        CaptureConversationPipeline capturePipeline = new(
            audioBuffer,
            wakeup,
            inputGate,
            context.TurnBoundary,
            conversationView,
            lifecycle,
            startupGuard,
            mailbox,
            speechIngress,
            nearEnd,
            logger,
            tasks,
            playbackSessions,
            maxDeferredSamples);

        // --- Control-plane engine (single consumer, pure TurnStateMachine). ------------------------
        TurnEngine engine = new(new TurnEngineDependencies
        {
            Mailbox = mailbox,
            AudioBuffer = audioBuffer,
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
            CapturePipeline = capturePipeline,
            SpeakerGate = speakerGate,
            BargeInDataPlane = bargeInDataPlane,
            Journal = journal,
            Options = options,
            IdentityRequired = speaker is not null,
            Logger = logger,
            NearEnd = nearEnd,
            Wakeup = wakeup,
            BenchmarkProbe = context.BenchmarkProbe,
        });
        mailbox.Bind(engine);

        // --- Data-plane routing and lifecycle. -----------------------------------------------------
        List<ISpeakerCaptureFrameSink> speakerSinks = new(1);
        SpeakerCaptureFrameFactory? speakerFrames = null;
        if (speaker is not null)
        {
            speakerSinks.Add(new SpeakerCapturePipeline(speaker, playbackSessions));
            speakerFrames = new SpeakerCaptureFrameFactory(speaker.Descriptor);
        }

        RenderReferencePipeline[] renderSinks = detector is { } renderDetector
            ? [new RenderReferencePipeline(
                renderDetector,
                aecMetrics,
                startupGuard,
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
        AudioFrameRouter router = new(audioBuffer, capturePipeline, renderSinks, speakerSinks, speakerFrames);

        lifecycle.BindRuntime(new AssistantLifecycle.RuntimeBindings
        {
            Mailbox = mailbox,
            AudioBuffer = audioBuffer,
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