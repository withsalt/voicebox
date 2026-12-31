using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Controllers;
using VoiceBox.Assistant.Capabilities.BargeIn.Session.Models;
using VoiceBox.Assistant.Capabilities.Playback.Controllers;
using VoiceBox.Assistant.Capabilities.Playback.Models;
using VoiceBox.Assistant.Capabilities.Recognition.Controllers;
using VoiceBox.Assistant.Capabilities.Response.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Contracts;
using VoiceBox.Assistant.Capabilities.Speaker.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Controllers;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Policies;
using VoiceBox.Assistant.Capabilities.Wakeup.Contracts;
using VoiceBox.Assistant.Capabilities.Wakeup.Controllers;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.CoreDomain.State;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Assistant.Runtime.Events;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Composition.Wiring;

/// <summary>
/// 静态强类型组合装配根。按严格 4 层 DAG 单向装配全部能力与运行时参与者，零 <c>Bind*</c> 回绑、零服务定位器，
/// 任意构造期异常均按逆序完整回滚已创建资源。
/// </summary>
internal static class AssistantAssembler
{
    public static VoiceAssistantRuntimeServices Create(VoiceAssistantBuildContext context, object eventSender)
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
        AssistantEventDispatcher? eventsForCleanup = null;
        List<IDisposable> ownedDisposables = [];

        try
        {
            SpeakerPurposeSet effectivePurposes = VoiceAssistantValidator.ValidateComposition(context);
            var captureFormat = new PcmFormat(checked((int)context.Audio.Input.SampleRate), checked((int)context.Audio.Input.ChannelCount));
            var playbackFormat = new PcmFormat(checked((int)context.Audio.Output.SampleRate), checked((int)context.Audio.Output.ChannelCount));

            detector = CreateBargeInDetector(context, options, tuning.BargeIn, effectivePurposes, logger, timeProvider);
            if (effectivePurposes.Any)
            {
                IdentityCaptureDescriptor identityTap = context.Audio.IdentityCapture
                    ?? throw new InvalidOperationException("Online speaker verification is planned but the audio frontend exposes no identity tap.");
                speaker = SpeakerVerifier.Create(
                    context.Speaker!,
                    options.Speaker,
                    effectivePurposes,
                    identityTap,
                    captureFormat.SampleRate,
                    captureFormat.Channels,
                    logger,
                    timeProvider,
                    checked((int)Math.Round(options.Wakeup.PreRoll.TotalMilliseconds)),
                    tuning.Speaker);
                ConfigureSpeakerConditionedDtd(detector, speaker, logger);
            }

            return WireRuntime(
                context,
                eventSender,
                captureFormat,
                playbackFormat,
                effectivePurposes,
                speaker,
                detector,
                ownedDisposables,
                out wakeup,
                out eventsForCleanup);
        }
        catch
        {
            for (int i = ownedDisposables.Count - 1; i >= 0; i--)
                try { ownedDisposables[i].Dispose(); } catch { }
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
                timeProvider,
                context.DetectorLogger ?? logger,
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

        if (!string.IsNullOrWhiteSpace(detector.ExpectedSpeakerEncoderId)
            && !string.Equals(speaker.ConditioningModelId, detector.ExpectedSpeakerEncoderId, StringComparison.OrdinalIgnoreCase))
        {
            throw new AssistantCompositionException(
                "VBX-COMP-014",
                $"Speaker-conditioned DTD expects encoder '{detector.ExpectedSpeakerEncoderId}', "
                + $"but active speaker service reports '{speaker.ConditioningModelId ?? "unknown"}'.");
        }

        if (!string.IsNullOrWhiteSpace(detector.ExpectedSpeakerEncoderSha256)
            && !string.Equals(speaker.ConditioningModelDigest, detector.ExpectedSpeakerEncoderSha256, StringComparison.OrdinalIgnoreCase))
        {
            throw new AssistantCompositionException(
                "VBX-COMP-014",
                $"Speaker-conditioned DTD expects encoder SHA-256 '{detector.ExpectedSpeakerEncoderSha256}', "
                + $"but active speaker service reports '{speaker.ConditioningModelDigest ?? "unknown"}'.");
        }

        ReadOnlyMemory<float> initialEmbedding = ReadOnlyMemory<float>.Empty;
        foreach (AssistantUserProfile user in speaker.EnrolledUsers)
        {
            if (!speaker.TryGetConditioningEmbedding(user.UserId, out ReadOnlyMemory<float> embedding) || embedding.IsEmpty)
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-014",
                    $"Speaker-conditioned DTD is enabled, but enrolled user '{user.UserId}' has no usable conditioning embedding.");
            }

            if (embedding.Length != detector.SpeakerEmbeddingDimension)
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-014",
                    $"Speaker-conditioned DTD expects {detector.SpeakerEmbeddingDimension}-dim speaker embeddings, "
                    + $"but user '{user.UserId}' provides {embedding.Length}-dim embeddings.");
            }

            if (!SpeakerEmbeddingMath.IsFiniteNonZero(embedding.Span))
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-014",
                    $"Speaker-conditioned DTD conditioning embedding for user '{user.UserId}' is zero or contains non-finite values.");
            }

            if (initialEmbedding.IsEmpty)
                initialEmbedding = embedding;
        }

        if (!initialEmbedding.IsEmpty)
            detector.ApplySpeakerConditioning(initialEmbedding.Span);

        logger.LogDebug(
            "Speaker-conditioned render-aware DTD activated for {UserCount} enrolled user(s) " +
            "({EmbeddingDim}-dim, encoder={EncoderId}, sha256={EncoderSha256}).",
            speaker.EnrolledUsers.Count,
            initialEmbedding.Length,
            speaker.ConditioningModelId ?? "unspecified",
            detector.ExpectedSpeakerEncoderSha256 ?? "unspecified");
    }

    private static VoiceAssistantRuntimeServices WireRuntime(
        VoiceAssistantBuildContext context,
        object eventSender,
        PcmFormat captureFormat,
        PcmFormat playbackFormat,
        SpeakerPurposeSet effectivePurposes,
        ISpeakerVerifier? speaker,
        IPlaybackBargeInDetector? detector,
        List<IDisposable> ownedDisposables,
        out WakeupSessionGate? wakeup,
        out AssistantEventDispatcher? eventsForCleanup)
    {
        wakeup = null;
        eventsForCleanup = null;

        VoiceAssistantOptions options = context.Options;
        VoiceAssistantBargeInOptions bargeInOptions = options.BargeIn;
        BargeInTuning bargeInTuning = context.Tuning.BargeIn;
        ILogger logger = context.Logger;
        TimeProvider timeProvider = context.TimeProvider;

        // --- Tier 1 & Tier 2 Contexts + Core Runtime Infrastructure ---
        bool bargeInActive = detector is not null;
        int listeningMinDurationMs = checked((int)Math.Round(options.ListeningMinDuration.TotalMilliseconds));
        int bargeInMinDurationMs = bargeInActive ? checked((int)Math.Round(bargeInOptions.MinDuration.TotalMilliseconds)) : 0;
        float bargeInMinRms = bargeInActive ? bargeInOptions.MinRms : 0f;
        int startupGuardMs = bargeInActive ? checked((int)Math.Round(bargeInOptions.StartupGuard.TotalMilliseconds)) : 0;
        int minIdentityCandidateMs = speaker is not null ? speaker.Policy.EffectiveHalfSplitMinSpeechMs : 0;

        BargeInRuntimeOptions? bargeInRuntimeOptions = !bargeInActive
            ? null
            : BargeInRuntimeOptions.From(bargeInOptions, captureFormat, identityRequired: speaker is not null, minIdentityCandidateMs, bargeInTuning);

        Span<AudioRetentionRequirement> retentionReqs = stackalloc AudioRetentionRequirement[2];
        int reqCount = 0;
        if (bargeInRuntimeOptions is not null)
            retentionReqs[reqCount++] = bargeInRuntimeOptions.RetentionRequirement;
        if (speaker is not null)
            retentionReqs[reqCount++] = speaker.RetentionRequirement;

        int processedCapacitySamples = AudioBufferCapacityCalculator.CalculateProcessedCapacitySamples(
            captureFormat,
            options,
            retentionReqs[..reqCount],
            wakeupEnabled: context.Wakeup is not null,
            bargeInEnabled: bargeInActive);

        var stopSignal = new AssistantStopSignal();
        ownedDisposables.Add(stopSignal);
        var tasks = new AssistantTaskSupervisor(logger);
        var assistantContext = new AssistantContext(captureFormat, timeProvider, context.LoggerFactory, tasks, stopSignal);
        var stateStore = new StateStore();
        var audioBuffer = new AudioBuffer(processedCapacitySamples);
        var inputGate = new InputGate();
        var faultSignal = new RuntimeFaultSignal(stateStore, inputGate, stopSignal, logger);
        var control = new ControlChannel(observer: context.BenchmarkProbe);
        ownedDisposables.Add(control);
        var runtime = new RuntimeContext(assistantContext, stateStore, audioBuffer, inputGate, faultSignal, control);
        var activeTurn = new ActiveTurnHolder();
        ownedDisposables.Add(activeTurn);

        // --- Users + Event Dispatcher ---
        bool voiceprintMode = speaker is not null;
        IReadOnlyList<AssistantUserProfile> slotUsers = voiceprintMode ? speaker!.EnrolledUsers : new[] { options.Users.DefaultUser };
        var userSlots = new UserSlotRegistry(
            runtime,
            options,
            voiceprintMode,
            slotUsers,
            borrowedDefaultSession: voiceprintMode ? null : context.Conversation,
            sessionFactory: context.ConversationFactory,
            logger);
        ownedDisposables.Add(userSlots);

        var events = new AssistantEventDispatcher(
            eventSender,
            stateStore,
            logger,
            controlFaults: control,
            faultSignal: faultSignal,
            identityLookup: userSlots,
            startWorker: false);
        eventsForCleanup = events;

        // --- Wakeup Gate (optional) ---
        if (context.Wakeup is not null)
        {
            int wakeupPreRollMs = checked((int)Math.Round(options.Wakeup.PreRoll.TotalMilliseconds));
            int preRollSamples = wakeupPreRollMs <= 0 ? 0 : captureFormat.SamplesFromMillisecondsToInt32(wakeupPreRollMs);
            ISpeakerCandidateSession? wakeupSpeakerSession = effectivePurposes.Wakeup && speaker is not null
                ? new SpeakerCandidateSession(speaker, timeProvider)
                : null;
            IWakeupGateObserver? wakeupObserver = speaker is not null ? new WakeupRuntimeObserver(events) : null;
            wakeup = new WakeupSessionGate(
                assistantContext,
                context.Wakeup,
                preRollSamples,
                options.Wakeup.IdleTimeout,
                WakeupSessionGate.DefaultSpeakerLeadInMs,
                wakeupSpeakerSession,
                WakeupSessionGate.DefaultStrongScoreMargin,
                captureFormat.SamplesFromMillisecondsToInt32(WakeupSessionGate.DefaultPostTriggerEvidenceMs),
                logger,
                wakeupObserver);
        }

        // --- Shared Value Objects, Playback & Data-Plane Controllers ---
        var startupGuard = new PlaybackStartupGuard(timeProvider);
        var echoGuard = new PlaybackTextEchoGuard();
        var journal = new BargeInDecisionJournal(listeningMinDurationMs, options.ListeningMinRms, captureFormat, logger);
        var aecMetrics = new AecMetricsSampler(context.AcousticMetrics, logger, timeProvider);
        var bargeInObserver = new BargeInRuntimeObserver(control, events, faultSignal);
        ISpeakerConditioningLookup? conditioningLookup = speaker is not null ? new SpeakerConditioningAdapter(speaker) : null;
        string? initialConditionedUserId = speaker is not null && detector is { SupportsSpeakerConditioning: true } && speaker.EnrolledUsers.Count > 0
            ? speaker.EnrolledUsers[0].UserId
            : null;

        var accumulator = new SpeechCandidateAccumulator(
            audioBuffer.Processed,
            bargeInMinDurationMs,
            bargeInMinRms,
            captureFormat.SampleRate,
            captureFormat.Channels);
        var thinkingGate = new BargeInConfirmationSettings(bargeInMinDurationMs, bargeInMinRms);
        BargeInConfirmationSettings? listeningGate = listeningMinDurationMs > 0 || options.ListeningMinRms > 0f
            ? new BargeInConfirmationSettings(listeningMinDurationMs, options.ListeningMinRms)
            : null;
        var candidates = new SpeechCandidateGate(accumulator, thinkingGate, listeningGate);
        var conversationView = new ActiveNearEndConversationView(stateStore, candidates);

        // --- Recognition & Playback & Response Capabilities ---
        var recognitionObserver = new RecognitionRuntimeObserver(control, activeTurn, events);
        var recognition = new RecognitionPipeline(
            assistantContext,
            context.Recognition,
            recognitionObserver,
            audioBuffer.Processed,
            captureAudio: true,
            logger);

        TtsSynthesisOptions? defaultTtsOptions = options.TtsVoice is null && options.TtsSpeed is null
            ? null
            : new TtsSynthesisOptions { Voice = options.TtsVoice, Speed = options.TtsSpeed };
        var playbackConfig = PlaybackConfig.Create(
            playbackFormat,
            options.MinSentenceChars,
            PlaybackConfig.DefaultMaxSentenceChars,
            checked((int)Math.Round(options.PlaybackPreRoll.TotalMilliseconds)),
            checked((int)Math.Round(options.PlaybackTailBuffer.TotalMilliseconds)),
            startupGuardMs,
            defaultTtsOptions);
        var playbackObserver = new PlaybackRuntimeObserver(control, startupGuard, echoGuard, speaker);
        var playback = new PlaybackCoordinator(
            assistantContext,
            playbackConfig,
            context.SpeechSynthesis,
            context.Audio.Output,
            startupGuard,
            playbackObserver,
            logger: logger);
        ownedDisposables.Add(playback);

        var responseHost = new ResponseRuntimeHost(runtime, activeTurn, events);
        var responses = new ResponseCoordinator(assistantContext, userSlots, playback, responseHost, logger);

        var backgroundDelivery = new BackgroundDeliveryController(
            runtime,
            userSlots,
            responses,
            options,
            voiceprintMode,
            logger: logger);
        ownedDisposables.Add(backgroundDelivery);

        // --- Near-End Barge-In Coordinator & Audio Pipelines ---
        BargeInSessionCoordinator? nearEnd = detector is null
            ? null
            : BargeInSessionCoordinator.Create(
                bargeInOptions,
                assistantContext,
                audioBuffer.Processed,
                conversationView,
                detector,
                bargeInObserver,
                new RecognitionNearEndFeedAdapter(recognition),
                playback,
                speakerSession: effectivePurposes.BargeInCommand && speaker is not null ? new SpeakerCandidateSession(speaker, timeProvider) : null,
                conditioningLookup: conditioningLookup,
                initialConditionedUserId: initialConditionedUserId,
                logger: logger,
                minIdentityCandidateMs: minIdentityCandidateMs,
                tuning: bargeInTuning,
                runtimeOptions: bargeInRuntimeOptions);

        ISpeakerCandidateSession? vadSpeakerSession = speaker is not null ? new SpeakerCandidateSession(speaker, timeProvider) : null;
        bool singleTalkEffective = speaker is not null && speaker.Policy.IsEnabled(SpeakerVerificationPurpose.SingleTalk);
        var speakerGate = new VadSpeakerGate(runtime, vadSpeakerSession, singleTalkEffective, logger);
        var vadIngress = new VadIngressBridge(control, stateStore, nearEnd, speakerGate, audioBuffer.Processed, captureFormat);

        int maxDeferredSamples = (int)Math.Clamp(captureFormat.SamplesFromMilliseconds(5_000), 1L, int.MaxValue);
        var captureRouter = new CaptureConversationRouter(
            runtime,
            context.TurnBoundary,
            wakeup,
            conversationView,
            startupGuard,
            vadIngress,
            nearEnd,
            logger,
            playback,
            maxDeferredSamples);

        List<IIdentityCaptureSink> identitySinks = new(1);
        IdentityCaptureFrameFactory? identityFrames = null;
        if (speaker is not null)
        {
            identitySinks.Add(new SpeakerCaptureSink(speaker, playback));
            identityFrames = new IdentityCaptureFrameFactory(speaker.Descriptor);
        }

        RenderReferenceRouter[] renderSinks = detector is { } renderDetector
            ? [new RenderReferenceRouter(
                runtime,
                renderDetector,
                aecMetrics,
                startupGuard,
                conversationView,
                nearEnd!,
                playback,
                speaker,
                context.BenchmarkProbe,
                logger)]
            : [];
        var router = new AudioFrameRouter(audioBuffer, captureRouter, logger, renderSinks, identitySinks, identityFrames);

        // --- Control Plane & Ordered Lifecycle Participants (0 Bind*) ---
        var coordinator = new TurnCoordinator(
            runtime,
            activeTurn,
            events,
            userSlots,
            backgroundDelivery,
            recognition,
            responses,
            playback,
            startupGuard,
            echoGuard,
            candidates,
            vadIngress,
            captureRouter,
            speakerGate,
            journal,
            options,
            voiceprintMode,
            nearEnd,
            wakeup,
            context.BenchmarkProbe,
            logger);
        var controlLoop = new ControlLoop(control, coordinator);
        ownedDisposables.Add(controlLoop);

        var participants = new List<ILifecycleParticipant>(10)
        {
            controlLoop,
            userSlots,
        };
        if (speaker is not null)
            participants.Add(new SpeakerLifecycleParticipant(speaker));
        if (wakeup is not null)
            participants.Add(new WakeupLifecycleParticipant(wakeup));
        if (detector is not null)
            participants.Add(new BargeInDetectorLifecycleParticipant(detector));
        participants.Add(playback);
        participants.Add(backgroundDelivery);
        participants.Add(coordinator);
        participants.Add(new AudioIngressParticipant(
            context.Audio,
            ownsAudioFrontend: context.Audio is SplitAssistantAudioFrontend,
            subscribeDuplexFrames: router.HasDuplexSinks && (context.Audio.SupportsRenderReference || context.Audio.SupportsIdentityCaptureTimeline),
            context.TurnBoundary,
            router,
            vadIngress));
        if (wakeup is not null)
            participants.Add(new InitialWakeModeParticipant(control));

        var lifecycle = new RuntimeLifecycleManager(eventSender, runtime, stopSignal, tasks, events, participants, logger);

        // Ownership successfully transferred to RuntimeLifecycleManager; clear catch-rollback list.
        ownedDisposables.Clear();
        eventsForCleanup = null;
        wakeup = null;

        return new VoiceAssistantRuntimeServices
        {
            Lifecycle = lifecycle,
            Events = events,
            StateStore = stateStore,
            Playback = playback,
            UserSlots = userSlots,
        };
    }
}
