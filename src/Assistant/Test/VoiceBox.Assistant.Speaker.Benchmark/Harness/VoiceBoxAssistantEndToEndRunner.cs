using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using Microsoft.Extensions.Options;
using VoiceBox.Apm.WebRtc;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Conversation;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Models;
using VoiceBox.Core.Onnx;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Vad.FireRed;
using VoiceBox.Vad.FireRed.Models;
using VoiceBox.Wakeup.SherpaOnnxKws;
using VoiceBox.Wakeup.SherpaOnnxKws.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

/// <summary>
/// L2 end-to-end online pipeline runner. Feeds synthesized or real duplex audio into a real
/// <see cref="VoiceAssistant"/> wired with production FireRedVAD, SherpaOnnxKws, WebRtcApmService,
/// RenderAwarePlaybackBargeInDetector, BargeInSessionCoordinator, WakeupSessionGate, VadSpeakerGate,
/// and SpeakerVerifier — using zero oracle boundaries or simulated upstream triggers.
/// </summary>
internal static class VoiceBoxAssistantEndToEndRunner
{
    private const int SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;
    private const long PureEchoRefractorySamples = SampleRate * 2;

    public static async Task<(SpeakerTrialResult Result, SpeakerAuthMetadata Metadata)> RunTrialAsync(
        IStreamingSpeakerService speaker,
        SpeakerBenchmarkOptions options,
        string datasetRoot,
        SpeakerOwnerEntry owner,
        string registryDirectory,
        SpeakerTrialCase trial,
        BenchmarkTrialContext? context = null,
        CancellationToken cancellationToken = default)
    {
        var wallSw = Stopwatch.StartNew();
        SpeakerVerificationPurpose purpose = trial.Purpose switch
        {
            "Wakeup" => SpeakerVerificationPurpose.Wakeup,
            "BargeInCommand" => SpeakerVerificationPurpose.BargeInCommand,
            _ => SpeakerVerificationPurpose.SingleTalk,
        };
        bool isBargeIn = purpose == SpeakerVerificationPurpose.BargeInCommand;
        bool isWakeup = purpose == SpeakerVerificationPurpose.Wakeup;
        bool isPureEcho = trial.Scenario == SpeakerScenarioCategory.BargeInPureEcho;
        bool isWarmSession = trial.Scenario == SpeakerScenarioCategory.WarmSessionSecurity;

        float[]? nearAudio = LoadOptional(datasetRoot, trial.NearAudioPath, context);
        float[]? warmupAudio = LoadOptional(datasetRoot, trial.WarmupOwnerAudioPath, context);
        float[]? farEndAudio = LoadOptional(datasetRoot, trial.FarEndAudioPath, context);
        float[]? realEchoMic = LoadOptional(datasetRoot, trial.RealEchoMicPath, context);
        float[]? realEchoRender = LoadOptional(datasetRoot, trial.RealEchoRenderPath, context);
        float[]? nearRir = LoadOptional(datasetRoot, trial.NearRirPath, context);
        float[]? echoRir = LoadOptional(datasetRoot, trial.EchoRirPath, context);
        float[]? pathChangeRir = LoadOptional(datasetRoot, trial.PathChangeEchoRirPath, context);
        float[]? noiseAudio = LoadOptional(datasetRoot, trial.NoiseAudioPath, context);

        SynthesizedSpeakerScene scene = AcousticSceneSynthesizer.Synthesize(
            trial,
            nearAudio,
            warmupAudio,
            farEndAudio,
            realEchoMic,
            realEchoRender,
            nearRir,
            echoRir,
            pathChangeRir,
            noiseAudio);

        var clock = new BenchmarkVirtualClock();
        using WebRtcApmService apm = SpeakerProfileEnrollmentRunner.CreateProductionApm();
        using var clockedAec = new ClockedAecServiceAdapter(apm, apm, clock);
        string captureDeviceName = trial.SubScenario.Contains("cross_device", StringComparison.OrdinalIgnoreCase)
            ? "benchmark-3dspeaker-cross-device"
            : SpeakerProfileEnrollmentRunner.DefaultCaptureDeviceName;
        using var ingress = new BenchmarkDuplexIngress(clockedAec, clock, captureDeviceName, SampleRate, channels: 1, holdPlayback: isBargeIn);

        using var fireRedVad = new FireRedVadService(Options.Create(new FireRedVadOptions
        {
            SampleRate = SampleRate,
            ChannelCount = 1,
            SampleFormat = SampleFormat.Float32,
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadCount = 1,
            SpeechThreshold = 0.55f,
            MinSilenceFrames = 35,
        }));
        using var vad = new BootstrapVadWrapper(fireRedVad);
        using var asr = new BenchmarkStubAsrService();
        using var llm = new BenchmarkStubLlmService();
        using var tts = new BenchmarkStubTtsService(holdPlayback: isBargeIn);
        IConversationSessionFactory conversationFactory = new UserConversationSessionFactory(llm, injectUserIdentity: false);

        IWakeupService? kws = isWakeup ? TryCreateRealKws(options) : null;
        bool realKwsEnabled = kws is not null;
        if (isWakeup && !realKwsEnabled)
            throw new InvalidOperationException("End-to-end Wakeup mode requires SherpaOnnxKws model files (--kws-model-dir).");

        var probe = new VoiceAssistantBenchmarkProbe();
        probe.AttachCapturePosition(ingress);

        bool wantSpeakerCondDtd = isBargeIn
            && options.EnableSpeakerConditionedDtd
            && VoiceBoxSpeakerVerifierRunner.IsSpeakerConditionedDtdContractCompatible(speaker);
        VoiceAssistantSpeakerOptions speakerOpts = VoiceBoxSpeakerVerifierRunner.CreateSpeakerOptions(options, registryDirectory);
        SpeakerTuning speakerTuning = VoiceBoxSpeakerVerifierRunner.CreateSpeakerTuning(options);

        var purposes = new SpeakerPurposeSet(Wakeup: isWakeup, BargeInCommand: isBargeIn, SingleTalk: purpose == SpeakerVerificationPurpose.SingleTalk);
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(speaker, speakerOpts, SampleRate, 1, purposes, tuning: speakerTuning);
        SpeakerAuthMetadata metadata = SpeakerAuthMetadataInspector.Inspect(
            speaker,
            policy,
            options,
            wantSpeakerCondDtd,
            realVadEnabled: true,
            realKwsEnabled: realKwsEnabled);

        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseLoggerFactory(NullLoggerFactory.Instance)
            .UseTuning(new AssistantTuning { Speaker = speakerTuning })
            .UseOptions(o =>
            {
                o.MinSentenceChars = 1;
                o.PlaybackTailBuffer = TimeSpan.Zero;
                o.PlaybackPreRoll = TimeSpan.Zero;
                o.Wakeup.EnableContinuousConversation = !isWakeup;
                o.Wakeup.IdleTimeout = TimeSpan.FromSeconds(30);
                if (isBargeIn)
                {
                    o.ListeningMinDuration = TimeSpan.Zero;
                    o.ListeningMinRms = 0;
                }
                o.Speaker.RegistryDirectory = registryDirectory;
                o.Speaker.Thresholds = speakerOpts.Thresholds;
                if (options.MinimumSpeechMsOverride is > 0)
                    o.Speaker.MinSpeechDuration = TimeSpan.FromMilliseconds(options.MinimumSpeechMsOverride.Value);
                if (options.DisableRecentOwnerPrior)
                    o.Speaker.RecentSpeakerPriorWindow = TimeSpan.Zero;
                o.Speaker.AsNormCohortPath = options.CohortPath;
            })
            .UseAudio(ingress)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(conversationFactory)
            .UseTts(tts)
            .AddAcousticMetrics(clockedAec)
            .AddSpeakerVerification(speaker);

        if (isBargeIn)
        {
            builder.AddBargeIn(new WebRtcAec3DelayEstimatorFactory(), b =>
            {
                if (!wantSpeakerCondDtd)
                    b.DtdModel.ModelPath = Path.Combine(AppContext.BaseDirectory, "runtimes", "models", "dtd", "render-aware", "render_aware_dtd.onnx");
            });
        }
        if (kws is not null)
            builder.AddWakeup(kws);

        int rawKwsHits = 0;
        if (kws is not null)
            kws.WakeupDetected += (_, _) => Interlocked.Increment(ref rawKwsHits);

        int wakeupAuthCount = 0;
        long wakeupAuthSample = -1;
        int userSpokeCount = 0;
        long lastUserSpokeSample = -1;
        int bargeInAuthCount = 0;
        long firstBargeInAuthSample = -1;
        long lastBargeInAuthSample = long.MinValue / 4;
        int independentPureEchoAlarms = 0;
        bool sawDtdNearEnd = false;
        bool? warmupTurn1Matched = isWarmSession ? false : null;
        bool inWarmupPhase = isWarmSession;
        int targetTurnVadStarts = 0;
        vad.SpeechStarted += (_, _) =>
        {
            if (!Volatile.Read(ref inWarmupPhase))
                Interlocked.Increment(ref targetTurnVadStarts);
        };

        Exception? assistantFault = null;
        using VoiceAssistant assistant = builder.BuildForBenchmark(clock, probe, speakerPurposesOverride: purposes);
        assistant.Faulted += (_, args) => Volatile.Write(ref assistantFault, args.Exception);
        assistant.WakeupDetected += (_, _) =>
        {
            if (Interlocked.Increment(ref wakeupAuthCount) == 1)
                Volatile.Write(ref wakeupAuthSample, ingress.CurrentCaptureSamplePosition);
        };
        assistant.UserSpoke += (_, _) =>
        {
            if (isBargeIn && userSpokeCount == 0 && ingress.CurrentCaptureSamplePosition == 0)
                return;
            int count = Interlocked.Increment(ref userSpokeCount);
            if (isWarmSession && inWarmupPhase)
            {
                warmupTurn1Matched = true;
            }
            else
            {
                Volatile.Write(ref lastUserSpokeSample, ingress.CurrentCaptureSamplePosition);
            }
        };
        assistant.BargeInStateChanged += (_, args) =>
        {
            if (args.Stage != BargeInStage.Heard)
                return;
            long pos = ingress.CurrentCaptureSamplePosition;
            if (Interlocked.Increment(ref bargeInAuthCount) == 1)
                Volatile.Write(ref firstBargeInAuthSample, pos);
            if (isPureEcho && pos - Volatile.Read(ref lastBargeInAuthSample) >= PureEchoRefractorySamples)
            {
                Interlocked.Increment(ref independentPureEchoAlarms);
                Volatile.Write(ref lastBargeInAuthSample, pos);
            }
        };

        try
        {
            tts.BeginCase();
            await assistant.StartAsync(cancellationToken).ConfigureAwait(false);

            if (isBargeIn)
            {
                // For BargeIn trials, put VoiceAssistant into Speaking state with active playback before streaming duplex audio.
                var bootstrapAudio = new float[SampleRate * 400 / 1000];
                Array.Fill(bootstrapAudio, 0.1f);
                vad.ArmBootstrapUtterance(ingress.PeekNextBootstrapSegment(bootstrapAudio.Length), TimeSpan.FromMilliseconds(400));
                if (Volatile.Read(ref assistantFault) is { } preBootstrapFault)
                    throw new InvalidOperationException(
                        $"VoiceAssistant faulted before E2E bootstrap '{trial.TrialId}': {preBootstrapFault.Message}",
                        preBootstrapFault);
                ingress.PushBootstrapProcessedFrame(bootstrapAudio);
                var waitSw = Stopwatch.StartNew();
                while (!(assistant.State == AssistantState.Speaking && ingress.IsPlaying))
                {
                    cancellationToken.ThrowIfCancellationRequested();
                    if (Volatile.Read(ref assistantFault) is { } fault)
                        throw new InvalidOperationException($"VoiceAssistant faulted during E2E bootstrap: {fault.Message}", fault);
                    if (waitSw.Elapsed >= TimeSpan.FromSeconds(5))
                        throw new TimeoutException(
                            $"Timed out after 5.0s waiting for VoiceAssistant E2E speaking state (state={assistant.State}, isPlaying={ingress.IsPlaying}).");
                    await Task.Delay(5, cancellationToken).ConfigureAwait(false);
                }
                if (!vad.IsBootstrapConsumed)
                    throw new InvalidOperationException("E2E bootstrap utterance was not consumed before measured frames began.");
                // Reset user-spoke counter after bootstrap speaking transition (pipeline owns VAD resets).
                Interlocked.Exchange(ref userSpokeCount, 0);
            }

            int callbackSamples = Math.Max(64, options.CallbackSamples);
            int totalSamples = scene.TotalSamples;
            int tailSilence = SampleRate * 9 / 10; // 900ms trailing silence so FireRedVAD closes the utterance cleanly
            int totalWithTail = totalSamples + tailSilence;
            var rawBuf = new float[callbackSamples];
            var renBuf = new float[callbackSamples];

            for (int offset = 0; offset < totalWithTail; offset += callbackSamples)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int len = Math.Min(callbackSamples, totalWithTail - offset);
                rawBuf.AsSpan(0, len).Clear();
                renBuf.AsSpan(0, len).Clear();
                if (offset < totalSamples)
                {
                    int avail = Math.Min(len, totalSamples - offset);
                    scene.Microphone.AsSpan(offset, avail).CopyTo(rawBuf);
                    scene.Render.AsSpan(offset, avail).CopyTo(renBuf);
                }

                if (isWarmSession && inWarmupPhase && offset >= scene.CandidateStartSample - SampleRate / 4)
                {
                    // Wait for Turn 1 VAD/speaker authorization + stub reply playback to return VoiceAssistant
                    // to Idle so InputGate is open before Turn 2 begins.
                    var settleSw = Stopwatch.StartNew();
                    while (settleSw.Elapsed < TimeSpan.FromSeconds(2))
                    {
                        bool turn1Settled = warmupTurn1Matched == true || settleSw.Elapsed >= TimeSpan.FromMilliseconds(120);
                        if (assistant.State == AssistantState.Idle && !ingress.IsPlaying && turn1Settled)
                            break;
                        clock.Advance(TimeSpan.FromMilliseconds(10));
                        await Task.Delay(5, cancellationToken).ConfigureAwait(false);
                    }
                    Volatile.Write(ref inWarmupPhase, false);
                }

                if (Volatile.Read(ref assistantFault) is { } loopFault)
                    throw new InvalidOperationException($"VoiceAssistant faulted during E2E trial '{trial.TrialId}': {loopFault.Message}", loopFault);

                clock.AdvanceSamples(len, SampleRate);
                try
                {
                    ingress.PushFrame(rawBuf.AsSpan(0, len), renBuf.AsSpan(0, len));
                }
                catch (InvalidOperationException) when (Volatile.Read(ref assistantFault) is { } pushFault)
                {
                    throw new InvalidOperationException($"VoiceAssistant faulted during E2E trial '{trial.TrialId}': {pushFault.Message}", pushFault);
                }

                if (isBargeIn && offset >= scene.CandidateStartSample)
                {
                    var snap = probe.GetSnapshot();
                    if (snap.Decision.Action == BargeInAction.Interrupt || snap.Detector.LatestNearEndSpeech)
                        sawDtdNearEnd = true;
                }

                // Yield briefly so VoiceAssistant's control loop & speaker worker progress in lockstep with virtual audio!
                await Task.Yield();
                if (offset % (callbackSamples * 8) == 0)
                    await Task.Delay(2, cancellationToken).ConfigureAwait(false);

                if (isWakeup && Volatile.Read(ref wakeupAuthCount) > 0)
                    break;
                if (isBargeIn && !isPureEcho && Volatile.Read(ref bargeInAuthCount) > 0)
                    break;
                if (!isWakeup && !isBargeIn && !inWarmupPhase && Volatile.Read(ref lastUserSpokeSample) >= 0)
                    break;
            }

            // Short settle window for final speaker authorization event after utterance ends.
            await Task.Delay(80, cancellationToken).ConfigureAwait(false);
            if (Volatile.Read(ref assistantFault) is { } postSettleFault)
                throw new InvalidOperationException($"VoiceAssistant faulted during E2E trial '{trial.TrialId}': {postSettleFault.Message}", postSettleFault);
            tts.ReleaseCase();
            await assistant.StopAsync().ConfigureAwait(false);
            wallSw.Stop();

            bool accepted;
            bool upstreamDetected;
            long authSample = -1;
            string status;
            string reason;

            if (isWakeup)
            {
                upstreamDetected = Volatile.Read(ref rawKwsHits) > 0;
                accepted = Volatile.Read(ref wakeupAuthCount) > 0;
                authSample = Volatile.Read(ref wakeupAuthSample);
                status = accepted ? "Match" : (upstreamDetected ? "Mismatch" : "InsufficientEvidence");
                reason = accepted ? "E2eWakeupAuthorized" : (upstreamDetected ? "E2eWakeupSpeakerDenied" : "E2eKwsNotTriggered");
            }
            else if (isBargeIn)
            {
                accepted = Volatile.Read(ref bargeInAuthCount) > 0;
                upstreamDetected = sawDtdNearEnd || accepted;
                authSample = Volatile.Read(ref firstBargeInAuthSample);
                status = accepted ? "Match" : (upstreamDetected ? "Mismatch" : "InsufficientEvidence");
                reason = accepted ? "E2eBargeInAuthorized" : (upstreamDetected ? "E2eBargeInSpeakerDenied" : "E2eDtdNotTriggered");
            }
            else
            {
                bool sawTargetVad = Volatile.Read(ref targetTurnVadStarts) > 0;
                upstreamDetected = isWarmSession ? sawTargetVad : (sawTargetVad || vad.SawRealSpeechStart);
                accepted = Volatile.Read(ref lastUserSpokeSample) >= 0;
                authSample = Volatile.Read(ref lastUserSpokeSample);
                status = accepted ? "Match" : (upstreamDetected ? "Mismatch" : "InsufficientEvidence");
                reason = accepted ? "E2eSingleTalkAuthorized" : (upstreamDetected ? "E2eSingleTalkSpeakerDenied" : "E2eVadNotTriggered");
            }

            double? ttvMs = accepted && authSample >= 0 ? Math.Max(0, (authSample - scene.OracleSpeechOnsetSample) * 1000.0 / SampleRate) : null;
            double exposedSec = Math.Max(0.1, (scene.CandidateEndSampleExclusive - scene.CandidateStartSample) / (double)SampleRate);

            var result = new SpeakerTrialResult(
                TrialId: trial.TrialId,
                Scenario: trial.Scenario.ToString(),
                SubScenario: trial.SubScenario,
                Purpose: trial.Purpose,
                OwnerId: trial.OwnerId,
                ClusterId: trial.ClusterId,
                IsTargetOwner: trial.IsTargetOwner,
                NegativeKind: trial.NegativeKind,
                TrialCorpus: trial.TrialCorpus,
                StrongUpstreamEvidence: trial.StrongUpstreamEvidence,
                Status: status,
                Reason: reason,
                Accepted: accepted,
                FinalScore: float.NaN,
                EarlyScore: float.NaN,
                Threshold: policy.GetConfirmation(purpose).Threshold,
                RawCosineScore: float.NaN,
                CompetitorScore: float.NaN,
                OrthogonalOwnerScore: float.NaN,
                LogLikelihoodRatio: 0f,
                ObservedWindows: upstreamDetected ? 1 : 0,
                MatchedWindows: accepted ? 1 : 0,
                RejectedWindows: upstreamDetected && !accepted ? 1 : 0,
                AmbiguousWindows: 0,
                HighConfidenceMatch: false,
                UsedRecentOwnerPrior: false,
                UsedStrongUpstreamEvidence: false,
                OracleSpeechOnsetMs: scene.OracleSpeechOnsetSample * 1000.0 / SampleRate,
                ActiveSpeechDurationMs: scene.ActiveSpeechDurationMs,
                ExposedAudioSeconds: exposedSec,
                TimeToVerifyMs: ttvMs,
                TimeToVerifyEndToEndMs: ttvMs,
                TimeToRejectMs: null,
                DtdTriggeredInterrupt: isBargeIn && upstreamDetected,
                InferencesCompleted: 0,
                AverageInferenceMs: 0,
                MaxInferenceMs: 0,
                TotalWallMs: wallSw.Elapsed.TotalMilliseconds,
                Error: null,
                Tag: trial.Tag,
                Split: trial.Split,
                SourceDurationMs: trial.SourceDurationSeconds * 1000.0,
                WarmupTurn1Matched: warmupTurn1Matched,
                UpstreamDetected: upstreamDetected,
                GatedAccepted: accepted,
                FalseAcceptEventCount: isPureEcho ? independentPureEchoAlarms : (accepted && !trial.IsTargetOwner ? 1 : 0),
                PairedGroupId: trial.PairedGroupId);

            return (result, metadata);
        }
        finally
        {
            tts.ReleaseCase();
            kws?.Dispose();
        }
    }

    private static IWakeupService? TryCreateRealKws(SpeakerBenchmarkOptions options)
    {
        string? dir = BenchmarkTrialContext.ResolveKwsModelDir(options);
        if (string.IsNullOrWhiteSpace(dir))
            return null;

        string encoder = FindFirst(dir, "encoder-*.int8.onnx") ?? FindFirst(dir, "encoder-*.onnx") ?? string.Empty;
        string decoder = FindFirst(dir, "decoder-*.int8.onnx") ?? FindFirst(dir, "decoder-*.onnx") ?? string.Empty;
        string joiner = FindFirst(dir, "joiner-*.int8.onnx") ?? FindFirst(dir, "joiner-*.onnx") ?? string.Empty;
        string tokens = Path.Combine(dir, "tokens.txt");
        if (!File.Exists(encoder) || !File.Exists(decoder) || !File.Exists(joiner) || !File.Exists(tokens))
            return null;

        var kwsOpts = new SherpaOnnxKwsOptions
        {
            SampleRate = SampleRate,
            ChannelCount = 1,
            SampleFormat = SampleFormat.Float32,
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadCount = 1,
            EncoderModelPath = encoder,
            DecoderModelPath = decoder,
            JoinerModelPath = joiner,
            TokensFilePath = tokens,
            KeywordsScore = 1.5f,
            KeywordsThreshold = 0.20f,
            EmitImmediately = true,
        };
        kwsOpts.AddKeyword("嗨小问");
        kwsOpts.AddKeyword("你好问问");
        return new SherpaOnnxKwsService(Options.Create(kwsOpts));
    }

    private static string? FindFirst(string dir, string pattern)
        => Directory.EnumerateFiles(dir, pattern).OrderBy(static p => p, StringComparer.Ordinal).FirstOrDefault();

    private static float[]? LoadOptional(string datasetRoot, string? relPath, BenchmarkTrialContext? context)
    {
        if (context is not null)
            return context.LoadAudio(datasetRoot, relPath);
        if (string.IsNullOrWhiteSpace(relPath))
            return null;
        string full = Path.Combine(datasetRoot, relPath);
        return File.Exists(full) ? WaveAudioCodec.LoadMono(full, SampleRate).Samples : null;
    }
}
