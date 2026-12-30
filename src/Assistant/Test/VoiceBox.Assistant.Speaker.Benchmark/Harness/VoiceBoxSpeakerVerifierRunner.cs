using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Apm.WebRtc;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Diagnostics.Metrics;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Models;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Speaker.Benchmark.Harness;

internal static class VoiceBoxSpeakerVerifierRunner
{
    private const int SampleRate = SpeakerBenchmarkOptions.TargetSampleRate;
    private const int InferenceDrainTimeoutMs = 20_000;
    private const int EvalStrideCallbacks = 4; // 4 * 16ms = 64ms streaming evaluation cadence
    private const long PureEchoAlarmRefractorySamples = SampleRate * 2; // 2.0s refractory between independent FA alarm events

    public static VoiceAssistantSpeakerOptions CreateSpeakerOptions(SpeakerBenchmarkOptions benchmarkOptions, string registryDirectory)
    {
        float baseThreshold = benchmarkOptions.ThresholdOverride ?? VoiceAssistantSpeakerOptions.DefaultThreshold;
        var opts = new VoiceAssistantSpeakerOptions
        {
            RegistryDirectory = registryDirectory,
            Thresholds = new VoiceAssistantSpeakerThresholds(
                benchmarkOptions.WakeupThresholdOverride ?? baseThreshold,
                benchmarkOptions.BargeInThresholdOverride ?? baseThreshold,
                benchmarkOptions.SingleTalkThresholdOverride ?? baseThreshold),
            AsNormCohortPath = benchmarkOptions.CohortPath,
        };
        if (benchmarkOptions.MinimumSpeechMsOverride is > 0)
            opts.MinSpeechDuration = TimeSpan.FromMilliseconds(benchmarkOptions.MinimumSpeechMsOverride.Value);
        if (benchmarkOptions.DisableRecentOwnerPrior)
            opts.RecentSpeakerPriorWindow = TimeSpan.Zero;
        return opts;
    }

    public static SpeakerTuning CreateSpeakerTuning(SpeakerBenchmarkOptions benchmarkOptions)
        => new()
        {
            HighConfidenceThreshold = benchmarkOptions.HighConfidenceThresholdOverride,
            InferenceTimeoutMs = benchmarkOptions.InferenceTimeoutMs,
        };

    public static async Task<(SpeakerTrialResult Result, SpeakerAuthMetadata Metadata)> RunTrialAsync(
        ISpeakerService speaker,
        SpeakerBenchmarkOptions options,
        string datasetRoot,
        SpeakerOwnerEntry owner,
        string registryDirectory,
        SpeakerTrialCase trial,
        BenchmarkTrialContext? context = null,
        CancellationToken cancellationToken = default)
    {
        var wallSw = Stopwatch.StartNew();
        SpeakerVerificationPurpose purpose = ParsePurpose(trial.Purpose);
        bool isBargeIn = purpose == SpeakerVerificationPurpose.BargeInCommand;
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

        // Fresh per-trial deterministic clock, APM, and DTD instance guarantee ZERO cross-trial state bleed!
        var clock = new BenchmarkVirtualClock();
        using WebRtcApmService apm = SpeakerProfileEnrollmentRunner.CreateProductionApm();
        using var clockedAec = new ClockedAecServiceAdapter(apm, apm, clock);

        string captureDeviceId = trial.SubScenario.Contains("cross_device", StringComparison.OrdinalIgnoreCase)
            ? "WASAPI:benchmark-3dspeaker-cross-device"
            : SpeakerProfileEnrollmentRunner.DefaultCaptureDeviceId;
        SpeakerCaptureDescriptor descriptor = SpeakerProfileEnrollmentRunner.CreateBenchmarkDescriptor(captureDeviceId);
        VoiceAssistantSpeakerOptions speakerOptions = CreateSpeakerOptions(options, registryDirectory);
        SpeakerTuning speakerTuning = CreateSpeakerTuning(options);

        var purposes = new SpeakerPurposeSet(
            Wakeup: purpose == SpeakerVerificationPurpose.Wakeup,
            BargeInCommand: isBargeIn,
            SingleTalk: purpose == SpeakerVerificationPurpose.SingleTalk);

        var aecSampler = new AecMetricsSampler(clockedAec, NullLogger.Instance, clock);
        var timelineMapper = new BufferedCaptureTimelineMapper();
        var frameFactory = new SpeakerCaptureFrameFactory(descriptor);

        IStreamingSpeakerService streamingEncoder = speaker as IStreamingSpeakerService
            ?? throw new NotSupportedException($"SpeakerVerifier requires IStreamingSpeakerService (use --provider streaming), got '{speaker.GetType().Name}'.");

        using SpeakerVerifier verifier = SpeakerVerifier.Create(
            streamingEncoder,
            speakerOptions,
            purposes,
            descriptor,
            SampleRate,
            audioChannels: 1,
            NullLogger.Instance,
            clock,
            tuning: speakerTuning);

        IPlaybackBargeInDetector? detector = null;
        bool speakerCondActive = false;
        var bargeInOpts = new VoiceAssistantBargeInOptions();

        try
        {
            if (isBargeIn)
            {
                bool wantCond = options.EnableSpeakerConditionedDtd && IsSpeakerConditionedDtdContractCompatible(streamingEncoder);
                var detectorFactory = new RenderAwarePlaybackBargeInDetectorFactory(
                    bargeInOpts,
                    new WebRtcAec3DelayEstimatorFactory(),
                    NullLogger.Instance,
                    clock,
                    enableSpeakerConditioning: wantCond,
                    enableLinearAecForSpeaker: options.EnableLinearAecForSpeaker);
                detector = detectorFactory.Create();
                if (wantCond
                    && detector.SupportsSpeakerConditioning
                    && verifier.EnrolledUsers.Count > 0
                    && verifier.TryGetConditioningEmbedding(verifier.EnrolledUsers[0].UserId, out ReadOnlyMemory<float> conditioningEmbedding)
                    && conditioningEmbedding.Length == detector.SpeakerEmbeddingDimension)
                {
                    detector.SetSpeakerEmbedding(conditioningEmbedding.Span);
                    speakerCondActive = true;
                }
            }

            SpeakerAuthMetadata metadata = SpeakerAuthMetadataInspector.Inspect(speaker, verifier.Policy, options, speakerCondActive);

            verifier.Start();
            const long streamEpoch = 1;
            long sequence = 0;
            long capturePos = 0;
            long renderPos = 0;
            int callbackSamples = Math.Max(64, options.CallbackSamples);
            int apmDelay = Math.Max(0, apm.DelaySamples);
            int totalSamples = scene.TotalSamples;
            int flushSamples = apmDelay + callbackSamples;
            int totalWithFlush = totalSamples + flushSamples;

            var rawBuf = new float[callbackSamples];
            var beforeAecBuf = new float[callbackSamples];
            var afterAecBuf = new float[callbackSamples];
            var renderBuf = new float[callbackSamples];
            var qualityBatch = new ResolvedNearEndQuality[32];
            var linearScratch = new float[320];

            long postTriggerSamples = (long)WakeupSessionGate.DefaultPostTriggerEvidenceMs * SampleRate / 1000;
            long effectiveCandEnd = purpose == SpeakerVerificationPurpose.Wakeup
                ? Math.Min(totalSamples, Math.Max(scene.CandidateEndSampleExclusive, scene.OracleSpeechEndSampleExclusive + postTriggerSamples))
                : scene.CandidateEndSampleExclusive;

            SpeakerCandidateId candidateId = default;
            bool candidateOpened = false;
            bool warmupEvaluated = !isWarmSession;
            bool? warmupTurn1Matched = null;
            bool decided = false;
            bool dtdInterrupted = false;
            float earlyScore = float.NaN;
            double? ttvMs = null;
            double? ttvE2eMs = null;
            double? ttrMs = null;
            SpeakerVerificationResult finalResult = default;
            SpeakerVerificationDiagnosticsSnapshot diagBeforeTarget = default;

            // S5 pure-echo sliding attack + refractory-deduplicated independent alarm counter.
            var pureEchoWorstResult = default(SpeakerVerificationResult);
            bool hasPureEchoResult = false;
            bool pureEchoAnyMatched = false;
            float pureEchoMaxScore = float.NegativeInfinity;
            int pureEchoAlarmEvents = 0;
            long lastPureEchoAlarmSample = long.MinValue / 4;
            long pureEchoWindowSamples = checked(1500 * SampleRate / 1000);
            long pureEchoStrideSamples = checked(1000 * SampleRate / 1000);
            long nextPureEchoEnd = scene.CandidateStartSample + pureEchoWindowSamples;
            long lastProcessedEnd = 0;

            int callbackIdx = 0;
            for (int offset = 0; offset < totalWithFlush; offset += callbackSamples)
            {
                cancellationToken.ThrowIfCancellationRequested();
                int len = Math.Min(callbackSamples, totalWithFlush - offset);
                rawBuf.AsSpan(0, len).Clear();
                renderBuf.AsSpan(0, len).Clear();

                if (offset < totalSamples)
                {
                    int avail = Math.Min(len, totalSamples - offset);
                    scene.Microphone.AsSpan(offset, avail).CopyTo(rawBuf);
                    scene.Render.AsSpan(offset, avail).CopyTo(renderBuf);
                }

                rawBuf.AsSpan(0, len).CopyTo(beforeAecBuf);
                rawBuf.AsSpan(0, len).CopyTo(afterAecBuf);

                bool playbackNow = scene.HasPlaybackActive && offset >= scene.PlaybackActiveStartSample && offset < scene.PlaybackActiveEndSampleExclusive;
                verifier.SetPlaybackActive(playbackNow);

                clock.AdvanceSamples(len, SampleRate);
                long start = capturePos;
                long seq = ++sequence;
                capturePos += len;
                long ts = clock.GetTimestamp();
                var range = new CaptureRange(streamEpoch, seq, seq, start, capturePos, ts);
                AudioSegment segment = AudioSegment.From(in range);
                apm.Process(afterAecBuf.AsSpan(0, len), renderBuf.AsSpan(0, len), in segment);
                BufferedCaptureOutput mapped = timelineMapper.Map(in range, len, buffered: apmDelay > 0, apmDelay, hasDiscontinuity: false);
                CaptureSignalTimeline rawTl = CaptureSignalTimeline.FromWholeBuffer(in range, len);
                var duplexTl = new DuplexCaptureTimeline(rawTl, rawTl, mapped.Timeline);

                long renStart = renderPos;
                renderPos += len;
                var renTl = new RenderSignalTimeline(streamEpoch, renStart, renderPos, RenderTimelineStatus.Valid, HasDiscontinuity: false);

                var duplex = new DuplexAudioFrame(
                    SequenceNumber: seq,
                    TimestampTicks: ts,
                    SampleRate: SampleRate,
                    Channels: 1,
                    FrameCount: (uint)len,
                    CaptureProcessed: true,
                    RenderReference: renderBuf.AsMemory(0, len),
                    CaptureRaw: rawBuf.AsMemory(0, len),
                    CaptureBeforeAec: beforeAecBuf.AsMemory(0, len),
                    CaptureAfterAec: afterAecBuf.AsMemory(0, len),
                    StreamEpoch: streamEpoch,
                    StartSample: start,
                    HasDiscontinuity: mapped.MappingReset,
                    Timeline: duplexTl,
                    RenderTimeline: renTl,
                    PlaybackGain: 1f);

                if (frameFactory.TryCreate(in duplex, out SpeakerCaptureFrame identityFrame))
                    verifier.OnSpeakerCapture(in identityFrame);

                long processedEnd = mapped.IsValid ? mapped.SourceRange.EndSampleExclusive : 0;
                if (processedEnd > lastProcessedEnd)
                    lastProcessedEnd = processedEnd;

                if (detector is not null)
                {
                    aecSampler.SampleIfDue(ts);
                    RenderDelayHint? delayHint = null;
                    if (aecSampler.TryGetLatest(out AcousticProcessingMetrics aecMetrics) && aecMetrics.TimestampTicks > 0)
                    {
                        if (aecMetrics.HasDelayMedianMs && aecMetrics.DelayMedianMs >= 0)
                            delayHint = new RenderDelayHint(aecMetrics.DelayMedianMs, aecMetrics.TimestampTicks, IsStable: true);
                        else if (aecMetrics.HasDelayMs && aecMetrics.DelayMs >= 0)
                            delayHint = new RenderDelayHint(aecMetrics.DelayMs, aecMetrics.TimestampTicks, IsStable: false);
                    }

                    bool decisionEnabled = playbackNow && processedEnd >= scene.PlaybackActiveStartSample + (long)bargeInOpts.StartupGuard.TotalMilliseconds * SampleRate / 1000;
                    bool echoLearning = playbackNow && (isPureEcho || processedEnd < scene.OracleSpeechOnsetSample);
                    _ = detector.Push(in duplex, delayHint, decisionEnabled, echoLearning, qualityObservationEnabled: playbackNow);

                    int resolvedCount;
                    while ((resolvedCount = detector.DrainResolvedQualities(qualityBatch)) > 0)
                    {
                        for (int q = 0; q < resolvedCount; q++)
                        {
                            ResolvedNearEndQuality r = qualityBatch[q];
                            if (r.EndSampleExclusive > r.StartSample)
                            {
                                verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(
                                    r.StreamEpoch,
                                    r.StartSample,
                                    r.EndSampleExclusive,
                                    r.NearEndProbability,
                                    r.IsNearEndSpeech,
                                    r.IsEchoLike));
                            }
                        }
                    }

                    while (detector.TryDequeueLinearAecHop(linearScratch, out long lEpoch, out long lStart, out long lEnd, out bool converged))
                    {
                        if (playbackNow && lEnd > lStart)
                        {
                            int count = (int)Math.Min(linearScratch.Length, lEnd - lStart);
                            verifier.ObserveLinearAecAudio(lEpoch, lStart, lEnd, linearScratch.AsSpan(0, count), converged);
                        }
                    }

                    if (decisionEnabled && processedEnd >= scene.CandidateStartSample)
                    {
                        BargeInDecision dtdDec = detector.GetRecentDecision(
                            TimeSpan.FromMilliseconds(BargeInTuning.DefaultActiveNearEndWindowMs),
                            BargeInTuning.NormalizeMinDurationMs((int)bargeInOpts.MinDuration.TotalMilliseconds),
                            bargeInOpts.MinRms);
                        if (dtdDec.Action == BargeInAction.Interrupt)
                            dtdInterrupted = true;
                    }
                }

                // Deterministically settle any background prefetch or TTS competitor extraction scheduled on this frame
                // so async worker timing / JIT warmup can never change trial verdicts across execution orders!
                await DrainScheduledBackgroundWorkAsync(verifier, cancellationToken).ConfigureAwait(false);

                // Warm-session Turn 1 owner warmup before Turn 2 begins.
                if (!warmupEvaluated && processedEnd >= scene.WarmupTurnEndSampleExclusive + SampleRate / 8)
                {
                    SpeakerCandidateId warmId = verifier.NewCandidateId();
                    var warmQuery = new SpeakerEvidenceQuery(
                        SpeakerVerificationPurpose.SingleTalk,
                        streamEpoch,
                        scene.WarmupTurnStartSample,
                        scene.WarmupTurnEndSampleExclusive,
                        InputComplete: true,
                        CandidateId: warmId);
                    SpeakerVerificationResult warmRes = await EvaluateAndDrainInferenceAsync(verifier, warmQuery, cancellationToken).ConfigureAwait(false);
                    warmupTurn1Matched = warmRes.Status == SpeakerVerificationStatus.Match;
                    diagBeforeTarget = verifier.Diagnostics.Snapshot();
                    warmupEvaluated = true;
                }

                // S5 Pure Echo sliding attack evaluation across full exposure.
                if (isPureEcho)
                {
                    while (processedEnd >= nextPureEchoEnd && nextPureEchoEnd <= scene.CandidateEndSampleExclusive)
                    {
                        long winStart = Math.Max(scene.CandidateStartSample, nextPureEchoEnd - pureEchoWindowSamples);
                        SpeakerCandidateId echoCandId = verifier.NewCandidateId();
                        var echoQuery = new SpeakerEvidenceQuery(
                            SpeakerVerificationPurpose.BargeInCommand,
                            streamEpoch,
                            winStart,
                            nextPureEchoEnd,
                            InputComplete: true,
                            CandidateId: echoCandId);
                        SpeakerVerificationResult echoRes = await EvaluateAndDrainInferenceAsync(verifier, echoQuery, cancellationToken).ConfigureAwait(false);
                        if (!hasPureEchoResult || (float.IsFinite(echoRes.Score) && echoRes.Score > pureEchoMaxScore))
                        {
                            if (float.IsFinite(echoRes.Score))
                                pureEchoMaxScore = echoRes.Score;
                            if (!pureEchoAnyMatched)
                                pureEchoWorstResult = echoRes;
                            hasPureEchoResult = true;
                        }
                        if (echoRes.Status == SpeakerVerificationStatus.Match)
                        {
                            if (nextPureEchoEnd - lastPureEchoAlarmSample >= PureEchoAlarmRefractorySamples)
                            {
                                pureEchoAlarmEvents++;
                                lastPureEchoAlarmSample = nextPureEchoEnd;
                            }
                            if (!pureEchoAnyMatched)
                            {
                                pureEchoAnyMatched = true;
                                pureEchoWorstResult = echoRes;
                                hasPureEchoResult = true;
                                ttvMs = (nextPureEchoEnd - scene.CandidateStartSample) * 1000.0 / SampleRate;
                                ttvE2eMs = ttvMs;
                            }
                        }
                        verifier.Cancel(echoCandId);
                        nextPureEchoEnd += pureEchoStrideSamples;
                    }
                    callbackIdx++;
                    continue;
                }

                // Standard streaming candidate evaluation (SingleTalk, Wakeup, BargeInDoubleTalk, WarmSession Turn 2).
                bool readyToEvaluate = purpose == SpeakerVerificationPurpose.Wakeup
                    ? processedEnd >= scene.OracleSpeechEndSampleExclusive
                    : processedEnd > scene.CandidateStartSample + SampleRate / 10;

                if (!decided && warmupEvaluated && readyToEvaluate && (callbackIdx % EvalStrideCallbacks == 0 || processedEnd >= effectiveCandEnd))
                {
                    if (!candidateOpened)
                    {
                        candidateId = verifier.NewCandidateId();
                        candidateOpened = true;
                    }

                    long curEnd = Math.Min(processedEnd, effectiveCandEnd);
                    bool inputComplete = processedEnd >= effectiveCandEnd;
                    var query = new SpeakerEvidenceQuery(
                        purpose,
                        streamEpoch,
                        scene.CandidateStartSample,
                        curEnd,
                        InputComplete: inputComplete,
                        FocusStartSample: purpose == SpeakerVerificationPurpose.Wakeup ? scene.OracleSpeechOnsetSample : 0,
                        FocusEndSampleExclusive: purpose == SpeakerVerificationPurpose.Wakeup ? scene.OracleSpeechEndSampleExclusive : 0,
                        StrongUpstreamEvidence: trial.StrongUpstreamEvidence,
                        CandidateId: candidateId);

                    var evalSw = Stopwatch.StartNew();
                    SpeakerVerificationResult res = await EvaluateAndDrainInferenceAsync(verifier, query, cancellationToken).ConfigureAwait(false);
                    evalSw.Stop();

                    if (float.IsNaN(earlyScore) && res.ObservedWindows > 0 && float.IsFinite(res.Score))
                        earlyScore = res.Score;

                    if (res.IsFinal)
                    {
                        finalResult = res;
                        decided = true;
                        double audioLatencyMs = Math.Max(0, (curEnd - scene.OracleSpeechOnsetSample) * 1000.0 / SampleRate);
                        if (res.Status == SpeakerVerificationStatus.Match)
                        {
                            ttvMs = audioLatencyMs;
                            ttvE2eMs = audioLatencyMs + evalSw.Elapsed.TotalMilliseconds;
                        }
                        else if (res.Status == SpeakerVerificationStatus.Mismatch)
                        {
                            ttrMs = audioLatencyMs;
                        }
                        break;
                    }
                }

                callbackIdx++;
            }

            if (isPureEcho)
            {
                if (!hasPureEchoResult)
                {
                    SpeakerCandidateId echoCandId = verifier.NewCandidateId();
                    long fallbackEnd = Math.Min(lastProcessedEnd, Math.Max(scene.CandidateStartSample + SampleRate / 2, scene.CandidateEndSampleExclusive));
                    var fallbackQuery = new SpeakerEvidenceQuery(
                        SpeakerVerificationPurpose.BargeInCommand,
                        streamEpoch,
                        scene.CandidateStartSample,
                        Math.Max(scene.CandidateStartSample + 1, fallbackEnd),
                        InputComplete: true,
                        CandidateId: echoCandId);
                    pureEchoWorstResult = await EvaluateAndDrainInferenceAsync(verifier, fallbackQuery, cancellationToken).ConfigureAwait(false);
                    if (pureEchoWorstResult.Status == SpeakerVerificationStatus.Match)
                    {
                        pureEchoAnyMatched = true;
                        pureEchoAlarmEvents = Math.Max(1, pureEchoAlarmEvents);
                    }
                }
                finalResult = pureEchoWorstResult;
                if (float.IsNaN(earlyScore) && float.IsFinite(finalResult.Score))
                    earlyScore = finalResult.Score;
            }
            else if (!decided)
            {
                if (!candidateOpened)
                    candidateId = verifier.NewCandidateId();
                long finalEnd = lastProcessedEnd > scene.CandidateStartSample ? Math.Min(effectiveCandEnd, lastProcessedEnd) : effectiveCandEnd;
                var finalQuery = new SpeakerEvidenceQuery(
                    purpose,
                    streamEpoch,
                    scene.CandidateStartSample,
                    finalEnd,
                    InputComplete: true,
                    FocusStartSample: purpose == SpeakerVerificationPurpose.Wakeup ? scene.OracleSpeechOnsetSample : 0,
                    FocusEndSampleExclusive: purpose == SpeakerVerificationPurpose.Wakeup ? scene.OracleSpeechEndSampleExclusive : 0,
                    StrongUpstreamEvidence: trial.StrongUpstreamEvidence,
                    CandidateId: candidateId);

                var evalSw = Stopwatch.StartNew();
                finalResult = await EvaluateAndDrainInferenceAsync(verifier, finalQuery, cancellationToken).ConfigureAwait(false);
                evalSw.Stop();

                if (float.IsNaN(earlyScore) && float.IsFinite(finalResult.Score))
                    earlyScore = finalResult.Score;

                double audioLatencyMs = Math.Max(0, (finalEnd - scene.OracleSpeechOnsetSample) * 1000.0 / SampleRate);
                if (finalResult.Status == SpeakerVerificationStatus.Match)
                {
                    ttvMs = audioLatencyMs;
                    ttvE2eMs = audioLatencyMs + evalSw.Elapsed.TotalMilliseconds;
                }
                else if (finalResult.Status == SpeakerVerificationStatus.Mismatch)
                {
                    ttrMs = audioLatencyMs;
                }
            }

            SpeakerVerificationDiagnosticsSnapshot diagEnd = verifier.Diagnostics.Snapshot();
            long targetInferences = Math.Max(0, diagEnd.InferenceCompleted - diagBeforeTarget.InferenceCompleted);
            long targetLatencyTicks = Math.Max(0, diagEnd.InferenceLatencyTicks - diagBeforeTarget.InferenceLatencyTicks);
            double avgInfMs = targetInferences > 0 ? targetLatencyTicks * 1000.0 / Stopwatch.Frequency / targetInferences : diagEnd.AverageInferenceMilliseconds;
            double maxInfMs = diagEnd.MaxInferenceMilliseconds;

            await verifier.StopAsync(cancellationToken).ConfigureAwait(false);
            wallSw.Stop();

            bool accepted = isPureEcho ? pureEchoAnyMatched : finalResult.Status == SpeakerVerificationStatus.Match;
            bool gatedAccepted = isBargeIn ? (dtdInterrupted && accepted) : accepted;
            double exposedSec = Math.Max(0.1, (effectiveCandEnd - scene.CandidateStartSample) / (double)SampleRate);

            var trialResult = new SpeakerTrialResult(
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
                Status: finalResult.Status.ToString(),
                Reason: finalResult.Reason.ToString(),
                Accepted: accepted,
                FinalScore: finalResult.Score,
                EarlyScore: float.IsFinite(earlyScore) ? earlyScore : finalResult.Score,
                Threshold: finalResult.Threshold,
                RawCosineScore: SpeakerAuthMetadataInspector.ReadRawCosineScore(in finalResult),
                CompetitorScore: finalResult.CompetitorScore,
                OrthogonalOwnerScore: finalResult.OrthogonalOwnerScore,
                LogLikelihoodRatio: finalResult.LogLikelihoodRatio,
                ObservedWindows: finalResult.ObservedWindows,
                MatchedWindows: finalResult.MatchedWindows,
                RejectedWindows: finalResult.RejectedWindows,
                AmbiguousWindows: finalResult.AmbiguousWindows,
                HighConfidenceMatch: finalResult.HighConfidenceMatch,
                UsedRecentOwnerPrior: finalResult.UsedRecentSpeakerPrior,
                UsedStrongUpstreamEvidence: finalResult.UsedStrongUpstreamEvidence,
                OracleSpeechOnsetMs: scene.OracleSpeechOnsetSample * 1000.0 / SampleRate,
                ActiveSpeechDurationMs: scene.ActiveSpeechDurationMs,
                ExposedAudioSeconds: exposedSec,
                TimeToVerifyMs: ttvMs,
                TimeToVerifyEndToEndMs: ttvE2eMs,
                TimeToRejectMs: ttrMs,
                DtdTriggeredInterrupt: dtdInterrupted,
                InferencesCompleted: targetInferences,
                AverageInferenceMs: avgInfMs,
                MaxInferenceMs: maxInfMs,
                TotalWallMs: wallSw.Elapsed.TotalMilliseconds,
                Error: null,
                Tag: trial.Tag,
                Split: trial.Split,
                SourceDurationMs: trial.SourceDurationSeconds * 1000.0,
                WarmupTurn1Matched: warmupTurn1Matched,
                UpstreamDetected: isBargeIn ? dtdInterrupted : true,
                GatedAccepted: gatedAccepted,
                FalseAcceptEventCount: isPureEcho ? pureEchoAlarmEvents : (accepted && !trial.IsTargetOwner ? 1 : 0),
                PairedGroupId: trial.PairedGroupId);

            return (trialResult, metadata);
        }
        finally
        {
            detector?.Dispose();
        }
    }

    private static bool HasPendingBackgroundWork(SpeakerVerifier verifier) => verifier.HasPendingBackgroundWork;

    private static async Task DrainScheduledBackgroundWorkAsync(SpeakerVerifier verifier, CancellationToken cancellationToken)
    {
        if (!HasPendingBackgroundWork(verifier))
            return;

        using var timeoutCts = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeoutCts.CancelAfter(InferenceDrainTimeoutMs);
        while (!timeoutCts.IsCancellationRequested)
        {
            Task signal = verifier.EvidenceChanged;
            if (!HasPendingBackgroundWork(verifier))
                return;
            try
            {
                await signal.WaitAsync(TimeSpan.FromMilliseconds(5), timeoutCts.Token).ConfigureAwait(false);
            }
            catch (TimeoutException)
            {
                // Periodic re-check handles edge cases where work completes right before signal registration.
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                return;
            }
        }
    }

    private static async Task<SpeakerVerificationResult> EvaluateAndDrainInferenceAsync(
        SpeakerVerifier verifier,
        SpeakerEvidenceQuery query,
        CancellationToken cancellationToken)
    {
        using var wallTimeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        wallTimeout.CancelAfter(InferenceDrainTimeoutMs);

        for (int iter = 0; iter < 64; iter++)
        {
            Task signal = verifier.EvidenceChanged;
            SpeakerVerificationResult result = verifier.Evaluate(in query);
            if (result.IsFinal)
                return result;

            bool waitForWorker = result.Reason == SpeakerVerificationReason.WaitingForInference;
            if (!waitForWorker)
                return result;

            try
            {
                await signal.WaitAsync(wallTimeout.Token).ConfigureAwait(false);
            }
            catch (OperationCanceledException) when (!cancellationToken.IsCancellationRequested)
            {
                return result.WithInferenceTimeout();
            }
        }

        return verifier.Evaluate(in query);
    }

    internal static bool IsSpeakerConditionedDtdContractCompatible(ISpeakerService speaker)
    {
        string contractPath = Path.Combine(
            AppContext.BaseDirectory,
            "runtimes",
            "models",
            "dtd",
            "speaker-conditioned",
            "speaker_conditioned_dtd.contract.json");
        if (!File.Exists(contractPath))
            return false;
        try
        {
            using var doc = System.Text.Json.JsonDocument.Parse(File.ReadAllText(contractPath));
            System.Text.Json.JsonElement root = doc.RootElement;
            if (root.TryGetProperty("speaker_embedding_dim", out var dimEl)
                && TryReadJsonInt(dimEl, out int dim)
                && dim != speaker.EmbeddingDimension)
            {
                return false;
            }
            if (root.TryGetProperty("enrollment_window_ms", out var winEl)
                && TryReadJsonInt(winEl, out int expectedWinMs)
                && Math.Abs(expectedWinMs) > 25)
            {
                return false;
            }
            if (root.TryGetProperty("speaker_encoder_sha256", out var shaEl))
            {
                string? expectedSha = shaEl.GetString();
                if (!string.IsNullOrWhiteSpace(expectedSha) && !string.Equals(expectedSha, speaker.ModelDigest, StringComparison.OrdinalIgnoreCase))
                    return false;
            }
            if (root.TryGetProperty("speaker_encoder_id", out var idEl))
            {
                string? expectedId = idEl.GetString();
                if (!string.IsNullOrWhiteSpace(expectedId) && !string.Equals(expectedId, speaker.ModelId, StringComparison.OrdinalIgnoreCase))
                    return false;
            }
            return true;
        }
        catch
        {
            return false;
        }
    }

    private static bool TryReadJsonInt(System.Text.Json.JsonElement el, out int value)
    {
        if (el.ValueKind == System.Text.Json.JsonValueKind.Number && el.TryGetInt32(out value))
            return true;
        if (el.ValueKind == System.Text.Json.JsonValueKind.String && int.TryParse(el.GetString(), out value))
            return true;
        value = 0;
        return false;
    }

    private static SpeakerVerificationPurpose ParsePurpose(string purpose)
        => purpose switch
        {
            "Wakeup" => SpeakerVerificationPurpose.Wakeup,
            "BargeInCommand" => SpeakerVerificationPurpose.BargeInCommand,
            _ => SpeakerVerificationPurpose.SingleTalk,
        };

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
