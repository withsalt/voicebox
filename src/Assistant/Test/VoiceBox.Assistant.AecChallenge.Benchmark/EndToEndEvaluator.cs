using System.Diagnostics;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using VoiceBox.Apm.WebRtc;
using VoiceBox.Apm.WebRtc.Models;
using VoiceBox.Asr.Qwen3;
using VoiceBox.Assistant.AecChallenge.Benchmark.Adapters;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Conversation;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Core;
using VoiceBox.Core.Services.AecService;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.LlmService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.TtsService.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Speaker.Streaming;
using VoiceBox.Tts.VoxCPM;
using VoiceBox.Vad.FireRed;
using VoiceBox.Vad.FireRed.Models;

namespace VoiceBox.Assistant.AecChallenge.Benchmark;

internal sealed class EndToEndEvaluator : IDisposable
{
    /// <summary>
    /// Committed device output latency modelled by the harness, in milliseconds. Mirrors the
    /// <c>SuggestedLatency = 0.020</c> used by every shipping VoiceAssistantDemo plan.
    /// </summary>
    private const int DeviceOutputLatencyMs = 20;

    private readonly EndToEndOptions _options;
    private readonly EvaluationDatasetManifest _manifest;
    private readonly VoxCPMTtsService _synthesizer;
    private readonly Dictionary<string, TtsResult> _ttsCache = new(StringComparer.Ordinal);
    private readonly BenchmarkTimeProvider _timeProvider = new();
    private readonly WebRtcApmService _mainAec;
    private readonly BenchmarkClockedAecService _clockedMainAec;
    private readonly BenchmarkDuplexAudioIngress _audio;
    private readonly BootstrapThenRealVadService _vad;
    private readonly AudioServiceManager _services;
    private readonly BootstrapThenRealAsrService _asr;
    private readonly PreparedTtsService _tts;
    private readonly EndToEndLlmService _llm;
    private readonly IStreamingSpeakerService? _speaker;
    private bool _disposed;

    public EndToEndEvaluator(EndToEndOptions options)
    {
        _options = options;
        _manifest = EvaluationDatasetManifest.Load(options.DatasetRoot);

        _synthesizer = new VoxCPMTtsService(Options.Create(new VoxCPMTtsOptions
        {
            ModelPath = options.TtsModelPath,
            ExecutionProvider = options.TtsExecutionProvider,
            DefaultVoice = options.TtsVoice,
            DefaultSeed = 23,
            MaxTokenLength = 220,
        }));

        // Force the output format before constructing the Assistant service graph.
        int outputSampleRate = _synthesizer.OutputSampleRate;
        int outputChannels = _synthesizer.OutputChannels;
        _tts = new PreparedTtsService(outputSampleRate, outputChannels);
        _mainAec = new WebRtcApmService(Options.Create(new WebRtcApmOptions
        {
            SampleRate = EvaluationOptions.TargetSampleRate,
            ChannelCount = 1,
            EnableHighPassFilter = true,
            EnableEchoCanceller = true,
            // Noise suppression matches the shipping configuration (WebRtcApmOptions defaults to
            // true, and every VoiceAssistantDemo plan enables it). Running the benchmark with it off
            // measured a capture chain the product never uses, and it did so on the exact signal
            // class that produces every false accept in this suite: noise-bearing echo-only cases.
            EnableNoiseSuppression = true,
            // AGC2 stays off, matching the shipping plans: its adaptive gain lifts the noise floor
            // and AEC residual during quiet passages and can form a feedback loop.
            EnableAgc2 = false,
        }));
        _audio = new BenchmarkDuplexAudioIngress(_mainAec, _timeProvider, EvaluationOptions.TargetSampleRate, channels: 1)
        {
            // Match the shipping duplex configuration: SuggestedLatency 0.020 in every
            // VoiceAssistantDemo plan. Without this the harness lets a queue clear silence the
            // loudspeaker instantly, which no device can do, and ducking would take effect on audio
            // the device had already accepted.
            DeviceOutputLatencySamples =
                EvaluationOptions.TargetSampleRate * DeviceOutputLatencyMs / 1000,
            // Opt-in stress model. The shipping PortAudio/MiniAudio ClearQueue implementations
            // deliberately keep the microphone running so the barge-in utterance survives the
            // stop; this model instead records an AEC/capture-timeline break. It is off by default
            // and must be requested explicitly with --stream-restart.
            ModelStreamRestartOnClear = _options.StreamRestartOnClear,
        };
        _llm = new EndToEndLlmService();
        var vadOptions = new FireRedVadOptions
        {
            SampleRate = EvaluationOptions.TargetSampleRate,
            ChannelCount = 1,
            ExecutionProvider = options.ExecutionProvider,
            ThreadCount = 1,
            SpeechThreshold = 0.9f,
        };
        if (!string.IsNullOrWhiteSpace(options.VadModelDirectory))
        {
            vadOptions.ModelPath = Path.Combine(options.VadModelDirectory, "fireredvad_stream_vad_with_cache.onnx");
            vadOptions.CmvnPath = Path.Combine(options.VadModelDirectory, "cmvn.ark");
        }
        _vad = new BootstrapThenRealVadService(new FireRedVadService(Options.Create(vadOptions)));
        IStreamingAsrService realAsr = new Qwen3AsrService(
            Options.Create(new Qwen3AsrOptions
            {
                ModelPath = options.AsrModelPath,
                ExecutionProvider = options.ExecutionProvider,
                ForceLanguage = "Chinese",
                ChunkDuration = TimeSpan.FromSeconds(2.0),
                MaxConcurrentSessions = 2,
                MaxConcurrentInferences = 1,
            }));
        _asr = new BootstrapThenRealAsrService(realAsr);
        _clockedMainAec = new BenchmarkClockedAecService(_mainAec, _mainAec, _timeProvider);
        AudioServiceManager serviceManager = new AudioServiceManager()
            .AddService<IAudioDuplexService>(services =>
            {
                services.AddSingleton<IAudioDuplexService>(_audio);
                services.AddSingleton<IAudioRecordService>(_audio);
                services.AddSingleton<IAudioPlayService>(_audio);
                services.AddSingleton<IAcousticEchoCancellationService>(_clockedMainAec);
                services.AddSingleton<IVoiceActivityDetectionService>(_vad);
                services.AddSingleton<IStreamingAsrService>(_asr);
                services.AddSingleton<IStreamingLlmService>(_llm);
                services.AddSingleton<IStreamingTtsService>(_tts);
            });
        if (!string.IsNullOrWhiteSpace(options.SpeakerModelDir))
        {
            serviceManager.AddStreamingSpeakerService(speaker =>
            {
                speaker.ModelDirectory = options.SpeakerModelDir;
                speaker.SampleRate = EvaluationOptions.TargetSampleRate;
                speaker.ChannelCount = 1;
                speaker.SampleFormat = SampleFormat.Float32;
                speaker.ExecutionProvider = options.ExecutionProvider;
            });
        }

        _services = (AudioServiceManager)serviceManager.Build();
        _speaker = string.IsNullOrWhiteSpace(options.SpeakerModelDir)
            ? null
            : (IStreamingSpeakerService)_services.GetSpeakerService();
    }

    public async Task<EndToEndCaseResult> EvaluateAsync(PreparedEndToEndCase testCase, CancellationToken cancellationToken)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        TtsResult ttsResult = await GetTtsAsync(testCase.PromptText, cancellationToken).ConfigureAwait(false);
        _tts.BeginCase(ttsResult);
        _llm.SetResponse(testCase.PromptText);
        _asr.BeginCase();
        _vad.Reset();
        _timeProvider.Reset();

        PreparedSpeechAsset? speech = testCase.SpeechAssetId is null
            ? null
            : _manifest.SpeechAssets.Single(item => string.Equals(item.Id, testCase.SpeechAssetId, StringComparison.Ordinal));
        WaveAudio? nearSpeech = speech is null
            ? null
            : WaveAudioLoader.LoadMono(
                EvaluationDatasetManifest.ResolvePath(_options.DatasetRoot, speech.AudioPath),
                EvaluationOptions.TargetSampleRate);
        PreparedRirAsset echoRir = _manifest.RirAssets.Single(item => item.Id == testCase.EchoRirId);
        PreparedRirAsset? nearRir = testCase.NearRirId is null ? null : _manifest.RirAssets.Single(item => item.Id == testCase.NearRirId);
        PreparedNoiseAsset? noise = testCase.NoiseAssetId is null
            ? null
            : _manifest.NoiseAssets.Single(item => item.Id == testCase.NoiseAssetId);

        float[] echoRirSamples = WaveAudioLoader.LoadMono(
            EvaluationDatasetManifest.ResolvePath(_options.DatasetRoot, echoRir.Path),
            EvaluationOptions.TargetSampleRate).Samples;
        float[]? nearRirSamples = nearRir is null
            ? null
            : WaveAudioLoader.LoadMono(
                EvaluationDatasetManifest.ResolvePath(_options.DatasetRoot, nearRir.Path),
                EvaluationOptions.TargetSampleRate).Samples;
        float[]? noiseSamples = noise is null
            ? null
            : WaveAudioLoader.LoadMono(
                EvaluationDatasetManifest.ResolvePath(_options.DatasetRoot, noise.Path),
                EvaluationOptions.TargetSampleRate).Samples;

        await using var _ = new AsyncCaseCleanup(_tts);
        var probe = new VoiceAssistantBenchmarkProbe();
        probe.AttachCapturePosition(_audio);
        VoiceAssistantOptions? assistantOptions = null;
        IConversationSessionFactory conversationFactory = new UserConversationSessionFactory(_llm, injectUserIdentity: false);
        VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
            .UseOptions(o =>
            {
                ConfigureAssistantOptions(o);
                assistantOptions = o;
            })
            .UseAudio(_audio)
            .UseVad(_vad)
            .UseAsr(_asr)
            .UseConversation(conversationFactory)
            .UseTts(_tts)
            .AddAcousticMetrics(_clockedMainAec)
            .AddBargeIn(new WebRtcAec3DelayEstimatorFactory());
        if (_speaker is not null)
            builder.AddSpeakerVerification(_speaker);
        // The bootstrap VAD/ASR turn is synthetic. Only the interruption is a measured speaker trial.
        SpeakerPurposeSet? purposes = _speaker is null ? null : new SpeakerPurposeSet(Wakeup: false, BargeInCommand: true, SingleTalk: false);
        using var assistant = builder.BuildForBenchmark(_timeProvider, probe, speakerPurposesOverride: purposes);

        var terminal = new TaskCompletionSource<BargeInStateChangedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
        BargeInStateChangedEventArgs? heard = null;
        BargeInStateChangedEventArgs? timeoutAcceptance = null;
        string? recognizedFromUserSpoke = null;
        AssistantFaultedEventArgs? assistantFault = null;
        long heardSample = -1;
        bool asrTimedOut = false;
        try
        {
            assistant.BargeInStateChanged += OnValidation;
            assistant.UserSpoke += OnUserSpoke;
            assistant.Faulted += OnFaulted;
            await assistant.StartAsync(cancellationToken).ConfigureAwait(false);
            var bootstrapAudio = new float[EvaluationOptions.TargetSampleRate * 400 / 1000];
            Array.Fill(bootstrapAudio, 0.1f);
            _vad.ArmBootstrapUtterance(_audio.PeekNextBootstrapSegment(bootstrapAudio.Length), TimeSpan.FromMilliseconds(400));
            _audio.PushBootstrapProcessedFrame(bootstrapAudio);
            await WaitUntilAsync(
                () => assistant.State == AssistantState.Speaking && _audio.IsPlaying && _audio.CapturedPlaybackSampleCount > 0,
                cancellationToken).ConfigureAwait(false);
            if (!_vad.IsBootstrapConsumed)
                throw new InvalidOperationException("Bootstrap utterance was not consumed before measured frames began.");

            float[] capturedRender = await WaitForRenderAsync(ttsResult, cancellationToken).ConfigureAwait(false);
            // The scene resolves onset truth itself, so it needs the same eligibility rules the
            // product applies: nothing may be expected before the playback startup guard elapses or
            // before the minimum continuous-speech duration is available.
            AcousticSceneRenderer.RealtimeScene scene = AcousticSceneRenderer.CreateRealtime(
                testCase,
                capturedRender,
                nearSpeech?.Samples,
                echoRirSamples,
                nearRirSamples,
                noiseSamples,
                testCase.CallbackSamples,
                (int)assistantOptions!.BargeIn.StartupGuard.TotalMilliseconds,
                (int)assistantOptions.BargeIn.MinDuration.TotalMilliseconds,
                // Noise recorded in the case's own room already carries that room's acoustics;
                // convolving it again would double-reverberate it. Only geometry-less external
                // sources need spatializing.
                spatializeNoise: noise?.GeometryId is null);

            int callbackSamples = testCase.CallbackSamples;
            int quietEchoSamplesAfterClear = 0;
            for (int offset = 0; offset < scene.TotalSamples; offset += callbackSamples)
            {
                cancellationToken.ThrowIfCancellationRequested();
                long frameStarted = Stopwatch.GetTimestamp();
                int length = Math.Min(callbackSamples, scene.TotalSamples - offset);
                var renderFrame = new float[callbackSamples];
                var microphoneFrame = new float[callbackSamples];
                var echoFrame = new float[callbackSamples];
                _audio.ReadPlayback(renderFrame);
                ApplyRenderGap(testCase, offset, renderFrame);
                scene.Process(offset, renderFrame, microphoneFrame, echoFrame);

                if (_audio.PlaybackClearCapturePosition >= 0)
                {
                    double echoRms = Rms(echoFrame.AsSpan(0, length));
                    quietEchoSamplesAfterClear = echoRms < 0.001 ? quietEchoSamplesAfterClear + length : 0;
                    if (quietEchoSamplesAfterClear >= EvaluationOptions.TargetSampleRate * 60 / 1000)
                    {
                        _audio.MarkPlaybackAudibleStop(offset + length);
                    }
                }

                TimeSpan callbackPeriod = TimeSpan.FromSeconds((double)length / EvaluationOptions.TargetSampleRate);
                _timeProvider.AdvanceSamples(length, EvaluationOptions.TargetSampleRate, 1);
                // A validation timeout can become due inside the clock advance. Give the single
                // non-audio consumer its budget before the capture cursor moves on.
                await AllowInterruptionDecisionToSettleAsync(probe, callbackPeriod, cancellationToken).ConfigureAwait(false);
                // The event callbacks execute synchronously from PushFrame, so the local
                // sample cursor is an exact virtual-audio timestamp for Heard.
                _audio.PushFrame(
                    microphoneFrame.AsSpan(0, length),
                    renderFrame.AsSpan(0, length),
                    renderStatus: HasRenderGapOverlap(testCase, offset, length) ? RenderTimelineStatus.Gap : RenderTimelineStatus.Valid);
                await AllowInterruptionDecisionToSettleAsync(probe, callbackPeriod, cancellationToken).ConfigureAwait(false);
                _audio.CommitPlaybackFrame();
                if (terminal.Task.IsCompleted && _audio.PlaybackClearCapturePosition >= 0 && _audio.PlaybackAudibleStopCapturePosition >= 0)
                {
                    break;
                }
                // The real speaker worker runs on wall time. Advancing a virtual second of PCM
                // in a few milliseconds would exhaust its per-window inference budget in the harness.
                if (_speaker is not null)
                {
                    TimeSpan remaining = callbackPeriod - Stopwatch.GetElapsedTime(frameStarted);
                    if (remaining > TimeSpan.Zero)
                        await Task.Delay(remaining, cancellationToken).ConfigureAwait(false);
                }
                else if ((offset / callbackSamples) % 16 == 0)
                    await Task.Yield();
            }

            if (heard is not null && !terminal.Task.IsCompleted)
            {
                using var timeout = new CancellationTokenSource(TimeSpan.FromSeconds(_options.AsrTimeoutSeconds));
                try
                {
                    while (!terminal.Task.IsCompleted)
                    {
                        if (timeoutAcceptance is not null &&
                            (recognizedFromUserSpoke is not null || assistant.State == AssistantState.Idle))
                        {
                            // Empty/filler/echo ASR results after the stop do not emit a second
                            // validation event: the accepted stop is the only validation event
                            // and a meaningful whole-utterance result is exposed by UserSpoke.
                            terminal.TrySetResult(timeoutAcceptance);
                            break;
                        }

                        await Task.Delay(5, timeout.Token).ConfigureAwait(false);
                    }
                }
                catch (OperationCanceledException) when (
                    !cancellationToken.IsCancellationRequested &&
                    timeout.IsCancellationRequested)
                {
                    // ASR may still be decoding a long/noisy clip after the stop. Keep the
                    // case scoreable instead of turning the harness wait budget into an
                    // execution error. If the assistant never accepted the interruption, the
                    // result remains an unaccepted Heard/ASR-timeout outcome.
                    asrTimedOut = true;
                    if (timeoutAcceptance is not null)
                        terminal.TrySetResult(timeoutAcceptance);
                }
            }

            BargeInStateChangedEventArgs? outcome = terminal.Task.IsCompletedSuccessfully ? terminal.Task.Result : null;
            BargeInDecision? probeDecision = probe.GetSnapshot().AcceptedDecision;
            string recognized = recognizedFromUserSpoke ?? string.Empty;
            string reference = PreparedSpeechTranscript.ResolvePreparedReference(_manifest, testCase, speech);
            (int errors, int referenceCharacters, double? cer, bool exact) =
                ChineseTextMetrics.Compare(reference, recognized);
            // Latency reference.
            //
            // Reaction latency is measured from the earliest sample at which a correct
            // implementation is permitted to fire, which is the first point where enough continuous
            // near-end speech exists AND the playback startup guard has elapsed. The previous
            // reference was the sample at which the near-end clip was spliced into the timeline;
            // that charged the corpus recording's leading silence, the near-end RIR's propagation
            // delay and the product's own startup guard to the product as detection latency, and it
            // varied per clip in a way nothing in the report could explain.
            long latencyReference = scene.NearEndEligibleOnsetSample >= 0
                ? scene.NearEndEligibleOnsetSample
                : scene.NearEndSpeechOnsetSample;

            static double? LatencyMsFrom(long reference, long observed)
                => reference >= 0 && observed >= 0 ? (observed - reference) * 1000.0 / EvaluationOptions.TargetSampleRate : null;

            // Firing before ANY near-end energy exists is a genuine false trigger regardless of the
            // eligibility rules, so this stays anchored to the acoustic onset.
            bool earlyFalseTrigger = testCase.OracleExpectHeard &&
                                     heard is not null &&
                                     heardSample >= 0 &&
                                     scene.NearEndSpeechOnsetSample >= 0 &&
                                     heardSample < scene.NearEndSpeechOnsetSample;
            double? heardLatency = testCase.OracleExpectHeard && heard is not null && heardSample >= 0
                ? LatencyMsFrom(latencyReference, heardSample)
                : null;
            double? heardLatencyFromSpeechOnset = testCase.OracleExpectHeard && heard is not null && heardSample >= 0
                ? LatencyMsFrom(scene.NearEndSpeechOnsetSample, heardSample)
                : null;
            double? duckLatency = testCase.OracleExpectDuck ? LatencyMsFrom(latencyReference, _audio.PlaybackDuckCapturePosition) : null;
            double? stopLatency = testCase.OracleExpectPlaybackStop
                ? LatencyMsFrom(latencyReference, _audio.PlaybackClearCapturePosition)
                : null;
            double? audibleStopLatency = testCase.OracleExpectPlaybackStop
                ? LatencyMsFrom(latencyReference, _audio.PlaybackAudibleStopCapturePosition)
                : null;
            // When the user actually stops hearing the assistant at full volume. Ducking is the only
            // arm of the barge-in sequence that runs in real time, so this is the number that
            // reflects perceived responsiveness.
            double? audibleDuckLatency = testCase.OracleExpectDuck
                ? LatencyMsFrom(latencyReference, _audio.PlaybackAudibleDuckCapturePosition)
                : null;
            // When the loudspeaker stopped emitting assistant audio entirely, excluding room
            // reverberation. Later than the control-plane stop by the committed device buffer.
            double? drainCompleteLatency = testCase.OracleExpectPlaybackStop
                ? LatencyMsFrom(latencyReference, _audio.PlaybackDrainCompleteCapturePosition)
                : null;
            // The part of the tail no implementation can remove: audio the device had already
            // accepted when the stop was issued.
            double? deviceTailLatency =
                testCase.OracleExpectPlaybackStop &&
                _audio.PlaybackDrainCompleteCapturePosition >= 0 &&
                _audio.PlaybackClearCapturePosition >= 0
                    ? (_audio.PlaybackDrainCompleteCapturePosition - _audio.PlaybackClearCapturePosition) *
                      1000.0 / EvaluationOptions.TargetSampleRate
                    : null;
            double? audibleTailLatency =
                testCase.OracleExpectPlaybackStop &&
                _audio.PlaybackAudibleStopCapturePosition >= 0 &&
                _audio.PlaybackClearCapturePosition >= 0
                    ? (_audio.PlaybackAudibleStopCapturePosition - _audio.PlaybackClearCapturePosition) *
                      1000.0 / EvaluationOptions.TargetSampleRate
                    : null;

            DumpControlTraceIfRequested(testCase, probe);
            return new EndToEndCaseResult
            {
                Id = testCase.Id,
                ClusterId = testCase.ClusterId,
                Corpus = speech?.Corpus ?? "echo-only",
                SpeechAssetId = testCase.SpeechAssetId,
                ExpectedNearEnd = testCase.ExpectedNearEnd,
                Scenario = testCase.Scenario,
                GeometryId = testCase.GeometryId,
                SpeakerPolicy = testCase.SpeakerPolicy,
                ExpectHeard = testCase.OracleExpectHeard,
                ExpectDuck = testCase.OracleExpectDuck,
                ExpectAccepted = testCase.OracleExpectAccepted,
                ExpectPlaybackStop = testCase.OracleExpectPlaybackStop,
                ExpectPlaybackResume = testCase.OracleExpectPlaybackResume,
                ReferenceText = reference,
                RecognizedText = recognized,
                Heard = heard is not null,
                EarlyFalseTrigger = earlyFalseTrigger,
                Accepted = outcome?.Stage == BargeInStage.Accepted,
                Rejected = false,
                PlaybackDucked = _audio.PlaybackDuckCapturePosition >= 0,
                PlaybackStopped = _audio.PlaybackClearCapturePosition >= 0,
                PlaybackResumed = _audio.PlaybackResumeCapturePosition >= 0,
                ValidationReason = FormatValidationReason(outcome?.Reason, asrTimedOut),
                CallbackSamples = callbackSamples,
                AudioDurationMs = scene.TotalSamples * 1000.0 / EvaluationOptions.TargetSampleRate,
                HeardLatencyMs = heardLatency,
                HeardLatencyFromSpeechOnsetMs = heardLatencyFromSpeechOnset,
                DuckLatencyMs = duckLatency,
                AudibleDuckLatencyMs = audibleDuckLatency,
                StopLatencyMs = stopLatency,
                AudibleStopLatencyMs = audibleStopLatency,
                AudibleTailLatencyMs = audibleTailLatency,
                DrainCompleteLatencyMs = drainCompleteLatency,
                DeviceTailLatencyMs = deviceTailLatency,
                NearEndInsertionOnsetMs = scene.NearEndOnsetSample * 1000.0 / EvaluationOptions.TargetSampleRate,
                NearEndSpeechOnsetMs = scene.NearEndSpeechOnsetSample >= 0
                    ? scene.NearEndSpeechOnsetSample * 1000.0 / EvaluationOptions.TargetSampleRate
                    : null,
                NearEndEligibleOnsetMs = scene.NearEndEligibleOnsetSample >= 0
                    ? scene.NearEndEligibleOnsetSample * 1000.0 / EvaluationOptions.TargetSampleRate
                    : null,
                NearEndEligible = scene.NearEndEligibleOnsetSample >= 0,
                NearEndActiveDurationMs = scene.NearEndActivity.ActiveDurationMs,
                TriggerSource = heard is not null ? "NearEndWindow" : null,
                DecisionFrameCount = probeDecision?.FrameCount ?? 0,
                DecisionAcceptedFrameCount = probeDecision?.AcceptedFrameCount ?? 0,
                DecisionEchoLikeFrameCount = probeDecision?.EchoLikeFrameCount ?? 0,
                DecisionAcceptedDurationMs = probeDecision?.AcceptedDurationMs ?? 0,
                DecisionScoreDurationMs = probeDecision?.ScoreDurationMs ?? 0,
                DecisionPeakScoreDurationMs = probeDecision?.PeakScoreDurationMs ?? 0,
                CharacterErrors = errors,
                ReferenceCharacters = referenceCharacters,
                CharacterErrorRate = cer,
                ExactMatch = exact,
                EmptyRecognition = string.IsNullOrWhiteSpace(recognized),
                SignalToEchoRatioDb = testCase.SignalToEchoRatioDb,
                SignalToNoiseRatioDb = testCase.SignalToNoiseRatioDb,
                // Realized levels are reported so the requested SER can be audited against what the
                // scene actually produced, instead of being taken on trust.
                NearEndActiveLevel = scene.NearEndActiveLevel,
                EchoActiveLevel = scene.EchoActiveLevel,
                RealizedSignalToEchoRatioDb =
                    scene.NearEndActiveLevel > 1e-9 && scene.EchoActiveLevel > 1e-9
                        ? 20 * Math.Log10(scene.NearEndActiveLevel / scene.EchoActiveLevel)
                        : null,
                EchoReturnLossDb = scene.EchoReturnLossDb,
                SpeakerGain = scene.SpeakerGain,
                ClippedSampleRatio = scene.ClippedSampleRatio,
                EchoDelayMs = testCase.EchoDelayMs,
                ClockDriftPpm = testCase.ClockDriftPpm,
                FarEndNonlinear = testCase.FarEndNonlinear,
                RenderGapStartMs = testCase.RenderGapStartMs,
                RenderGapDurationMs = testCase.RenderGapDurationMs,
                EchoRirId = testCase.EchoRirId,
                NearRirId = testCase.NearRirId,
                NoiseAssetId = testCase.NoiseAssetId,
                NoiseKind = noise?.Kind,
                NoiseCorpus = noise?.Corpus,
            };
        }
        catch (OperationCanceledException) when (cancellationToken.IsCancellationRequested)
        {
            throw;
        }
        catch (Exception ex)
        {
            AssistantFaultedEventArgs? fatalFault = Volatile.Read(ref assistantFault);
            string error = fatalFault is null
                ? ex.ToString()
                : $"{fatalFault.Component}: {fatalFault.Exception}" + $"{Environment.NewLine}Subsequent exception: {ex}";
            DumpControlTraceIfRequested(testCase, probe);
            VoiceAssistantBenchmarkProbe.Snapshot errorSnapshot = probe.GetSnapshot();
            return new EndToEndCaseResult
            {
                Id = testCase.Id,
                ClusterId = testCase.ClusterId,
                Corpus = speech?.Corpus ?? "echo-only",
                SpeechAssetId = testCase.SpeechAssetId,
                ExpectedNearEnd = testCase.ExpectedNearEnd,
                Scenario = testCase.Scenario,
                GeometryId = testCase.GeometryId,
                SpeakerPolicy = testCase.SpeakerPolicy,
                ExpectHeard = testCase.OracleExpectHeard,
                ExpectDuck = testCase.OracleExpectDuck,
                ExpectAccepted = testCase.OracleExpectAccepted,
                ExpectPlaybackStop = testCase.OracleExpectPlaybackStop,
                ExpectPlaybackResume = testCase.OracleExpectPlaybackResume,
                ReferenceText = PreparedSpeechTranscript.ResolvePreparedReference(_manifest, testCase, speech),
                RecognizedText = string.Empty,
                Heard = heard is not null,
                EarlyFalseTrigger = false,
                Accepted = false,
                Rejected = false,
                PlaybackDucked = _audio.PlaybackDuckCapturePosition >= 0,
                PlaybackStopped = _audio.PlaybackClearCapturePosition >= 0,
                PlaybackResumed = _audio.PlaybackResumeCapturePosition >= 0,
                ValidationReason = "error",
                CallbackSamples = testCase.CallbackSamples,
                AudioDurationMs = 0,
                HeardLatencyMs = null,
                DuckLatencyMs = null,
                StopLatencyMs = null,
                AudibleStopLatencyMs = null,
                AudibleTailLatencyMs = null,
                TriggerSource = heard is not null ? "NearEndWindow" : null,
                DecisionFrameCount = errorSnapshot.AcceptedDecision?.FrameCount ?? 0,
                DecisionAcceptedFrameCount = errorSnapshot.AcceptedDecision?.AcceptedFrameCount ?? 0,
                DecisionEchoLikeFrameCount = errorSnapshot.AcceptedDecision?.EchoLikeFrameCount ?? 0,
                DecisionAcceptedDurationMs = errorSnapshot.AcceptedDecision?.AcceptedDurationMs ?? 0,
                DecisionScoreDurationMs = errorSnapshot.AcceptedDecision?.ScoreDurationMs ?? 0,
                DecisionPeakScoreDurationMs = errorSnapshot.AcceptedDecision?.PeakScoreDurationMs ?? 0,
                CharacterErrors = 0,
                ReferenceCharacters = 0,
                CharacterErrorRate = null,
                ExactMatch = false,
                EmptyRecognition = true,
                SignalToEchoRatioDb = testCase.SignalToEchoRatioDb,
                SignalToNoiseRatioDb = testCase.SignalToNoiseRatioDb,
                EchoDelayMs = testCase.EchoDelayMs,
                ClockDriftPpm = testCase.ClockDriftPpm,
                FarEndNonlinear = testCase.FarEndNonlinear,
                RenderGapStartMs = testCase.RenderGapStartMs,
                RenderGapDurationMs = testCase.RenderGapDurationMs,
                EchoRirId = testCase.EchoRirId,
                NearRirId = testCase.NearRirId,
                NoiseAssetId = testCase.NoiseAssetId,
                NoiseKind = noise?.Kind,
                NoiseCorpus = noise?.Corpus,
                Error = error,
            };
        }
        finally
        {
            assistant.BargeInStateChanged -= OnValidation;
            assistant.UserSpoke -= OnUserSpoke;
            assistant.Faulted -= OnFaulted;
            _tts.ReleaseCase();
            await assistant.StopAsync().ConfigureAwait(false);
        }

        void OnUserSpoke(object? sender, UserSpokeEventArgs args)
        {
            if (heard is not null)
                recognizedFromUserSpoke = args.Text;
        }

        void OnFaulted(object? sender, AssistantFaultedEventArgs args)
            => Interlocked.CompareExchange(ref assistantFault, args, null);

        void OnValidation(object? sender, BargeInStateChangedEventArgs args)
        {
            if (args.Stage == BargeInStage.Heard && heard is null)
            {
                heard = args;
                heardSample = _audio.CurrentCaptureSamplePosition;
            }
            // Accepted is the stop decision (acoustic Interrupt with KWS off, speaker Match with
            // KWS on); it is issued before any recognition text exists. The whole-utterance
            // transcript follows through UserSpoke, or the turn ends without a response. Do not
            // let the stop event make the evaluator score an empty transcript.
            if (args.Stage == BargeInStage.Accepted)
            {
                timeoutAcceptance ??= args;
                if (!testCase.OracleExpectAccepted)
                    terminal.TrySetResult(args);
            }
        }

        static void DumpControlTraceIfRequested(PreparedEndToEndCase testCase, VoiceAssistantBenchmarkProbe probe)
        {
            if (!string.Equals(Environment.GetEnvironmentVariable("VOICEBOX_BENCHMARK_TRACE"), "1", StringComparison.Ordinal))
            {
                return;
            }

            foreach (VoiceAssistantBenchmarkProbe.ControlTraceEntry entry in probe.GetControlTrace())
            {
                Console.Error.WriteLine(
                    $"[TRACE] {testCase.Id} seq={entry.Sequence} stage={entry.Stage} " +
                    $"capture={entry.CaptureSamplePosition} turn={entry.TurnId} op={entry.OperationId} " +
                    $"detail={entry.Detail ?? "-"}");
            }
        }
    }

    public EndToEndSummary Aggregate(IEnumerable<EndToEndCaseResult> cases)
        => EndToEndMetrics.Aggregate(cases);

    private async Task<TtsResult> GetTtsAsync(string prompt, CancellationToken cancellationToken)
    {
        if (_ttsCache.TryGetValue(prompt, out TtsResult? cached))
            return cached;
        TtsResult result = await _synthesizer.SynthesizeAsync(
            prompt,
            new TtsSynthesisOptions
            {
                Voice = _options.TtsVoice,
                Seed = 23,
                MaxNewFrames = 220,
            },
            cancellationToken).ConfigureAwait(false);
        _ttsCache[prompt] = result;
        return result;
    }

    private async Task<float[]> WaitForRenderAsync(TtsResult ttsResult, CancellationToken cancellationToken)
    {
        int expected = Math.Max(
            1,
            (int)Math.Round(
                ttsResult.Samples.Length /
                (double)ttsResult.Channels *
                EvaluationOptions.TargetSampleRate /
                ttsResult.SampleRate));
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(30));
        while (_audio.CapturedPlaybackSampleCount < Math.Max(320, expected - 512))
        {
            await Task.Delay(5, timeout.Token).ConfigureAwait(false);
        }
        return _audio.CopyCapturedPlayback();
    }

    private void ConfigureAssistantOptions(VoiceAssistantOptions options)
    {
        options.TtsVoice = _options.TtsVoice;
        if (_speaker is not null)
            options.Speaker.RegistryDirectory = _options.SpeakerRegistryDirectory ?? options.Speaker.RegistryDirectory;
    }

    private static void ApplyRenderGap(PreparedEndToEndCase testCase, int frameOffset, Span<float> render)
    {
        if (testCase.RenderGapStartMs is not int gapStartMs || testCase.RenderGapDurationMs <= 0)
        {
            return;
        }
        int gapStart = checked(gapStartMs * EvaluationOptions.TargetSampleRate / 1000);
        int gapEnd = checked(gapStart + testCase.RenderGapDurationMs * EvaluationOptions.TargetSampleRate / 1000);
        int localStart = Math.Max(0, gapStart - frameOffset);
        int localEnd = Math.Min(render.Length, gapEnd - frameOffset);
        if (localEnd > localStart)
            render[localStart..localEnd].Clear();
    }

    private static bool HasRenderGapOverlap(PreparedEndToEndCase testCase, int frameOffset, int frameLength)
    {
        if (testCase.RenderGapStartMs is not int gapStartMs || testCase.RenderGapDurationMs <= 0)
        {
            return false;
        }
        int gapStart = checked(gapStartMs * EvaluationOptions.TargetSampleRate / 1000);
        int gapEnd = checked(gapStart + testCase.RenderGapDurationMs * EvaluationOptions.TargetSampleRate / 1000);
        int frameEnd = checked(frameOffset + frameLength);
        return frameOffset < gapEnd && frameEnd > gapStart;
    }

    private static string? FormatValidationReason(BargeInAcceptReason? reason, bool asrTimedOut)
        => reason switch
        {
            BargeInAcceptReason.SpeakerMatch => "speaker-match",
            BargeInAcceptReason.AudioConfirmed => "audio-confirmed",
            _ => asrTimedOut ? "asr-timeout" : null,
        };

    private static double Rms(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty)
            return 0;
        double energy = 0;
        foreach (float sample in samples)
            energy += sample * sample;
        return Math.Sqrt(energy / samples.Length);
    }

    private static async Task WaitUntilAsync(Func<bool> condition, CancellationToken cancellationToken)
    {
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        timeout.CancelAfter(TimeSpan.FromSeconds(30));
        while (!condition())
            await Task.Delay(1, timeout.Token).ConfigureAwait(false);
    }

    /// <summary>
    /// Yields scheduling to the single non-audio control consumer while a real-time interruption
    /// decision is still admitted but unreduced. The dataset clock does not advance here and no
    /// PCM, DTD input, decision, threshold or gate changes; the wait only stops the harness from
    /// running virtual audio beyond the frozen callback-period budget. Exceeding two
    /// callback periods is an evaluation error instead of a silent clock advance.
    /// </summary>
    private static async Task AllowInterruptionDecisionToSettleAsync(
        VoiceAssistantBenchmarkProbe probe,
        TimeSpan callbackPeriod,
        CancellationToken cancellationToken)
    {
        if (probe.InterruptionAdmissionsSettled)
            return;

        TimeSpan budget = callbackPeriod + callbackPeriod;
        long started = Stopwatch.GetTimestamp();
        var spin = new SpinWait();
        while (!probe.InterruptionAdmissionsSettled)
        {
            if (Stopwatch.GetElapsedTime(started) > budget)
            {
                throw new TimeoutException(
                    "The control loop did not reduce an admitted interruption decision within " +
                    "two callback periods.");
            }

            if (spin.NextSpinWillYield)
                await Task.Delay(1, cancellationToken).ConfigureAwait(false);
            else
                spin.SpinOnce();
        }
    }

    public void Dispose()
    {
        if (_disposed)
            return;
        _disposed = true;
        _services.Dispose();
        _vad.Dispose();
        _asr.Dispose();
        _synthesizer.Dispose();
        _audio.Dispose();
        _mainAec.Dispose();
    }

    private sealed class AsyncCaseCleanup : IAsyncDisposable
    {
        private readonly PreparedTtsService _tts;

        public AsyncCaseCleanup(PreparedTtsService tts) => _tts = tts;

        public ValueTask DisposeAsync()
        {
            _tts.ReleaseCase();
            return ValueTask.CompletedTask;
        }
    }
}
