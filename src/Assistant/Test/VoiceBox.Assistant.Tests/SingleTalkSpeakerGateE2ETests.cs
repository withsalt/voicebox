using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Speaker.Controllers;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Profiles;
using VoiceBox.Assistant.Capabilities.TurnBoundary.Models;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Assistant.Runtime.AudioPipeline;
using VoiceBox.Assistant.Runtime.Context;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SingleTalkSpeakerGateE2ETests
{
    [Fact]
    public async Task VadSpeakerGate_ConcurrentEvaluateCompleteAndReset_MaintainsConsistentStateWithoutExceptions()
    {
        using var control = new ControlChannel();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var verifier = new ScriptedSpeakerVerifier(TimeSpan.FromSeconds(1))
        {
            NextResult = query => SpeakerVerificationResult.Pending(0.65f, in query, SpeakerVerificationReason.WaitingForEvidence),
        };
        var session = new SpeakerCandidateSession(verifier, TimeProvider.System);
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: TimeProvider.System, tasks: tasks, stopSignal: stopSignal),
            control: control,
            stopSignal: stopSignal);
        var gate = new VadSpeakerGate(runtime, session, singleTalkEffective: true, NullLogger.Instance);
        long cursor = 0;

        using var cts = new CancellationTokenSource(TimeSpan.FromSeconds(5));
        Task worker1 = Task.Run(() =>
        {
            for (int i = 0; i < 250 && !cts.IsCancellationRequested; i++)
            {
                gate.BeginCandidate(i % 2 == 0 ? SpeakerVerificationPurpose.BargeInCommand : SpeakerVerificationPurpose.SingleTalk);
                long end = Interlocked.Add(ref cursor, 1600);
                var seg = new AudioSegment(1, end - 1600, end);
                _ = gate.Evaluate(in seg);
                if (i % 50 == 0)
                    gate.CompleteInput(TimeSpan.FromMilliseconds(100));
            }
        });

        Task worker2 = Task.Run(() =>
        {
            for (int i = 0; i < 250 && !cts.IsCancellationRequested; i++)
            {
                _ = gate.HasActiveCandidate;
                _ = gate.ActivePurpose;
                _ = gate.LastDeniedStatus;
                gate.Reset();
            }
        });

        await Task.WhenAll(worker1, worker2);
        Assert.False(cts.IsCancellationRequested);
        gate.Reset();
        await tasks.CloseAndWaitForCompletionAsync();

        Assert.False(gate.HasActiveCandidate);
        Assert.Null(gate.ActivePurpose);
    }

    [Fact]
    public async Task VadSpeakerGate_CompleteInputThenReset_CancelsWaitTokenAndDropsStaleVerdict()
    {
        using var control = new ControlChannel();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var waitEntered = new TaskCompletionSource<CancellationToken>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var verifier = new WaitingSpeakerVerifier(waitEntered);
        var session = new SpeakerCandidateSession(verifier, TimeProvider.System);
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: TimeProvider.System, tasks: tasks, stopSignal: stopSignal),
            control: control,
            stopSignal: stopSignal);
        var gate = new VadSpeakerGate(runtime, session, singleTalkEffective: true, NullLogger.Instance);

        gate.BeginCandidate(SpeakerVerificationPurpose.BargeInCommand);
        var seg = new AudioSegment(1, 0, 1600);
        Assert.Equal(BargeInSpeakerGateStatus.Pending, gate.Evaluate(in seg));

        gate.CompleteInput(TimeSpan.FromMilliseconds(100));
        CancellationToken waitToken = await waitEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        gate.Reset();
        Assert.True(waitToken.IsCancellationRequested);
        await tasks.CloseAndWaitForCompletionAsync();

        Assert.False(control.TryReadCriticalForTest(out _));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, gate.LastDeniedStatus);
    }

    [Fact]
    public void VadSpeakerGate_TryConsumeVerdict_RejectsStaleGenerationAfterResetAndNewCandidate()
    {
        using var control = new ControlChannel();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var stopSignal = new AssistantStopSignal();
        var verifier = new ScriptedSpeakerVerifier(TimeSpan.FromSeconds(1))
        {
            NextResult = query => SpeakerVerificationResult.Pending(0.65f, in query, SpeakerVerificationReason.WaitingForEvidence),
        };
        var session = new SpeakerCandidateSession(verifier, TimeProvider.System);
        var runtime = TestContextFactory.CreateRuntimeContext(
            assistant: TestContextFactory.CreateAssistantContext(time: TimeProvider.System, tasks: tasks, stopSignal: stopSignal),
            control: control,
            stopSignal: stopSignal);
        var gate = new VadSpeakerGate(runtime, session, singleTalkEffective: true, NullLogger.Instance);

        long gen1 = gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        Assert.True(gen1 > 0);
        gate.Reset();

        Assert.False(gate.TryConsumeVerdict(gen1));

        long gen2 = gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        Assert.True(gen2 > gen1);
        Assert.False(gate.TryConsumeVerdict(gen1));
        Assert.True(gate.TryConsumeVerdict(gen2));
        Assert.False(gate.TryConsumeVerdict(gen2));
    }

    [Fact]
    public async Task SingleTalkSpeakerGate_NonOwnerPreviews_AreWithheldAndDiscarded_ThenOwnerTurnSucceeds()
    {
        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"voicebox-singletalk-nonowner-{Guid.NewGuid():N}");
        try
        {
            using var speakerService = new FakeSpeakerService();
            var duplex = new ControllableDuplexService();
            await Wave0TestHelpers.SeedUsersAsync(
                registryDir,
                speakerService,
                duplex,
                [(new AssistantUserProfile("owner", "Owner"), FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]))]);

            speakerService.SetCaptureEmbedding([0f, 1f, 0f, 0f]);
            var vad = new FakeVadService();
            var nonOwnerPreviewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var asr = new FakeAsrService
            {
                PreviewSnapshots = ["impostor draft 1", "impostor draft 2"],
                ResultText = "impostor final",
                StreamPreviewEmitted = nonOwnerPreviewEmitted,
            };
            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(new FakeConversationSessionFactory())
                .UseTts(new FakeTtsService())
                .AddSpeakerVerification(speakerService)
                .UseOptions(o => o.Speaker.RegistryDirectory = registryDir)
                .Build();

            var eventLock = new Lock();
            var previews = new List<string>();
            var finals = new List<string>();
            var nonOwnerReturnedIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var ownerPreviewReceived = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
            var ownerFinalReceived = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
            var ownerTurnDone = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            int turnCycle = 0;

            assistant.UserSpeaking += (_, e) =>
            {
                lock (eventLock)
                    previews.Add(e.Text);
                if (Volatile.Read(ref turnCycle) == 1)
                    ownerPreviewReceived.TrySetResult(e.Text);
            };
            assistant.UserSpoke += (_, e) =>
            {
                lock (eventLock)
                    finals.Add(e.Text);
                if (Volatile.Read(ref turnCycle) == 1)
                    ownerFinalReceived.TrySetResult(e.Text);
            };
            assistant.StateChanged += (_, e) =>
            {
                if (e.From != AssistantState.Idle && e.To == AssistantState.Idle)
                {
                    if (Volatile.Read(ref turnCycle) == 0)
                        nonOwnerReturnedIdle.TrySetResult(true);
                    else
                        ownerTurnDone.TrySetResult(true);
                }
            };

            await assistant.StartAsync();

            float[] speech = Wave0TestHelpers.CreateSpeechWave(14400);
            AudioSegment nonOwnerSeg = duplex.EmitIdentityAndProcessed(speech);
            vad.EmitSpeechStarted(nonOwnerSeg);
            vad.EmitSpeaking(nonOwnerSeg, nonOwnerSeg);
            await nonOwnerPreviewEmitted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await Task.Delay(50);
            lock (eventLock)
                Assert.Empty(previews);

            vad.EmitSpeechEnded(nonOwnerSeg, TimeSpan.FromMilliseconds(900));
            await nonOwnerReturnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
            lock (eventLock)
            {
                Assert.Empty(previews);
                Assert.Empty(finals);
            }
            Assert.Equal(AssistantState.Idle, assistant.State);

            Volatile.Write(ref turnCycle, 1);
            speakerService.SetCaptureEmbedding([1f, 0f, 0f, 0f]);
            asr.PreviewSnapshots = ["owner draft"];
            asr.ResultText = "owner final";
            asr.StreamPreviewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            AudioSegment ownerSeg = duplex.EmitIdentityAndProcessed(speech);
            vad.EmitSpeechStarted(ownerSeg);
            vad.EmitSpeaking(ownerSeg, ownerSeg);
            float[] ownerContinuation = Wave0TestHelpers.CreateSpeechWave(1600);
            AudioSegment ownerRunning = ownerSeg;
            for (int attempt = 0; attempt < 20 && !ownerPreviewReceived.Task.IsCompleted; attempt++)
            {
                AudioSegment contSeg = duplex.EmitIdentityAndProcessed(ownerContinuation);
                ownerRunning = new AudioSegment(contSeg.StreamEpoch, ownerRunning.StartSample, contSeg.EndSampleExclusive);
                vad.EmitSpeaking(ownerRunning, contSeg);
                await Task.WhenAny(ownerPreviewReceived.Task, Task.Delay(25));
            }
            string ownerPreview = await ownerPreviewReceived.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal("owner draft", ownerPreview);

            vad.EmitSpeechEnded(ownerRunning, TimeSpan.FromMilliseconds(900));
            string ownerFinal = await ownerFinalReceived.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal("owner final", ownerFinal);
            await ownerTurnDone.Task.WaitAsync(TimeSpan.FromSeconds(5));
            lock (eventLock)
            {
                Assert.Equal(["owner draft"], previews);
                Assert.Equal(["owner final"], finals);
            }

            await assistant.StopAsync();
        }
        finally
        {
            Wave0TestHelpers.DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task SingleTalkSpeakerGate_OwnerPreviews_BufferedWhilePending_FlushedOnAuthorizeAndOrderedBeforeUserSpoke()
    {
        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"voicebox-singletalk-owner-{Guid.NewGuid():N}");
        try
        {
            var extractEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseExtract = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            using var speakerService = new GatedFakeSpeakerService(extractEntered, releaseExtract);
            var duplex = new ControllableDuplexService();
            await Wave0TestHelpers.SeedUsersAsync(
                registryDir,
                speakerService,
                duplex,
                [(new AssistantUserProfile("owner", "Owner"), FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]))]);

            var vad = new FakeVadService();
            var previewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var asr = new FakeAsrService
            {
                PreviewSnapshots = ["草稿一", "草稿二"],
                ResultText = "最终文本",
                StreamPreviewEmitted = previewEmitted,
            };
            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(new FakeConversationSessionFactory())
                .UseTts(new FakeTtsService())
                .AddSpeakerVerification(speakerService)
                .UseOptions(o => o.Speaker.RegistryDirectory = registryDir)
                .Build();

            var orderedEvents = new List<string>();
            var previewPublished = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
            var finalPublished = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);

            assistant.UserSpeaking += (_, e) =>
            {
                lock (orderedEvents)
                    orderedEvents.Add($"UserSpeaking:{e.Text}");
                previewPublished.TrySetResult(e.Text);
            };
            assistant.UserSpoke += (_, e) =>
            {
                lock (orderedEvents)
                    orderedEvents.Add($"UserSpoke:{e.Text}");
                finalPublished.TrySetResult(e.Text);
            };

            await assistant.StartAsync();
            try
            {
                float[] speech = Wave0TestHelpers.CreateSpeechWave(14400);
                AudioSegment speechSeg = duplex.EmitIdentityAndProcessed(speech);
                vad.EmitSpeechStarted(speechSeg);
                vad.EmitSpeaking(speechSeg, speechSeg);

                await extractEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
                await previewEmitted.Task.WaitAsync(TimeSpan.FromSeconds(5));
                await Task.Delay(50);
                Assert.False(previewPublished.Task.IsCompleted);

                releaseExtract.TrySetResult(true);
                float[] continuation = Wave0TestHelpers.CreateSpeechWave(1600);
                AudioSegment runningSeg = speechSeg;
                for (int attempt = 0; attempt < 20 && !previewPublished.Task.IsCompleted; attempt++)
                {
                    AudioSegment contSeg = duplex.EmitIdentityAndProcessed(continuation);
                    runningSeg = new AudioSegment(contSeg.StreamEpoch, runningSeg.StartSample, contSeg.EndSampleExclusive);
                    vad.EmitSpeaking(runningSeg, contSeg);
                    await Task.WhenAny(previewPublished.Task, Task.Delay(25));
                }
                string flushedPreview = await previewPublished.Task.WaitAsync(TimeSpan.FromSeconds(5));
                Assert.Equal("草稿二", flushedPreview);

                vad.EmitSpeechEnded(runningSeg, TimeSpan.FromMilliseconds(900));
                string finalText = await finalPublished.Task.WaitAsync(TimeSpan.FromSeconds(5));
                Assert.Equal("最终文本", finalText);

                string[] snapshot;
                lock (orderedEvents)
                    snapshot = orderedEvents.ToArray();
                Assert.Equal(["UserSpeaking:草稿二", "UserSpoke:最终文本"], snapshot);

                await assistant.StopAsync();
            }
            finally
            {
                releaseExtract.TrySetResult(true);
            }
        }
        finally
        {
            Wave0TestHelpers.DeleteDirectorySafe(registryDir);
        }
    }

    private static async Task<SpeakerVerificationResult> DelayUntilCancelledAsync(CancellationToken ct)
    {
        await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
        return default;
    }

    private sealed class WaitingSpeakerVerifier : Capabilities.Speaker.Contracts.ISpeakerVerifier
    {
        private readonly TaskCompletionSource<CancellationToken> _waitEntered;
        private long _nextId;

        public WaitingSpeakerVerifier(TaskCompletionSource<CancellationToken> waitEntered)
        {
            _waitEntered = waitEntered;
            using var service = new FakeSpeakerService();
            Policy = Capabilities.Speaker.Policies.SpeakerDecisionPolicy.Create(
                service,
                new Api.Configuration.VoiceAssistantSpeakerOptions(),
                16000,
                1,
                new SpeakerPurposeSet(true, true, true));
            Descriptor = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        }

        public IdentityCaptureDescriptor Descriptor { get; }
        public Capabilities.Speaker.Policies.SpeakerDecisionPolicy Policy { get; }
        public AudioRetentionRequirement RetentionRequirement => Policy.RetentionRequirement;
        public IReadOnlyList<AssistantUserProfile> EnrolledUsers { get; } = [new AssistantUserProfile("owner", "Owner")];
        public bool TryGetConditioningEmbedding(string userId, out ReadOnlyMemory<float> embedding) { embedding = default; return false; }
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void OnIdentityCapture(in IdentityCaptureFrame frame) { }
        public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _nextId));
        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
            => SpeakerVerificationResult.Pending(0.65f, in query, SpeakerVerificationReason.WaitingForEvidence);

        public Task<SpeakerVerificationResult> WaitForDecisionAsync(SpeakerEvidenceQuery query, TimeSpan timeout, CancellationToken cancellationToken = default)
        {
            _waitEntered.TrySetResult(cancellationToken);
            return DelayUntilCancelledAsync(cancellationToken);
        }

        public void Cancel(SpeakerCandidateId candidateId) { }
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromSeconds(1);
        public void Dispose() { }
    }

    private sealed class GatedFakeSpeakerService : IStreamingSpeakerService
    {
        private readonly FakeSpeakerService _inner = new();
        private readonly TaskCompletionSource<bool> _entered;
        private readonly TaskCompletionSource<bool> _release;

        public GatedFakeSpeakerService(TaskCompletionSource<bool> entered, TaskCompletionSource<bool> release)
        {
            _entered = entered;
            _release = release;
            _inner.OnProcessChunk = _ =>
            {
                _entered.TrySetResult(true);
                _release.Task.GetAwaiter().GetResult();
            };
        }

        public int EmbeddingDimension => _inner.EmbeddingDimension;
        public int SampleRate => _inner.SampleRate;
        public float Threshold => _inner.Threshold;
        public int StreamingWindowSamples => _inner.StreamingWindowSamples;
        public int StreamingHopSamples => _inner.StreamingHopSamples;
        public int FeatureDimension => _inner.FeatureDimension;
        public int FrameEmbeddingDimension => _inner.FrameEmbeddingDimension;
        public int CacheFloatCount => _inner.CacheFloatCount;
        public int FrameLengthSamples => _inner.FrameLengthSamples;
        public int FrameShiftSamples => _inner.FrameShiftSamples;
        public int StepSamples => _inner.StepSamples;
        public int StreamingChunkSamples => _inner.StreamingChunkSamples;
        public int PlaybackChunkSamples => _inner.PlaybackChunkSamples;
        public float AttentionUniformFloor => _inner.AttentionUniformFloor;
        public string? ModelId => _inner.ModelId;
        public string? ModelDigest => _inner.ModelDigest;
        public string? CohortPath => _inner.CohortPath;
        public IReadOnlyCollection<string> EnrolledSpeakers => _inner.EnrolledSpeakers;
        public event EventHandler<SpeakerEventArgs>? SpeakerVerified { add => _inner.SpeakerVerified += value; remove => _inner.SpeakerVerified -= value; }
        public IStreamingSpeakerState CreateState() => _inner.CreateState();
        public int ProcessChunk(
            ReadOnlySpan<float> pcmSamples,
            IStreamingSpeakerState state,
            StreamingSpeakerChunkOutput output,
            ReadOnlySpan<float> deviceResidualPrior = default)
            => _inner.ProcessChunk(pcmSamples, state, output, deviceResidualPrior);
        public int ProcessDualChunk(
            ReadOnlySpan<float> pcmStream0,
            IStreamingSpeakerState state0,
            ReadOnlySpan<float> pcmStream1,
            IStreamingSpeakerState state1,
            StreamingSpeakerChunkOutput output0,
            StreamingSpeakerChunkOutput output1,
            ReadOnlySpan<float> deviceResidualPrior = default)
            => _inner.ProcessDualChunk(pcmStream0, state0, pcmStream1, state1, output0, output1, deviceResidualPrior);
        public bool ProjectPooledStats(ReadOnlySpan<double> mean, ReadOnlySpan<double> std, Span<float> dstEmbedding)
            => _inner.ProjectPooledStats(mean, std, dstEmbedding);
        public float[] ExtractUtteranceEmbedding(
            ReadOnlySpan<float> pcmSamples,
            ReadOnlySpan<float> activeStepMask = default,
            ReadOnlySpan<float> deviceResidualPrior = default)
            => _inner.ExtractUtteranceEmbedding(pcmSamples, activeStepMask, deviceResidualPrior);
        public bool TryAccumulateDeviceResidual(ReadOnlySpan<float> pcmSamples, float minFrameRms, Span<double> dstResidualSum, out int frameCount)
            => _inner.TryAccumulateDeviceResidual(pcmSamples, minFrameRms, dstResidualSum, out frameCount);
        public float[] ExtractEmbedding(ReadOnlySpan<float> samples) => _inner.ExtractEmbedding(samples);
        public float CompareEmbeddings(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2) => _inner.CompareEmbeddings(embedding1, embedding2);
        public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2) => _inner.Verify(samples1, samples2);
        public void Enroll(string speakerName, ReadOnlySpan<float> samples) => _inner.Enroll(speakerName, samples);
        public bool Unenroll(string speakerName) => _inner.Unenroll(speakerName);
        public void FeedAudio(ReadOnlySpan<float> samples) => _inner.FeedAudio(samples);
        public void Reset() => _inner.Reset();
        public void Dispose() => _inner.Dispose();
    }
}
