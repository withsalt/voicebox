using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Response.Adapters;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Models;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Realtime.Buffering;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Engine;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Gates;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Pipelines;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.SpeakerService.Models;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class VadSpeakerGateConcurrencyTests
{
    [Fact]
    public async Task ConcurrentEvaluateCompleteAndReset_MaintainsConsistentStateWithoutExceptions()
    {
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using CancellationTokenSource runCts = lifecycle.BeginStandaloneRunForTest();

        using var verifier = new StubSpeakerVerifier(SpeakerVerificationStatus.Pending);
        var gate = new VadSpeakerGate(verifier, mailbox, tasks, lifecycle, NullLogger.Instance);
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
        await tasks.WaitForCompletionAsync();

        Assert.False(gate.HasActiveCandidate);
        Assert.Null(gate.ActivePurpose);
    }

    [Fact]
    public async Task CompleteInput_ResetCancelsWaitForDecisionToken_AndDropsStaleVerdict()
    {
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using CancellationTokenSource runCts = lifecycle.BeginStandaloneRunForTest();

        var waitEntered = new TaskCompletionSource<CancellationToken>(TaskCreationOptions.RunContinuationsAsynchronously);
        using var verifier = new StubSpeakerVerifier(SpeakerVerificationStatus.Pending, waitEntered: waitEntered);
        var gate = new VadSpeakerGate(verifier, mailbox, tasks, lifecycle, NullLogger.Instance);

        gate.BeginCandidate(SpeakerVerificationPurpose.BargeInCommand);
        var seg = new AudioSegment(1, 0, 1600);
        Assert.Equal(BargeInSpeakerGateStatus.Pending, gate.Evaluate(in seg));

        gate.CompleteInput(TimeSpan.FromMilliseconds(100));
        CancellationToken waitToken = await waitEntered.Task.WaitAsync(TimeSpan.FromSeconds(2));

        // Reset before the async wait resolves: must cancel waitToken (preventing re-schedule!) and submit no verdict.
        gate.Reset();
        Assert.True(waitToken.IsCancellationRequested);
        await tasks.WaitForCompletionAsync();

        Assert.False(mailbox.TryReadCriticalForTest(out _));
        Assert.Equal(SpeakerVerificationStatus.Unavailable, gate.LastDeniedStatus);
    }

    [Fact]
    public async Task Evaluate_AfterCompleteInput_PreservesInputCompleteFlag()
    {
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using CancellationTokenSource runCts = lifecycle.BeginStandaloneRunForTest();

        using var verifier = new StubSpeakerVerifier(SpeakerVerificationStatus.Pending);
        var gate = new VadSpeakerGate(verifier, mailbox, tasks, lifecycle, NullLogger.Instance);

        gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        var seg1 = new AudioSegment(1, 0, 1600);
        Assert.Equal(BargeInSpeakerGateStatus.Pending, gate.Evaluate(in seg1));
        Assert.False(verifier.LastEvaluatedQuery.InputComplete);

        gate.CompleteInput(TimeSpan.FromMilliseconds(100));
        Assert.True(verifier.LastEvaluatedQuery.InputComplete);

        // Trailing Evaluate while CompleteInput wait is active must NOT clobber InputComplete back to false.
        var seg2 = new AudioSegment(1, 1600, 3200);
        _ = gate.Evaluate(in seg2);
        Assert.True(verifier.LastEvaluatedQuery.InputComplete);

        gate.Reset();
        await tasks.WaitForCompletionAsync();
    }

    [Fact]
    public void TryConsumeVerdict_RejectsStaleGenerationAfterResetAndNewCandidate()
    {
        using var mailbox = new ControlMailbox();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using var verifier = new StubSpeakerVerifier(SpeakerVerificationStatus.Pending);
        var gate = new VadSpeakerGate(verifier, mailbox, tasks, lifecycle, NullLogger.Instance);

        long gen1 = gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        Assert.True(gen1 > 0);
        gate.Reset();

        // Stale verdict from gen1 after Reset must be rejected.
        Assert.False(gate.TryConsumeVerdict(gen1));

        // Even after a new candidate gen2 starts, gen1 must still be rejected and gen2 stays intact.
        long gen2 = gate.BeginCandidate(SpeakerVerificationPurpose.SingleTalk);
        Assert.True(gen2 > gen1);
        Assert.False(gate.TryConsumeVerdict(gen1));
        Assert.True(gate.TryConsumeVerdict(gen2));
        Assert.False(gate.TryConsumeVerdict(gen2));
    }

    [Fact]
    public async Task SingleTalkSpeakerGate_NonOwnerPreviews_AreWithheldAndDiscarded_ThenOwnerTurnSucceeds()
    {
        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"voicebox-issue13-nonowner-{Guid.NewGuid():N}");
        try
        {
            using var speakerService = new FakeSpeakerService();
            var duplex = new IdentityCapableDuplexService();
            await SaveSyntheticOwnerProfileAsync(speakerService, duplex, registryDir);

            speakerService.SetCaptureEmbedding([0f, 1f, 0f, 0f]);
            var vad = new FakeVadService();
            var nonOwnerPreviewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var asr = new FakeAsrService
            {
                PreviewSnapshots =
                [
                    "impostor draft 1",
                    "impostor draft 2",
                ],
                ResultText = "impostor final",
                StreamPreviewEmitted = nonOwnerPreviewEmitted,
            };
            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversationFactory(new FakeConversationSessionFactory())
                .UseTts(new FakeTtsService())
                .AddSpeakerVerification(speakerService)
                .UseOptions(o => o.Speaker.RegistryDirectory = registryDir)
                .Build();

            var eventLock = new object();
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

            // Utterance 1: non-owner speaks; ASR emits streaming previews while PendingSpeaker.
            float[] speech = CreateSpeechWave(14400);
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

            // Utterance 2: owner speaks next; previews and final transcript must flow normally.
            Volatile.Write(ref turnCycle, 1);
            speakerService.SetCaptureEmbedding([1f, 0f, 0f, 0f]);
            asr.PreviewSnapshots =
            [
                "owner draft",
            ];
            asr.ResultText = "owner final";
            asr.StreamPreviewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

            AudioSegment ownerSeg = duplex.EmitIdentityAndProcessed(speech);
            vad.EmitSpeechStarted(ownerSeg);
            vad.EmitSpeaking(ownerSeg, ownerSeg);
            float[] ownerContinuation = CreateSpeechWave(1600);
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
            TryDeleteDirectory(registryDir);
        }
    }

    [Fact]
    public async Task SingleTalkSpeakerGate_OwnerPreviews_BufferedWhilePending_FlushedOnAuthorizeAndOrderedBeforeUserSpoke()
    {
        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"voicebox-issue13-owner-{Guid.NewGuid():N}");
        try
        {
            var extractEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var releaseExtract = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            using var speakerService = new GatedFakeSpeakerService(extractEntered, releaseExtract);
            var duplex = new IdentityCapableDuplexService();
            await SaveSyntheticOwnerProfileAsync(speakerService, duplex, registryDir);

            var vad = new FakeVadService();
            var previewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var asr = new FakeAsrService
            {
                PreviewSnapshots =
                [
                    "草稿一",
                    "草稿二",
                ],
                ResultText = "最终文本",
                StreamPreviewEmitted = previewEmitted,
            };
            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversationFactory(new FakeConversationSessionFactory())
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
                float[] speech = CreateSpeechWave(14400);
                AudioSegment speechSeg = duplex.EmitIdentityAndProcessed(speech);
                vad.EmitSpeechStarted(speechSeg);
                vad.EmitSpeaking(speechSeg, speechSeg);

                // Both ASR streaming previews arrive while speaker verification is still PendingSpeaker.
                await extractEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
                await previewEmitted.Task.WaitAsync(TimeSpan.FromSeconds(5));
                await Task.Delay(50);
                Assert.False(previewPublished.Task.IsCompleted);

                // Release owner speaker verification and feed the next continuous speech chunk -> Authorized must
                // immediately flush ONLY the latest buffered preview ("草稿二") while still speaking.
                releaseExtract.TrySetResult(true);
                float[] continuation = CreateSpeechWave(1600);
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
            TryDeleteDirectory(registryDir);
        }
    }

    [Fact]
    public async Task SingleTalkSpeakerGate_MidUtteranceDeny_CancelsAsrImmediatelyAndIgnoresTrailingUtteranceChunks()
    {
        using var mailbox = new ControlMailbox();
        using var slots = new TurnSlots();
        var snapshots = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var gate = new InputGate();
        await using var events = new AssistantEventPublisher(this, snapshots, NullLogger.Instance, startWorker: true);

        var options = new VoiceAssistantOptions
        {
            ListeningMinDurationMs = 0,
            ListeningMinRms = 0,
        };
        var asr = new FakeAsrService
        {
            PreviewSnapshots =
            [
                "denied preview",
            ],
            ResultText = "denied final",
            StreamPreviewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously),
        };
        var vad = new FakeVadService();
        var play = new FakeAudioPlayService();
        var record = new FakeAudioRecordService();
        using var frontend = new Modules.AudioFrontend.Adapters.SplitAssistantAudioFrontend(record, play);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        var startupGuard = new PlaybackStartupGuard();
        var echoGuard = new PlaybackTextEchoGuard();
        var journal = new BargeInDecisionJournal(options.ListeningMinDurationMs, options.ListeningMinRms, audioFormat, NullLogger.Instance);
        using var userSlots = new UserSlotManager(
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("owner", "Owner")],
            borrowedDefaultSession: null,
            sessionFactory: new FakeConversationSessionFactory(),
            16000,
            1,
            snapshots,
            tasks,
            NullLogger.Instance);
        var bargeInDataPlane = new BargeInDataPlaneController(detector: null, mailbox, lifecycle);
        var audioBuffer = new AudioBuffer(16000 * 35);
        long trackCursor = 0;
        AudioSegment WriteChunk(float[] samples)
        {
            var seg = new AudioSegment(1, trackCursor, trackCursor + samples.Length);
            trackCursor += samples.Length;
            audioBuffer.Processed.Write(samples, in seg);
            return seg;
        }

        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(audioBuffer.Processed, 180, 0.03f, 16000, 1),
            new BargeInConfirmationSettings(180, 0.03f),
            null,
            snapshots);
        var recognition = new RecognitionPipeline(asr, mailbox, audioBuffer.Processed, NullLogger.Instance, slots, tasks, events);
        var conversationView = new ActiveNearEndConversationView(snapshots, candidates);
        using var playback = new SpeechPlaybackCoordinator(new FakeTtsService(), frontend.Output, startupGuard, NullLogger.Instance, options, 16000, 1);
        using var responses = new ResponseCoordinator(
            options,
            bargeInInstalled: false,
            userSlots,
            playback,
            mailbox,
            snapshots,
            slots,
            gate,
            lifecycle,
            events,
            startupGuard,
            NullLogger.Instance,
            bargeInDataPlane,
            echoGuard);

        var controllableVerifier = new ControllableSpeakerVerifier();
        var speakerGate = new VadSpeakerGate(controllableVerifier, mailbox, tasks, lifecycle, NullLogger.Instance);
        var speechIngress = new SpeechBoundaryIngress(mailbox, snapshots, options.ListeningMinDurationMs, options.ListeningMinRms, nearEnd: null, speakerGate);
        var capturePipeline = new CaptureConversationPipeline(
            audioBuffer,
            wakeup: null,
            gate,
            vad,
            conversationView,
            lifecycle,
            startupGuard,
            mailbox,
            speechIngress,
            nearEnd: null,
            NullLogger.Instance,
            tasks);

        var engine = new TurnEngine(new TurnEngineDependencies
        {
            Mailbox = mailbox,
            AudioBuffer = audioBuffer,
            StateStore = snapshots,
            Slots = slots,
            Lifecycle = lifecycle,
            Tasks = tasks,
            Events = events,
            Gate = gate,
            Recognition = recognition,
            Responses = responses,
            UserSlots = userSlots,
            Playback = playback,
            StartupGuard = startupGuard,
            EchoGuard = echoGuard,
            Candidates = candidates,
            SpeechIngress = speechIngress,
            CapturePipeline = capturePipeline,
            SpeakerGate = speakerGate,
            BargeInDataPlane = bargeInDataPlane,
            Journal = journal,
            Options = options,
            IdentityRequired = true,
            Logger = NullLogger.Instance,
        });
        mailbox.Bind(engine);
        using CancellationTokenSource runCts = lifecycle.BeginStandaloneRunForTest();
        mailbox.EnsureStarted();

        var previews = new List<string>();
        var finals = new List<string>();
        var returnedIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        events.UserSpeaking += (_, e) => previews.Add(e.Text);
        events.UserSpoke += (_, e) => finals.Add(e.Text);
        events.StateChanged += (_, e) =>
        {
            if (e.From != AssistantState.Idle && e.To == AssistantState.Idle)
                returnedIdle.TrySetResult(true);
        };

        // Start utterance while verifier returns Pending; ASR starts and buffers preview without publishing.
        AudioSegment seg1 = WriteChunk(CreateSpeechWave(1600));
        speechIngress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, seg1, seg1, TimeSpan.Zero));
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, seg1, seg1, TimeSpan.Zero));
        await asr.StreamPreviewEmitted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await events.DrainAsync();
        Assert.Empty(previews);
        Assert.Equal(AssistantState.Recognizing, snapshots.ConversationState);

        // Next chunk triggers synchronous mid-utterance Mismatch: must immediately cancel ASR (FinishCount == 0), discard preview, and return to Idle.
        controllableVerifier.NextStatus = SpeakerVerificationStatus.Mismatch;
        AudioSegment seg2 = WriteChunk(CreateSpeechWave(1600));
        var full12 = new AudioSegment(1, seg1.StartSample, seg2.EndSampleExclusive);
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, full12, seg2, TimeSpan.Zero));
        await returnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await tasks.WaitForCompletionAsync();
        await events.DrainAsync();

        Assert.Equal(1, asr.StartCount);
        Assert.Equal(1, asr.CancelCount);
        Assert.Equal(0, asr.FinishCount);
        Assert.Empty(previews);
        Assert.Empty(finals);
        Assert.Equal(AssistantState.Idle, snapshots.ConversationState);

        // Trailing chunks + OnSpeechEnded of the same rejected utterance must remain clean no-ops.
        AudioSegment seg3 = WriteChunk(CreateSpeechWave(1600));
        AudioSegment full1 = new(1, seg1.StartSample, seg3.EndSampleExclusive);
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, full1, seg3, TimeSpan.Zero));
        speechIngress.OnSpeechEnded(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, full1, AudioSegment.Empty, TimeSpan.FromMilliseconds(300)));
        await Task.Delay(50);
        await events.DrainAsync();

        Assert.Equal(1, asr.StartCount);
        Assert.Equal(0, asr.FinishCount);
        Assert.Empty(previews);
        Assert.Empty(finals);
        Assert.Equal(AssistantState.Idle, snapshots.ConversationState);

        // Turn 2: Authorized arrives BEFORE StartSessionAsync completes -> HandleRecognitionStarted must open preview once ready.
        asr.StartSessionEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        asr.StartSessionGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        asr.PreviewSnapshots =
        [
            "authorized after start",
        ];
        asr.ResultText = "authorized final";
        asr.StreamPreviewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var authorizedPreview = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        var authorizedFinal = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        events.UserSpeaking += (_, e) => authorizedPreview.TrySetResult(e.Text);
        events.UserSpoke += (_, e) => authorizedFinal.TrySetResult(e.Text);

        controllableVerifier.NextStatus = SpeakerVerificationStatus.Pending;
        AudioSegment t2Seg1 = WriteChunk(CreateSpeechWave(1600));
        speechIngress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, t2Seg1, t2Seg1, TimeSpan.Zero));
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, t2Seg1, t2Seg1, TimeSpan.Zero));
        await asr.StartSessionEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(AssistantState.Listening, snapshots.ConversationState);

        // Authorize while ASR is still Opening (IsAcceptedByControl == false), wait deterministically for Authorized commit,
        // then release ASR start so HandleRecognitionStarted opens the preview.
        controllableVerifier.NextStatus = SpeakerVerificationStatus.Match;
        AudioSegment t2Seg2 = WriteChunk(CreateSpeechWave(1600));
        AudioSegment t2Full = new(1, t2Seg1.StartSample, t2Seg2.EndSampleExclusive);
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, t2Full, t2Seg2, TimeSpan.Zero));
        Assert.True(SpinWait.SpinUntil(() => snapshots.Snapshot.Authorization == TurnAuthorizationStatus.Authorized, TimeSpan.FromSeconds(5)));
        asr.StartSessionGate.TrySetResult(true);

        string previewText = await authorizedPreview.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("authorized after start", previewText);
        speechIngress.OnSpeechEnded(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, t2Full, AudioSegment.Empty, TimeSpan.FromMilliseconds(200)));
        string finalText = await authorizedFinal.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal("authorized final", finalText);

        // Turn 3: DeniedMismatch arrives BEFORE StartSessionAsync completes -> late provider session must be cancelled with zero previews.
        var turn3ReturnedIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        events.StateChanged += (_, e) =>
        {
            if (e.From == AssistantState.Listening && e.To == AssistantState.Idle)
                turn3ReturnedIdle.TrySetResult(true);
        };
        // Wait for Turn 2 response to settle back to Idle.
        Assert.True(SpinWait.SpinUntil(() => snapshots.ConversationState == AssistantState.Idle, TimeSpan.FromSeconds(5)));

        int cancelCountBeforeTurn3 = asr.CancelCount;
        int previewCountBeforeTurn3 = previews.Count;
        asr.StartSessionEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        asr.StartSessionGate = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        asr.PreviewSnapshots =
        [
            "late denied preview",
        ];
        controllableVerifier.NextStatus = SpeakerVerificationStatus.Pending;
        AudioSegment t3Seg1 = WriteChunk(CreateSpeechWave(1600));
        speechIngress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, t3Seg1, t3Seg1, TimeSpan.Zero));
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, t3Seg1, t3Seg1, TimeSpan.Zero));
        await asr.StartSessionEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

        controllableVerifier.NextStatus = SpeakerVerificationStatus.Mismatch;
        AudioSegment t3Seg2 = WriteChunk(CreateSpeechWave(1600));
        AudioSegment t3Full = new(1, t3Seg1.StartSample, t3Seg2.EndSampleExclusive);
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, t3Full, t3Seg2, TimeSpan.Zero));
        await turn3ReturnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Release the blocked StartSessionAsync after denial: late provider session must be torn down/cancelled with zero previews.
        asr.StartSessionGate.TrySetResult(true);
        await tasks.WaitForCompletionAsync();
        await events.DrainAsync();
        speechIngress.OnSpeechEnded(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, t3Full, AudioSegment.Empty, TimeSpan.FromMilliseconds(200)));

        Assert.Equal(cancelCountBeforeTurn3 + 1, asr.CancelCount);
        Assert.Equal(previewCountBeforeTurn3, previews.Count);
        Assert.Equal(AssistantState.Idle, snapshots.ConversationState);

        // Turn 4: DeniedUnavailable settles on OnSpeechEnded -> buffered preview discarded, final discarded, clean Idle.
        var turn4ReturnedIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        events.StateChanged += (_, e) =>
        {
            if (e.From == AssistantState.Recognizing && e.To == AssistantState.Idle)
                turn4ReturnedIdle.TrySetResult(true);
        };
        int finalsBeforeTurn4 = finals.Count;
        asr.StartSessionEntered = null;
        asr.StartSessionGate = null;
        asr.PreviewSnapshots =
        [
            "unavailable preview",
        ];
        asr.ResultText = "unavailable final";
        asr.StreamPreviewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        controllableVerifier.NextStatus = SpeakerVerificationStatus.Unavailable;
        AudioSegment t4Seg1 = WriteChunk(CreateSpeechWave(1600));
        speechIngress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, t4Seg1, t4Seg1, TimeSpan.Zero));
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, t4Seg1, t4Seg1, TimeSpan.Zero));
        await asr.StreamPreviewEmitted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await events.DrainAsync();
        Assert.Equal(previewCountBeforeTurn3, previews.Count);

        speechIngress.OnSpeechEnded(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, t4Seg1, AudioSegment.Empty, TimeSpan.FromMilliseconds(200)));
        await turn4ReturnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await tasks.WaitForCompletionAsync();
        await events.DrainAsync();

        Assert.Equal(previewCountBeforeTurn3, previews.Count);
        Assert.Equal(finalsBeforeTurn4, finals.Count);
        Assert.Equal(AssistantState.Idle, snapshots.ConversationState);
        Assert.True(gate.IsOpen);

        // Turn 5 (EO-20): Authorized resolves AFTER OnSpeechEnded while a preview was buffered during PendingSpeaker ->
        // UserSpeaking must NOT be emitted after speech ended, while parked UserSpoke is delivered normally.
        int previewsBeforeTurn5 = previews.Count;
        var postEndWaitEntered = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        var postEndWaitGate = new TaskCompletionSource<SpeakerVerificationStatus>(TaskCreationOptions.RunContinuationsAsynchronously);
        var postEndFinal = new TaskCompletionSource<string>(TaskCreationOptions.RunContinuationsAsynchronously);
        events.UserSpoke += (_, e) =>
        {
            if (e.Text == "post-end final")
                postEndFinal.TrySetResult(e.Text);
        };
        controllableVerifier.NextStatus = SpeakerVerificationStatus.Pending;
        controllableVerifier.WaitEntered = postEndWaitEntered;
        controllableVerifier.WaitDecisionGate = postEndWaitGate;
        asr.PreviewSnapshots =
        [
            "post-end buffered preview",
        ];
        asr.ResultText = "post-end final";
        asr.StreamPreviewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);

        AudioSegment t5Seg1 = WriteChunk(CreateSpeechWave(1600));
        speechIngress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, t5Seg1, t5Seg1, TimeSpan.Zero));
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, t5Seg1, t5Seg1, TimeSpan.Zero));
        await asr.StreamPreviewEmitted.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await events.DrainAsync();
        Assert.Equal(previewsBeforeTurn5, previews.Count);

        int finishCountBeforeTurn5 = asr.FinishCount;
        speechIngress.OnSpeechEnded(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, t5Seg1, AudioSegment.Empty, TimeSpan.FromMilliseconds(200)));
        await postEndWaitEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(SpinWait.SpinUntil(() => asr.FinishCount > finishCountBeforeTurn5, TimeSpan.FromSeconds(5)));

        postEndWaitGate.TrySetResult(SpeakerVerificationStatus.Match);
        string deliveredPostEndFinal = await postEndFinal.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await events.DrainAsync();
        Assert.Equal("post-end final", deliveredPostEndFinal);
        Assert.Equal(previewsBeforeTurn5, previews.Count);
        Assert.True(SpinWait.SpinUntil(() => snapshots.ConversationState == AssistantState.Idle, TimeSpan.FromSeconds(5)));

        runCts.Cancel();
        await mailbox.DrainAndCloseIngressAsync();
    }

    [Fact]
    public async Task SingleTalkSpeakerGate_MidUtteranceDeny_InSingleTurnWakeupMode_ReturnsToWakeWordAndResetsVad()
    {
        using var mailbox = new ControlMailbox();
        using var slots = new TurnSlots();
        var snapshots = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var gate = new InputGate();
        await using var events = new AssistantEventPublisher(this, snapshots, NullLogger.Instance, startWorker: true);

        var options = new VoiceAssistantOptions
        {
            ContinuousConversationEnabled = false,
            ListeningMinDurationMs = 0,
            ListeningMinRms = 0,
        };
        var asr = new FakeAsrService
        {
            PreviewSnapshots =
            [
                "denied wakeup-mode preview",
            ],
            StreamPreviewEmitted = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously),
        };
        var vad = new FakeVadService();
        var wakeupService = new FakeWakeupService();
        var play = new FakeAudioPlayService();
        var record = new FakeAudioRecordService();
        using var frontend = new Modules.AudioFrontend.Adapters.SplitAssistantAudioFrontend(record, play);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        using WakeupSessionGate wakeup = WakeupSessionGate.Create(
            wakeupService,
            audioFormat,
            options,
            speakerEvidence: null,
            TimeProvider.System,
            NullLogger.Instance);
        var startupGuard = new PlaybackStartupGuard();
        var echoGuard = new PlaybackTextEchoGuard();
        var journal = new BargeInDecisionJournal(options.ListeningMinDurationMs, options.ListeningMinRms, audioFormat, NullLogger.Instance);
        using var userSlots = new UserSlotManager(
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("owner", "Owner")],
            borrowedDefaultSession: null,
            sessionFactory: new FakeConversationSessionFactory(),
            16000,
            1,
            snapshots,
            tasks,
            NullLogger.Instance);
        var bargeInDataPlane = new BargeInDataPlaneController(detector: null, mailbox, lifecycle);
        var audioBuffer = new AudioBuffer(16000 * 35);
        var candidates = new SpeechCandidateOwner(
            new BargeInDetector(audioBuffer.Processed, 180, 0.03f, 16000, 1),
            new BargeInConfirmationSettings(180, 0.03f),
            null,
            snapshots);
        var recognition = new RecognitionPipeline(asr, mailbox, audioBuffer.Processed, NullLogger.Instance, slots, tasks, events);
        var conversationView = new ActiveNearEndConversationView(snapshots, candidates);
        using var playback = new SpeechPlaybackCoordinator(new FakeTtsService(), frontend.Output, startupGuard, NullLogger.Instance, options, 16000, 1);
        using var responses = new ResponseCoordinator(
            options,
            bargeInInstalled: false,
            userSlots,
            playback,
            mailbox,
            snapshots,
            slots,
            gate,
            lifecycle,
            events,
            startupGuard,
            NullLogger.Instance,
            bargeInDataPlane,
            echoGuard);

        var controllableVerifier = new ControllableSpeakerVerifier();
        var speakerGate = new VadSpeakerGate(controllableVerifier, mailbox, tasks, lifecycle, NullLogger.Instance);
        var speechIngress = new SpeechBoundaryIngress(mailbox, snapshots, options.ListeningMinDurationMs, options.ListeningMinRms, nearEnd: null, speakerGate);
        var capturePipeline = new CaptureConversationPipeline(
            audioBuffer,
            wakeup,
            gate,
            vad,
            conversationView,
            lifecycle,
            startupGuard,
            mailbox,
            speechIngress,
            nearEnd: null,
            NullLogger.Instance,
            tasks);

        var engine = new TurnEngine(new TurnEngineDependencies
        {
            Mailbox = mailbox,
            AudioBuffer = audioBuffer,
            StateStore = snapshots,
            Slots = slots,
            Lifecycle = lifecycle,
            Tasks = tasks,
            Events = events,
            Gate = gate,
            Recognition = recognition,
            Responses = responses,
            UserSlots = userSlots,
            Playback = playback,
            StartupGuard = startupGuard,
            EchoGuard = echoGuard,
            Candidates = candidates,
            SpeechIngress = speechIngress,
            CapturePipeline = capturePipeline,
            SpeakerGate = speakerGate,
            BargeInDataPlane = bargeInDataPlane,
            Journal = journal,
            Options = options,
            IdentityRequired = true,
            Logger = NullLogger.Instance,
            Wakeup = wakeup,
        });
        mailbox.Bind(engine);
        using CancellationTokenSource runCts = lifecycle.BeginStandaloneRunForTest();
        mailbox.EnsureStarted();

        // Enter active conversation mode via initial wake word (without consuming replay speech).
        wakeup.Start();
        wakeupService.EmitOnNextFeed = true;
        float[] wakeWave = CreateSpeechWave(1600);
        var wakeRange = new CaptureRange(1, 1, 1, 0, 1600, 1);
        var wakeSeg = AudioSegment.From(in wakeRange);
        audioBuffer.Processed.Write(wakeWave, in wakeSeg);
        var wakeFrame = new ProcessedCaptureFrame(wakeRange, 16000, 1, wakeWave, DelaySamples: 0, HasDiscontinuity: false);
        _ = wakeup.OnAudio(in wakeFrame);
        snapshots.Publish(snapshots.Snapshot with
        {
            WakeMode = AssistantWakeMode.ContinuousConversation,
        });

        var returnedToWakeWord = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        events.WakeModeChanged += (_, e) =>
        {
            if (e.From == AssistantWakeMode.ContinuousConversation && e.To == AssistantWakeMode.WaitingForWakeWord)
                returnedToWakeWord.TrySetResult(true);
        };

        int resetsBeforeDeny = vad.ResetCount;
        controllableVerifier.NextStatus = SpeakerVerificationStatus.Pending;
        var chunk1Seg = new AudioSegment(1, 1600, 3200);
        audioBuffer.Processed.Write(CreateSpeechWave(1600), in chunk1Seg);
        speechIngress.OnSpeechStarted(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, chunk1Seg, chunk1Seg, TimeSpan.Zero));
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, chunk1Seg, chunk1Seg, TimeSpan.Zero));
        await asr.StreamPreviewEmitted.Task.WaitAsync(TimeSpan.FromSeconds(5));

        controllableVerifier.NextStatus = SpeakerVerificationStatus.Mismatch;
        var chunk2Seg = new AudioSegment(1, 3200, 4800);
        audioBuffer.Processed.Write(CreateSpeechWave(1600), in chunk2Seg);
        speechIngress.OnSpeaking(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, new AudioSegment(1, 1600, 4800), chunk2Seg, TimeSpan.Zero));

        await returnedToWakeWord.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await tasks.WaitForCompletionAsync();
        await events.DrainAsync();

        Assert.Equal(AssistantState.Idle, snapshots.ConversationState);
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, snapshots.Snapshot.WakeMode);
        Assert.True(vad.ResetCount > resetsBeforeDeny);
        Assert.Equal(1, asr.CancelCount);

        runCts.Cancel();
        await mailbox.DrainAndCloseIngressAsync();
    }

    private sealed class StubSpeakerVerifier : ISpeakerVerifier
    {
        private readonly SpeakerVerificationStatus _syncStatus;
        private readonly TaskCompletionSource<CancellationToken>? _waitEntered;
        private long _candidateId;

        public StubSpeakerVerifier(SpeakerVerificationStatus syncStatus, TaskCompletionSource<CancellationToken>? waitEntered = null)
        {
            _syncStatus = syncStatus;
            _waitEntered = waitEntered;
            using var service = new FakeSpeakerService();
            var options = new VoiceAssistantSpeakerOptions();
            Policy = SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, true, true));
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
        public SpeakerEvidenceQuery LastEvaluatedQuery { get; private set; }
        public void Start() { }
        public Task StopAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void SetPlaybackActive(bool active) { }
        public void OnSpeakerCapture(in SpeakerCaptureFrame frame) { }
        public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _candidateId));
        public void Cancel(SpeakerCandidateId candidateId) { }
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromSeconds(2);
        public void Dispose() { }

        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
        {
            LastEvaluatedQuery = query;
            return _syncStatus == SpeakerVerificationStatus.Pending
                ? SpeakerVerificationResult.Pending(0.65f, in query, SpeakerVerificationReason.WaitingForInference)
                : new SpeakerVerificationResult(_syncStatus, 0.9f, 0.65f, query.StreamEpoch, query.CandidateStartSample, query.CandidateEndSampleExclusive, SpeakerVerificationReason.None, MatchedUserId: _syncStatus == SpeakerVerificationStatus.Match ? "owner" : null);
        }

        public async Task<SpeakerVerificationResult> WaitForDecisionAsync(
            SpeakerEvidenceQuery query,
            TimeSpan timeout,
            CancellationToken cancellationToken = default)
        {
            _waitEntered?.TrySetResult(cancellationToken);
            if (_waitEntered is not null)
                await Task.Delay(Timeout.InfiniteTimeSpan, cancellationToken).ConfigureAwait(false);
            return new SpeakerVerificationResult(
                SpeakerVerificationStatus.Match,
                0.9f,
                0.65f,
                query.StreamEpoch,
                query.CandidateStartSample,
                query.CandidateEndSampleExclusive,
                SpeakerVerificationReason.None,
                MatchedUserId: "owner");
        }
    }

    private static float[] CreateSpeechWave(int length) => Enumerable.Range(0, length).Select(static i => 0.2f * MathF.Sin(i * 0.06f)).ToArray();

    private static async Task SaveSyntheticOwnerProfileAsync(ISpeakerService service, IAudioDuplexService duplex, string registryDirectory)
    {
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.FromDuplexService(duplex, acousticDiagnostics: null);
        var bank = new SpeakerPrototypeBank(
            [1f, 0f, 0f, 0f],
            [
                new SpeakerPrototype("A", FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]), 0.95f),
                new SpeakerPrototype("B", FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]), 0.95f),
            ]);
        var variant = new SpeakerProfileVariant(
            "test",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = bank,
            },
            SpeakerProfileQuality.Empty);
        var profile = new SpeakerProfile(
            "owner",
            DateTimeOffset.UtcNow,
            SpeakerProfileStore.DescribeProvider(service),
            [variant]);
        await SpeakerRegistryStore.UpsertUserAsync(registryDirectory, service, new AssistantUserProfile("owner", "Owner"), profile);
    }

    private static void TryDeleteDirectory(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: true);
        }
        catch
        {
        }
    }

    private sealed class IdentityCapableDuplexService : IAudioDuplexService
    {
        private long _sequence;
        private long _sampleCursor;

        public AudioOptionsBase Options { get; } = new TestAudioOptions();
        public bool IsRecording { get; private set; }
        public bool IsPlaying { get; private set; }
        public int CurrentQueueSize => 0;
        public AudioServiceState State => IsRecording ? AudioServiceState.Active : AudioServiceState.Idle;
        public bool EnableAec { get; set; } = true;
        public bool EnableDnr { get; set; }
        public bool EnableHighPassFilter { get; set; }

        public event Action<ReadOnlySpan<float>>? OnDataAvailable { add { } remove { } }
        public event EventHandler<AudioErrorEventArgs>? OnError { add { } remove { } }
        public event EventHandler<AudioXrunEventArgs>? OnXrun { add { } remove { } }
        public event EventHandler? OnPlaybackCompleted { add { } remove { } }
        public event EventHandler<AudioQueueOverflowEventArgs>? OnQueueOverflow { add { } remove { } }
        public event DuplexAudioFrameHandler? OnDuplexAudioFrame;
        public event ProcessedCaptureFrameHandler? OnProcessedCaptureFrame;

        public AudioSegment EmitIdentityAndProcessed(float[] audio)
        {
            long seq = Interlocked.Increment(ref _sequence);
            long start = Interlocked.Add(ref _sampleCursor, audio.Length) - audio.Length;
            var range = new CaptureRange(1, seq, seq, start, start + audio.Length, seq);
            var timeline = new CaptureSignalTimeline(range, 0, audio.Length);
            var duplexFrame = new DuplexAudioFrame(
                seq,
                seq,
                16000,
                1,
                (uint)audio.Length,
                true,
                new float[audio.Length],
                audio,
                audio,
                audio,
                1,
                start,
                false,
                new DuplexCaptureTimeline(timeline, timeline, timeline));
            OnDuplexAudioFrame?.Invoke(in duplexFrame);

            var processedFrame = new ProcessedCaptureFrame(range, 16000, 1, audio, DelaySamples: 0, HasDiscontinuity: false);
            OnProcessedCaptureFrame?.Invoke(in processedFrame);
            return AudioSegment.From(in range);
        }

        public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool enumAllDevices = false) => [];
        public int GetDefaultInputDevice() => 0;
        public int GetDefaultOutputDevice() => 0;
        public Task StartRecordingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopRecordingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StartPlayingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopPlayingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void ClearQueue() { }
        public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples) { droppedSamples = 0; return true; }
        public Task StartAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default)
        {
            IsRecording = true;
            return Task.CompletedTask;
        }
        public Task StopAsync(CancellationToken cancellationToken = default)
        {
            IsRecording = false;
            return Task.CompletedTask;
        }
        public void Dispose() { }
    }

    private sealed class GatedFakeSpeakerService(TaskCompletionSource<bool> entered, TaskCompletionSource<bool> release) : IStreamSpeakerService
    {
        private readonly FakeSpeakerService _inner = new();

        public int EmbeddingSize => _inner.EmbeddingSize;
        public int SampleRate => _inner.SampleRate;
        public float Threshold => _inner.Threshold;
        public int StreamingWindowSamples => _inner.StreamingWindowSamples;
        public int StreamingHopSamples => _inner.StreamingHopSamples;
        public int FeatureDim => _inner.FeatureDim;
        public int FrameEmbeddingDim => _inner.FrameEmbeddingDim;
        public int CacheFloats => _inner.CacheFloats;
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
        public event EventHandler<SpeakerEventArgs>? OnResult
        {
            add => _inner.OnResult += value;
            remove => _inner.OnResult -= value;
        }

        public IStreamingSpeakerState CreateState() => _inner.CreateState();

        public int ProcessChunk(
            ReadOnlySpan<float> pcmSamples,
            IStreamingSpeakerState state,
            Span<float> dstH,
            Span<float> dstW,
            Span<float> dstQ,
            Span<float> dstStepRms,
            ReadOnlySpan<float> deviceResidualPrior = default)
        {
            entered.TrySetResult(true);
            _ = release.Task.Wait(TimeSpan.FromSeconds(10));
            return _inner.ProcessChunk(pcmSamples, state, dstH, dstW, dstQ, dstStepRms, deviceResidualPrior);
        }

        public int ProcessDualChunkBatch2(
            ReadOnlySpan<float> pcmStream0,
            IStreamingSpeakerState state0,
            ReadOnlySpan<float> pcmStream1,
            IStreamingSpeakerState state1,
            Span<float> dstH0,
            Span<float> dstW0,
            Span<float> dstQ0,
            Span<float> dstStepRms0,
            Span<float> dstH1,
            Span<float> dstW1,
            Span<float> dstQ1,
            Span<float> dstStepRms1,
            ReadOnlySpan<float> deviceResidualPrior = default)
        {
            entered.TrySetResult(true);
            _ = release.Task.Wait(TimeSpan.FromSeconds(10));
            return _inner.ProcessDualChunkBatch2(pcmStream0, state0, pcmStream1, state1, dstH0, dstW0, dstQ0, dstStepRms0, dstH1, dstW1, dstQ1, dstStepRms1, deviceResidualPrior);
        }

        public bool ProjectPooledStats(ReadOnlySpan<double> mean, ReadOnlySpan<double> std, Span<float> dstEmbedding) => _inner.ProjectPooledStats(mean, std, dstEmbedding);
        public float[] ExtractUtteranceEmbedding(ReadOnlySpan<float> pcmSamples, ReadOnlySpan<float> activeStepMask = default, ReadOnlySpan<float> deviceResidualPrior = default) => _inner.ExtractUtteranceEmbedding(pcmSamples, activeStepMask, deviceResidualPrior);
        public bool TryAccumulateDeviceResidual(ReadOnlySpan<float> pcmSamples, float minFrameRms, Span<double> dstResidualSum, out int frameCount) => _inner.TryAccumulateDeviceResidual(pcmSamples, minFrameRms, dstResidualSum, out frameCount);
        public float[] ExtractEmbedding(ReadOnlySpan<float> samples) => _inner.ExtractEmbedding(samples);
        public float CompareEmbeddings(ReadOnlySpan<float> embedding1, ReadOnlySpan<float> embedding2) => _inner.CompareEmbeddings(embedding1, embedding2);
        public float Verify(ReadOnlySpan<float> samples1, ReadOnlySpan<float> samples2) => _inner.Verify(samples1, samples2);
        public void Enroll(string speakerName, ReadOnlySpan<float> samples) => _inner.Enroll(speakerName, samples);
        public bool Unenroll(string speakerName) => _inner.Unenroll(speakerName);
        public void FeedAudio(ReadOnlySpan<float> samples) => _inner.FeedAudio(samples);
        public void Reset() => _inner.Reset();
        public void Dispose()
        {
            release.TrySetResult(true);
            _inner.Dispose();
        }
    }

    private sealed class ControllableSpeakerVerifier : ISpeakerVerifier
    {
        private long _candidateId;
        private int _nextStatus = (int)SpeakerVerificationStatus.Pending;

        public ControllableSpeakerVerifier()
        {
            using var service = new FakeSpeakerService();
            var options = new VoiceAssistantSpeakerOptions();
            Policy = SpeakerDecisionPolicy.Create(service, options, 16000, 1, new SpeakerPurposeSet(false, false, true));
            Descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        }

        public SpeakerVerificationStatus NextStatus
        {
            get => (SpeakerVerificationStatus)Volatile.Read(ref _nextStatus);
            set => Volatile.Write(ref _nextStatus, (int)value);
        }

        public TaskCompletionSource<bool>? WaitEntered { get; set; }
        public TaskCompletionSource<SpeakerVerificationStatus>? WaitDecisionGate { get; set; }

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
        public void SetPlaybackActive(bool active) { }
        public void OnSpeakerCapture(in SpeakerCaptureFrame frame) { }
        public SpeakerCandidateId NewCandidateId() => new(Interlocked.Increment(ref _candidateId));
        public void Cancel(SpeakerCandidateId candidateId) { }
        public TimeSpan GetInferenceTimeout(SpeakerVerificationPurpose purpose) => TimeSpan.FromSeconds(2);
        public void Dispose() { }

        public SpeakerVerificationResult Evaluate(in SpeakerEvidenceQuery query)
        {
            SpeakerVerificationStatus status = NextStatus;
            return BuildResult(status, in query);
        }

        public async Task<SpeakerVerificationResult> WaitForDecisionAsync(
            SpeakerEvidenceQuery query,
            TimeSpan timeout,
            CancellationToken cancellationToken = default)
        {
            WaitEntered?.TrySetResult(true);
            if (WaitDecisionGate is { } waitGate)
            {
                SpeakerVerificationStatus resolved = await waitGate.Task.WaitAsync(cancellationToken).ConfigureAwait(false);
                return BuildResult(resolved, in query);
            }

            return Evaluate(in query);
        }

        private static SpeakerVerificationResult BuildResult(SpeakerVerificationStatus status, in SpeakerEvidenceQuery query)
            => status == SpeakerVerificationStatus.Pending
                ? SpeakerVerificationResult.Pending(0.65f, in query, SpeakerVerificationReason.WaitingForInference)
                : new SpeakerVerificationResult(
                    status,
                    status == SpeakerVerificationStatus.Match ? 0.95f : 0.10f,
                    0.65f,
                    query.StreamEpoch,
                    query.CandidateStartSample,
                    query.CandidateEndSampleExclusive,
                    SpeakerVerificationReason.None,
                    MatchedUserId: status == SpeakerVerificationStatus.Match ? "owner" : null);
    }
}
