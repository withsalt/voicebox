using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.Playback;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Configuration;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Diagnostics.Metrics;
using VoiceBox.Assistant.Kernel.Models;
using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.Policies;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.Playback.Controllers;
using VoiceBox.Assistant.Modules.Playback.Models;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Buffering;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Diagnostics;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Modules.Speaker.Streaming;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Realtime.Timeline;
using VoiceBox.Assistant.Runtime.Control;
using VoiceBox.Assistant.Runtime.Control.Contracts;
using VoiceBox.Assistant.Runtime.Control.Models;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Pipelines;
using VoiceBox.Assistant.Runtime.Publications.Dispatching;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Audio.Common.Resampling.Service;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.DTD.RenderAware;
using VoiceBox.DTD.RenderAware.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class Wave1AndBugFixRegressionTests
{
    // --- Bug #1: Incomplete speaker query must not flush sub-chunk 20ms hops -------------------------

    [Fact]
    public async Task SpeakerVerifier_EvaluateIncompleteInput_DoesNotFlushPartialChunks()
    {
        // Arrange: 16kHz encoder with 120ms (1920-sample) chunk and 20ms (320-sample) step.
        float[] owner = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
        using var encoder = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, chunkSamples: 1920, stepSamples: 320);
        encoder.SetCaptureEmbedding(owner);
        var descriptor = new SpeakerCaptureDescriptor("tap", 16000, 1, "aec", "ns", "none", "fp-bug1");
        var options = new VoiceAssistantSpeakerOptions { MinimumSpeechMs = 400, Threshold = new(1.6f) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(encoder, options, 16000, 1, new SpeakerPurposeSet(false, false, true));
        var bank = new SpeakerPrototypeBank(owner, [new SpeakerPrototype("p1", owner, 1f), new SpeakerPrototype("p2", owner, 1f)]);
        var variant = new OwnerSpeakerProfileVariant(
            "v1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank> { [SpeakerPurposeBank.CleanNearEnd] = bank },
            OwnerSpeakerProfileQuality.Empty);
        using var verifier = new SpeakerVerifier(encoder, policy, variant, descriptor, NullLogger.Instance);
        verifier.Start();

        try
        {
            SpeakerCandidateId candidateId = verifier.NewCandidateId();
            float[] hop = CreateTone(320, 0.25f, 440f);

            // Act: Feed 3 hops (60ms = 960 samples < 1920-sample chunk) and evaluate with InputComplete = false.
            for (int i = 0; i < 3; i++)
            {
                var frame = new SpeakerCaptureFrame(
                    new CaptureRange(1, i + 1, i + 1, i * 320L, (i + 1) * 320L, i + 1),
                    16000,
                    1,
                    hop,
                    HasDiscontinuity: false,
                    descriptor.FrontendFingerprint,
                    ReadOnlyMemory<float>.Empty,
                    0f);
                verifier.OnSpeakerCapture(in frame);
                var query = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, (i + 1) * 320L, InputComplete: false, CandidateId: candidateId);
                SpeakerVerificationResult pending = verifier.Evaluate(in query);
                Assert.Equal(SpeakerVerificationStatus.Pending, pending.Status);
            }

            // Allow worker thread time if it had been spuriously woken.
            await Task.Delay(50);

            // Assert: Sub-chunk audio must NOT trigger premature partial-chunk ProcessChunk calls.
            Assert.Equal(0, encoder.ChunkCallCount);

            // Act: Complete the input explicitly -> flush now runs ProcessChunk cleanly.
            var finalQuery = new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 960L, InputComplete: true, CandidateId: candidateId);
            SpeakerVerificationResult finalResult = await verifier.WaitForDecisionAsync(finalQuery, TimeSpan.FromSeconds(2));

            // Assert: Flush executed ProcessChunk and converged to a deterministic final InsufficientEvidence verdict (60ms < 400ms min speech).
            Assert.Equal(1, encoder.ChunkCallCount);
            Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, finalResult.Status);
            Assert.Equal(SpeakerVerificationReason.InsufficientSpeech, finalResult.Reason);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    // --- Bug #2: NearEndQualityRing fails closed when render active & DTD unresolved -----------------

    [Theory]
    [InlineData(0.10f, false, 0.0f, true)]
    [InlineData(0.001f, false, 0.0f, false)]
    [InlineData(0.10f, true, 0.20f, true)]
    [InlineData(0.10f, true, 0.90f, false)]
    public void NearEndQualityRing_RenderActiveAndDtdResolution_AppliesFailClosedEchoMask(
        float renderRms,
        bool recordDtd,
        float nearEndProb,
        bool expectedEchoMasked)
    {
        // Arrange
        var ring = new NearEndQualityRing(capacitySamples: 10240, frameSamples: 160);
        ring.StampRender(streamEpoch: 1, startSample: 0, endSampleExclusive: 320, renderRms: renderRms);
        if (recordDtd)
        {
            var quality = new SpeakerNearEndFrameQuality(
                StreamEpoch: 1,
                StartSample: 0,
                EndSampleExclusive: 320,
                NearEndProbability: nearEndProb,
                IsNearEndSpeech: nearEndProb >= 0.55f,
                IsEchoLike: nearEndProb < 0.35f);
            ring.RecordNearEndQuality(in quality, hasStream: true, currentEpoch: 1, retainedStart: 0);
        }

        // Act
        bool hasMeta = ring.TryGetFrameMeta(streamEpoch: 1, sample: 0, out NearEndQualityRing.FrameMeta meta);
        bool masked = NearEndQualityRing.IsEchoMasked(in meta, minNearEndProbability: 0.50f, renderActiveRms: 0.01f);

        // Assert
        Assert.True(hasMeta);
        Assert.Equal(expectedEchoMasked, masked);
    }

    // --- Bug #3: 48kHz stereo detector enqueues Linear-AEC hops and lane maps coordinates ------------

    [Fact]
    public async Task RenderAwareDetector_48kHzStereoInput_EnqueuesLinearAecHopsAndLaneMapsContiguously()
    {
        // Arrange: 48kHz stereo duplex frames (960 frames * 2 ch = 1920 source samples per 20ms hop).
        const uint sampleRate = 48000;
        const uint channels = 2;
        const uint framesPerHop = 960;
        const int sourceSamplesPerHop = (int)(framesPerHop * channels);

        using var dtd = new CountingStubDtdService { NearProb = 0.05f };
        var bargeInOptions = new VoiceAssistantBargeInOptions();
        var bargeInInternal = new BargeInInternalOptions
        {
            EnableLinearAecFrontend = true,
            EnableLinearAecForSpeakerVerification = true,
        };
        using var detector = new RenderAwarePlaybackBargeInDetector(bargeInOptions, dtd, enableLinearAecForSpeaker: true, internalOptions: bargeInInternal);

        using var encoder = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(encoder, new VoiceAssistantSpeakerOptions(), 16000, 1, new SpeakerPurposeSet(false, true, false));
        var competitorBank = new VoiceBox.Assistant.Modules.Speaker.State.SpeakerCompetitorBank(maxPrototypes: 4);
        using var lane = new StreamingSpeakerLane(encoder, policy, competitorBank, new SpeakerVerificationDiagnostics(NullLogger.Instance), NullLogger.Instance);
        lane.Start();
        lane.PlaybackActive = true;

        try
        {
            float[] renderStream = GenerateLcg(sourceSamplesPerHop * 65, 9001UL, 0.25f);
            var micStream = new float[renderStream.Length];
            // 3ms delay at 48kHz stereo = 144 frames = 288 interleaved samples.
            for (int i = 288; i < micStream.Length; i++)
                micStream[i] = 0.55f * renderStream[i - 288];

            var hopScratch = new float[320];
            int totalHops = 0;
            int convergedHops = 0;
            long lastEnd = -1;

            // Act: Interleave 16kHz primary capture and 48kHz stereo duplex frames just like live audio callbacks.
            float[] primaryHop = CreateTone(320, 0.25f, 440f);
            int unconvergedHops = 0;
            for (int h = 0; h < 65; h++)
            {
                var primaryFrame = new SpeakerCaptureFrame(
                    new CaptureRange(1, h + 1, h + 1, h * 320L, (h + 1) * 320L, h + 1),
                    16000,
                    1,
                    primaryHop,
                    HasDiscontinuity: false,
                    "fp-48k",
                    ReadOnlyMemory<float>.Empty,
                    0.1f);
                lane.AppendPrimaryFrame(in primaryFrame, out _, out _, out _);

                long start = (long)h * sourceSamplesPerHop;
                long ticks = (h + 1) * TimeSpan.TicksPerMillisecond * 20;
                var frame = new DuplexAudioFrame(
                    h + 1,
                    ticks,
                    sampleRate,
                    channels,
                    framesPerHop,
                    CaptureProcessed: true,
                    renderStream.AsMemory(h * sourceSamplesPerHop, sourceSamplesPerHop),
                    micStream.AsMemory(h * sourceSamplesPerHop, sourceSamplesPerHop),
                    micStream.AsMemory(h * sourceSamplesPerHop, sourceSamplesPerHop),
                    micStream.AsMemory(h * sourceSamplesPerHop, sourceSamplesPerHop),
                    StreamEpoch: 1,
                    StartSample: start);
                detector.Push(in frame, new RenderDelayHint(3, ticks, IsStable: true), decisionEnabled: true, echoLearningEnabled: true, qualityObservationEnabled: true);

                while (detector.TryDequeueLinearAecHop(hopScratch, out long epoch, out long hopStart, out long hopEnd, out bool isConverged))
                {
                    totalHops++;
                    Assert.Equal(1L, epoch);
                    Assert.Equal(sourceSamplesPerHop, hopEnd - hopStart);
                    if (lastEnd >= 0)
                        Assert.Equal(lastEnd, hopStart);
                    lastEnd = hopEnd;
                    if (isConverged)
                        convergedHops++;
                    else
                        unconvergedHops++;
                    lane.RecordLinearAecAudio(epoch, hopStart, hopEnd, hopScratch, isConverged);
                }
            }

            // Assert: Both unconverged and converged hops map cleanly onto encoder-rate coordinates with active linear stream.
            Assert.True(totalHops >= 60, $"Expected >= 60 linear-AEC hops from 48kHz stereo input, got {totalHops}.");
            Assert.True(unconvergedHops > 0, "Expected initial unconverged hops before PBFDAF converges.");
            Assert.True(convergedHops > 0, "Expected converged linear-AEC hops from 48kHz stereo echo signal.");
            Assert.True(detector.GetSnapshot().LinearAecMainActive);
            StreamingSpeakerLane.Bounds bounds = lane.GetBounds();
            Assert.True(bounds.HasLinearStream);
            Assert.Equal(1L, bounds.StreamEpoch);
            Assert.Equal(65 * 320L, bounds.RawPcmEnd);
        }
        finally
        {
            await lane.StopAsync();
        }
    }

    // --- Bug #4: RenderReferencePipeline skips ONNX DTD push when playback is inactive ---------------

    [Fact]
    public async Task RenderReferencePipeline_PlaybackInactive_SkipsDetectorPushAndFinalizesActiveCaptureByRms()
    {
        // Arrange
        const int hop = 320;
        var fakeClock = new SteppingClock();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService { AutoCompletePlayback = false };
        using var frontend = new SplitAssistantAudioFrontend(record, play, fakeClock);
        var audioFormat = new AssistantAudioFormat(frontend.Input, 16000, 1);
        var options = new VoiceAssistantOptions
        {
            MinSentenceChars = 1,
            PlaybackPrerollMs = 0,
            PlaybackTailBufferMs = 0,
            BargeIn = new VoiceAssistantBargeInOptions
            {
                MinDurationMs = 180,
                MinRms = 0.03f,
                StartupGuardMs = 0,
            },
        };
        var bargeInInternal = new BargeInInternalOptions
        {
            ActiveNearEndEndSilenceMs = 80,
            ActiveNearEndAudioDrainTimeoutMs = 80,
        };

        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        using var mailbox = new ControlMailbox();
        var bargeInConfirmed = new TaskCompletionSource<long>(TaskCreationOptions.RunContinuationsAsynchronously);
        var nearEndEnded = new TaskCompletionSource<long>(TaskCreationOptions.RunContinuationsAsynchronously);
        mailbox.Bind(new DelegateMailboxHandler(message =>
        {
            if (message.Kind == ControlMessageKind.BargeInConfirmed)
                bargeInConfirmed.TrySetResult(message.OperationId);
            else if (message.Kind == ControlMessageKind.NearEndSpeechEnded)
                nearEndEnded.TrySetResult(message.TurnId);
            return ControlVerdict.Rejected;
        }));
        mailbox.EnsureStarted();

        using var slots = new TurnSlots();
        var stateStore = new TurnStateStore();
        await using var events = new AssistantEventPublisher(this, stateStore, NullLogger.Instance, startWorker: false);
        var startupGuard = new PlaybackStartupGuard(fakeClock);
        using var playback = new SpeechPlaybackCoordinator(new FakeTtsService(), frontend.Output, startupGuard, NullLogger.Instance, options, 16000, 1, timeProvider: fakeClock);
        var candidates = new SpeechCandidateOwner(new BargeInDetector(180, 0.03f, 16000, 1), new BargeInConfirmationSettings(180, 0.03f), null, stateStore);
        var conversation = new ActiveNearEndConversationView(stateStore, candidates);
        var recognition = new RecognitionPipeline(new FakeAsrService(), mailbox, NullLogger.Instance, slots, tasks, events);
        using var spyDetector = new CountingPlaybackDetector();
        NearEndCoordinator nearEnd = NearEndCoordinator.Create(
            options.BargeIn,
            conversation,
            spyDetector,
            audioFormat,
            mailbox,
            recognition,
            playback,
            lifecycle,
            NullLogger.Instance,
            timeProvider: fakeClock,
            internalOptions: bargeInInternal);
        var faults = new BargeInDataPlaneController(spyDetector, mailbox, lifecycle);
        var pipeline = new RenderReferencePipeline(
            spyDetector,
            new AecMetricsSampler(null, NullLogger.Instance, fakeClock),
            startupGuard,
            options.BargeIn,
            conversation,
            nearEnd,
            null,
            NullLogger.Instance,
            lifecycle,
            playback,
            faults,
            timeProvider: fakeClock,
            internalOptions: bargeInInternal);

        // Start active capture (simulating post-barge-in after playback was stopped).
        stateStore.Publish(TurnState.Initial with { ConversationState = AssistantState.Speaking, TurnId = 1 });
        float[] voiced = CreateTone(hop, 0.25f, 500f);
        var f0 = new ProcessedCaptureFrame(new CaptureRange(1, 1, 1, 0, hop, fakeClock.GetTimestamp()), 16000, 1, voiced, 0, false);
        _ = nearEnd.ObserveRecognitionAudio(in f0);
        var confirmDecision = new BargeInDecision(BargeInAction.Interrupt, 1, 1, 0, 0, 20, 20, 180, 180, 180, 0.25, 0, 0, 0, "confirmed", 1, 0, hop, false, LatestFrameAccepted: true);
        nearEnd.QueueAcousticConfirmation(ownerTurnId: 1, in confirmDecision);
        long opId = await bargeInConfirmed.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.True(nearEnd.TryAcquire(opId, out NearEndConfirmationLease lease));
        stateStore.Publish(TurnState.Initial with { ConversationState = AssistantState.Listening, TurnId = 2, IsPlaybackBargeIn = true });
        Assert.True(nearEnd.TryCommit(in lease, newTurnId: 2, expectedInterruptedTurnId: 1));
        Assert.True(nearEnd.HasActiveCapture);
        Assert.False(playback.IsPlaybackActive);

        // Act: Push silent duplex frames while playback is inactive -> detector.Push must NOT be called,
        // yet active capture must still detect trailing silence via post-stop RMS and finalize turn 2.
        float[] silence = new float[hop];
        for (int i = 1; i <= 15 && !nearEndEnded.Task.IsCompleted; i++)
        {
            long start = i * hop;
            var duplex = new DuplexAudioFrame(i + 1, fakeClock.GetTimestamp(), 16000, 1, hop, true, silence, silence, silence, silence, StreamEpoch: 1, StartSample: start);
            pipeline.OnRenderReference(in duplex);
            var processed = new ProcessedCaptureFrame(new CaptureRange(1, i + 1, i + 1, start, start + hop, fakeClock.GetTimestamp()), 16000, 1, silence, 0, false);
            MainAudioObservation obs = nearEnd.ObserveRecognitionAudio(in processed);
            nearEnd.FeedFromRecognitionAudio(silence, obs);
        }

        // Assert
        long endedTurn = await nearEndEnded.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(2L, endedTurn);
        Assert.Equal(0, spyDetector.PushCount);
        Assert.False(nearEnd.HasActiveCapture);

        await mailbox.DrainAndCloseIngressAsync();
        mailbox.RequestStop();
    }

    // --- Bug #5: OwnerSpeakerProfile merges banks, refreshes provider, LRU-evicts & backs up corrupt --

    [Fact]
    public void OwnerSpeakerProfile_WithVariant_MergesBanksRefreshesProviderAndLruEvictsOldest()
    {
        // Arrange
        float[] emb1 = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
        float[] emb2 = FakeSpeakerService.Normalize([0f, 1f, 0f, 0f]);
        var cleanOld = new SpeakerPrototypeBank(emb1, [new SpeakerPrototype("c1", emb1, 1f), new SpeakerPrototype("c1b", emb1, 1f)]);
        var cleanNew = new SpeakerPrototypeBank(emb2, [new SpeakerPrototype("c2", emb2, 1f), new SpeakerPrototype("c2b", emb2, 1f)]);
        var doubleTalk = new SpeakerPrototypeBank(emb1, [new SpeakerPrototype("d1", emb1, 1f), new SpeakerPrototype("d1b", emb1, 1f)]);
        var wakeup = new SpeakerPrototypeBank(emb1, [new SpeakerPrototype("w1", emb1, 1f), new SpeakerPrototype("w1b", emb1, 1f)]);

        DateTimeOffset t0 = new(2026, 1, 1, 0, 0, 0, TimeSpan.Zero);
        var providerV1 = new SpeakerProfileProvider("model-1", "type-1", "sha-1", 16000, 4, 1280, 320);
        var providerV2 = new SpeakerProfileProvider("model-2", "type-2", "sha-2", 16000, 4, 1280, 320);

        var initialVariant = new OwnerSpeakerProfileVariant(
            "v1",
            "fp-1",
            "tap-1",
            t0,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = cleanOld,
                [SpeakerPurposeBank.DoubleTalkNearEnd] = doubleTalk,
                [SpeakerPurposeBank.WakeupPhrase] = wakeup,
            },
            OwnerSpeakerProfileQuality.Empty);
        var profile = new OwnerSpeakerProfile(OwnerSpeakerProfile.OwnerSpeakerId, t0, providerV1, [initialVariant]);

        // Act: Clean-only update merges banks + refreshes provider; 8 more distinct frontends LRU-evict oldest.
        var cleanOnlyUpdate = new OwnerSpeakerProfileVariant(
            "v1-new",
            "fp-1",
            "tap-1",
            t0.AddMinutes(1),
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank> { [SpeakerPurposeBank.CleanNearEnd] = cleanNew },
            OwnerSpeakerProfileQuality.Empty);
        OwnerSpeakerProfile merged = profile.WithVariant(cleanOnlyUpdate, providerV2);

        OwnerSpeakerProfile current = merged;
        for (int i = 2; i <= OwnerSpeakerProfile.MaxVariants + 1; i++)
        {
            var next = new OwnerSpeakerProfileVariant(
                $"v{i}",
                $"fp-{i}",
                "tap-1",
                t0.AddMinutes(i),
                new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank> { [SpeakerPurposeBank.CleanNearEnd] = cleanNew },
                OwnerSpeakerProfileQuality.Empty);
            current = current.WithVariant(next);
        }

        // Assert
        Assert.Equal("model-2", merged.Provider.ServiceId);
        Assert.Equal("sha-2", merged.Provider.ModelDigest);
        OwnerSpeakerProfileVariant mergedV1 = Assert.Single(merged.Variants);
        Assert.True(mergedV1.Banks.ContainsKey(SpeakerPurposeBank.CleanNearEnd));
        Assert.True(mergedV1.Banks.ContainsKey(SpeakerPurposeBank.DoubleTalkNearEnd));
        Assert.True(mergedV1.Banks.ContainsKey(SpeakerPurposeBank.WakeupPhrase));
        Assert.Equal("c2", mergedV1.Banks[SpeakerPurposeBank.CleanNearEnd].Prototypes[0].Id);

        Assert.Equal(OwnerSpeakerProfile.MaxVariants, current.Variants.Count);
        Assert.DoesNotContain(current.Variants, static v => v.FrontendFingerprint == "fp-1");
        Assert.Contains(current.Variants, static v => v.FrontendFingerprint == $"fp-{OwnerSpeakerProfile.MaxVariants + 1}");
    }

    [Fact]
    public async Task SpeakerProfileStore_SaveOverCorruptFileRepeatedlySameSecond_CreatesUniqueBackupsWithoutThrowing()
    {
        // Arrange
        string tempDir = Path.Combine(Path.GetTempPath(), $"speaker-corrupt-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string tempPath = Path.Combine(tempDir, "owner.json");
        using var fakeSpeaker = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        float[] emb = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
        var bank = new SpeakerPrototypeBank(emb, [new SpeakerPrototype("p1", emb, 1f), new SpeakerPrototype("p2", emb, 1f)]);
        var variant = new OwnerSpeakerProfileVariant(
            "v1",
            "fp-1",
            "tap-1",
            DateTimeOffset.UtcNow,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank> { [SpeakerPurposeBank.CleanNearEnd] = bank },
            OwnerSpeakerProfileQuality.Empty);
        var profile = new OwnerSpeakerProfile(OwnerSpeakerProfile.OwnerSpeakerId, DateTimeOffset.UtcNow, SpeakerProfileStore.DescribeProvider(fakeSpeaker), [variant]);

        try
        {
            // Act: Save over corrupt files twice in the same second.
            await File.WriteAllTextAsync(tempPath, "{corrupt-1");
            await SpeakerProfileStore.SaveAsync(fakeSpeaker, tempPath, profile);
            await File.WriteAllTextAsync(tempPath, "{corrupt-2");
            await SpeakerProfileStore.SaveAsync(fakeSpeaker, tempPath, profile);

            // Assert: Both corrupt backups exist uniquely without IOException and saved profile reloads cleanly.
            string[] backups = Directory.GetFiles(tempDir, "owner.json.corrupt*.bak");
            Assert.Equal(2, backups.Length);
            OwnerSpeakerProfile reloaded = SpeakerProfileStore.Load(fakeSpeaker, tempPath);
            Assert.Single(reloaded.Variants);
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    // --- Public MinimumSpeechMs across full validated range [240, 60000] -----------------------------

    [Theory]
    [InlineData(240)]
    [InlineData(500)]
    [InlineData(1500)]
    public void SpeakerDecisionPolicy_PublicMinimumSpeechMsRange_CreatesPolicyWithoutInternalDefaultConflict(int minimumSpeechMs)
    {
        // Arrange
        using var encoder = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        var options = new VoiceAssistantOptions();
        options.Speaker.MinimumSpeechMs = minimumSpeechMs;

        // Act
        VoiceBox.Assistant.Composition.Configuration.VoiceAssistantValidator.ValidateOptions(options, nameof(options));
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(encoder, options.Speaker, 16000, 1, new SpeakerPurposeSet(false, true, true));

        // Assert
        int expectedSamples = checked((int)((long)encoder.SampleRate * minimumSpeechMs / 1000));
        Assert.Equal(expectedSamples, policy.Confirmation.MinimumSpeechSamples);
        Assert.True(policy.Confirmation.EarlyExitMinSpeechSamples <= policy.Confirmation.MinimumSpeechSamples);
        Assert.True(policy.Confirmation.HalfSplitMinSpeechSamples >= policy.Confirmation.MinimumSpeechSamples);
        Assert.True(policy.RetentionSamples >= policy.Confirmation.MinimumSpeechSamples);
    }

    // --- Bug #7: Synchronous startup guard before hardware enqueue & unified virtual clock -----------

    [Fact]
    public async Task BoundedPlaybackWriter_FirstChunk_ArmsStartupGuardSynchronouslyBeforeHardwareEnqueue()
    {
        // Arrange
        var clock = new SteppingClock();
        var guard = new PlaybackStartupGuard(clock);
        bool? guardActiveDuringEnqueue = null;
        bool callbackObservedAfterEnqueue = false;
        var output = new ObservingAudioOutput(() => guardActiveDuringEnqueue = guard.IsActive);
        var writer = new BoundedPlaybackWriter(
            output,
            NullLogger.Instance,
            ownerTurnId: 1,
            onPlaybackStarted: _ => callbackObservedAfterEnqueue = guardActiveDuringEnqueue == true,
            request: null,
            timeProvider: clock,
            startupGuard: guard,
            startupGuardMs: 500);

        // Act
        await writer.EnqueueAsync([0.1f, 0.2f, 0.3f, 0.4f], 4, CancellationToken.None);

        // Assert
        Assert.Equal(true, guardActiveDuringEnqueue);
        Assert.True(callbackObservedAfterEnqueue);
        Assert.True(guard.IsActive);

        // Advance virtual clock by 499ms -> still active; +1ms (500ms total) -> expired.
        clock.Advance(TimeSpan.FromMilliseconds(499));
        Assert.True(guard.IsActive);
        clock.Advance(TimeSpan.FromMilliseconds(1));
        Assert.False(guard.IsActive);
    }

    [Fact]
    public async Task BoundedPlaybackWriter_StoppedOrThrowingFirstChunk_ClearsStartupGuard()
    {
        // Arrange
        var clock = new SteppingClock();
        var guard = new PlaybackStartupGuard(clock);
        var throwingOutput = new ObservingAudioOutput(() => throw new InvalidOperationException("device-error"));
        var writer = new BoundedPlaybackWriter(
            throwingOutput,
            NullLogger.Instance,
            ownerTurnId: 1,
            onPlaybackStarted: null,
            request: null,
            timeProvider: clock,
            startupGuard: guard,
            startupGuardMs: 500);

        // Act & Assert
        await Assert.ThrowsAsync<InvalidOperationException>(() => writer.EnqueueAsync([0.1f, 0.2f], 2, CancellationToken.None).AsTask());
        Assert.False(guard.IsActive);
    }

    [Fact]
    public void SplitAssistantAudioFrontend_WithVirtualTimeProvider_StampsVirtualClockTicks()
    {
        // Arrange
        var clock = new SteppingClock();
        clock.Advance(TimeSpan.FromMilliseconds(1234));
        long expectedTicks = clock.GetTimestamp();
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        using var frontend = new SplitAssistantAudioFrontend(record, play, clock);

        long observedTicks = -1;
        frontend.OnProcessedCaptureFrame += (in ProcessedCaptureFrame frame) => observedTicks = frame.SourceRange.TimestampTicks;

        // Act
        record.EmitData([0.1f, 0.2f]);

        // Assert
        Assert.True(frontend.SupportsProcessedCaptureTimeline);
        Assert.Equal(expectedTicks, observedTicks);
    }

    // --- Bug #8: SpeechBoundaryIngress does not project phantom Listening when blocked ---------------

    [Theory]
    [InlineData(AssistantState.Idle, AssistantWakeMode.WaitingForWakeWord, false, false)]
    [InlineData(AssistantState.Idle, AssistantWakeMode.Disabled, true, false)]
    [InlineData(AssistantState.Speaking, AssistantWakeMode.Disabled, false, false)]
    [InlineData(AssistantState.Idle, AssistantWakeMode.Disabled, false, true)]
    public void SpeechBoundaryIngress_OnSpeechStarted_ProjectsListeningOnlyWhenUnblocked(
        AssistantState state,
        AssistantWakeMode wakeMode,
        bool startupGuardActive,
        bool expectedProjection)
    {
        // Arrange
        var clock = new SteppingClock();
        var guard = new PlaybackStartupGuard(clock);
        if (startupGuardActive)
            guard.Start(500);
        using var mailbox = new ControlMailbox();
        var stateStore = new TurnStateStore();
        stateStore.Publish(TurnState.Initial with { ConversationState = state, WakeMode = wakeMode });
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        using var lifecycle = new AssistantLifecycle(tasks, NullLogger.Instance);
        var speakerGate = new VadSpeakerGate(null, mailbox, tasks, lifecycle, null, NullLogger.Instance);
        var ingress = new SpeechBoundaryIngress(mailbox, stateStore, listeningMinDurationMs: 0, listeningMinRms: 0f, nearEnd: null, speakerGate, guard);

        // Act
        ingress.OnSpeechStarted(this, EventArgs.Empty);

        // Assert
        Assert.Equal(expectedProjection, ingress.HasPendingListeningProjection);
    }

    // --- Bug #9: CaptureTimelineReservoir.TryLocateExpected binds interior silence contiguously ------

    [Fact]
    public void CaptureTimelineReservoir_TryLocateExpected_MatchesInteriorSilenceContiguouslyInsteadOfTail()
    {
        // Arrange: [speechA(0..320), zeros(320..640), speechB(640..960), zeros(960..1280)]
        var reservoir = new CaptureTimelineReservoir(capacitySamples: 2048);
        float[] speechA = CreateTone(320, 0.3f, 400f);
        float[] zeros = new float[320];
        float[] speechB = CreateTone(320, 0.3f, 700f);
        reservoir.Add(speechA, new CaptureRange(1, 1, 1, 0, 320, 1));
        reservoir.Add(zeros, new CaptureRange(1, 2, 2, 320, 640, 2));
        reservoir.Add(speechB, new CaptureRange(1, 3, 3, 640, 960, 3));
        reservoir.Add(zeros, new CaptureRange(1, 4, 4, 960, 1280, 4));

        // Act
        bool plainOk = reservoir.TryLocate(zeros, out _, out long plainStart, out long plainEnd);
        bool expectedOk = reservoir.TryLocateExpected(zeros, expectedStreamEpoch: 1, expectedStartSample: 320, out long epoch, out long expectedStart, out long expectedEnd);

        // Assert: Plain TryLocate returns newest tail [960..1280); TryLocateExpected returns exact contiguous [320..640).
        Assert.True(plainOk);
        Assert.Equal(960L, plainStart);
        Assert.Equal(1280L, plainEnd);

        Assert.True(expectedOk);
        Assert.Equal(1L, epoch);
        Assert.Equal(320L, expectedStart);
        Assert.Equal(640L, expectedEnd);
    }

    // --- Bug #11: ConversationAudio.FromOwned reuses backing array without copying -------------------

    [Fact]
    public void ConversationAudio_FromOwned_ReusesBackingBufferWithoutCopying()
    {
        // Arrange
        float[] owned = [0.1f, -0.2f, 0.3f, -0.4f];

        // Act
        ConversationAudio zeroCopy = ConversationAudio.FromOwned(owned, sampleRate: 16000, channels: 1);
        var copied = new ConversationAudio(owned, sampleRate: 16000, channels: 1);

        // Assert
        Assert.True(MemoryMarshal.TryGetArray(zeroCopy.Samples, out ArraySegment<float> zeroCopySeg));
        Assert.Same(owned, zeroCopySeg.Array);
        Assert.True(MemoryMarshal.TryGetArray(copied.Samples, out ArraySegment<float> copiedSeg));
        Assert.NotSame(owned, copiedSeg.Array);
        Assert.Equal(owned, zeroCopy.Samples.ToArray());
    }

    [Theory]
    [InlineData(0, 16000, 1)]
    [InlineData(3, 16000, 2)]
    public void ConversationAudio_FromOwned_InvalidSamples_ThrowsArgumentException(int length, int sampleRate, int channels)
    {
        float[] buffer = new float[length];
        Assert.Throws<ArgumentException>(() => ConversationAudio.FromOwned(buffer, sampleRate, channels));
    }

    // --- Bug #12: ControlMailbox preserves original Cause & stack trace ------------------------------

    [Fact]
    public async Task ControlMailbox_HandlerException_PreservesOriginalCauseAndStackTrace()
    {
        // Arrange
        using var mailbox = new ControlMailbox();
        var faultTcs = new TaskCompletionSource<AssistantFailure>(TaskCreationOptions.RunContinuationsAsynchronously);
        InvalidDataException? thrown = null;
        mailbox.Bind(new DelegateMailboxHandler(
            _ =>
            {
                thrown = new InvalidDataException("exact-handler-boom");
                throw thrown;
            },
            f => faultTcs.TrySetResult(f)));
        mailbox.EnsureStarted();

        // Act
        Assert.True(mailbox.TryEnqueueCritical(ControlMessage.SpeechAudioAvailable()));
        AssistantFailure failure = await faultTcs.Task.WaitAsync(TimeSpan.FromSeconds(5));

        // Assert
        Assert.Equal("VBX-CTRL-010", failure.Code);
        Assert.Same(thrown, failure.Cause);
        Assert.False(string.IsNullOrWhiteSpace(failure.Cause!.StackTrace));
    }

    // --- Bug #15: Split audio + AddWakeup builds and processes wake words end-to-end -----------------

    [Fact]
    public async Task VoiceAssistantBuilder_SplitAudioWithWakeup_BuildsAndProcessesWakeupEndToEnd()
    {
        // Arrange
        using var harness = new TestAssistantHarness(useDuplex: false, enableWakeup: true);
        var wakeEnteredConversation = new TaskCompletionSource<AssistantWakeMode>(TaskCreationOptions.RunContinuationsAsynchronously);
        harness.Assistant.WakeModeChanged += (_, e) =>
        {
            if (e.To == AssistantWakeMode.ContinuousConversation)
                wakeEnteredConversation.TrySetResult(e.To);
        };

        // Act
        await harness.Assistant.StartAsync();
        Assert.Equal(AssistantWakeMode.WaitingForWakeWord, harness.Assistant.WakeMode);
        harness.Wakeup!.EmitOnNextFeed = true;
        harness.Record.EmitData(CreateTone(1600, 0.25f, 440f));

        // Assert
        AssistantWakeMode nextMode = await wakeEnteredConversation.Task.WaitAsync(TimeSpan.FromSeconds(5));
        Assert.Equal(AssistantWakeMode.ContinuousConversation, nextMode);
        Assert.Equal(AssistantWakeMode.ContinuousConversation, harness.Assistant.WakeMode);
        await harness.Assistant.StopAsync();
    }

    // --- Bug #16: TtsPlaybackPump completes 0-sample forced speech boundary cleanly ------------------

    [Fact]
    public async Task TtsPlaybackPump_ZeroSampleForcedSpeechBoundary_CompletesWithoutThrowing()
    {
        // Arrange
        var play = new FakeAudioPlayService { AutoCompletePlayback = true };
        var output = new AudioPlayOutputAdapter(play);
        using var resampler = new AudioResampleService(new AudioResampleOptions { TargetSampleRate = 16000, TargetChannels = 1 });
        var pump = new TtsPlaybackPump(
            new FakeTtsService(),
            ttsOptions: null,
            output,
            NullLogger.Instance,
            minSentenceChars: 1,
            tailBufferMs: 0,
            prerollMs: 0,
            resampler,
            ownerTurnId: 1,
            onPlaybackStarted: null,
            onSpeechScheduled: null);

        var boundaryCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        var emptyTextBoundaryCompletion = new TaskCompletionSource(TaskCreationOptions.RunContinuationsAsynchronously);
        static async IAsyncEnumerable<SpeakableTextDelta> EmitStream(
            TaskCompletionSource punctuationCompletion,
            TaskCompletionSource emptyTextCompletion,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            // "***" sanitizes down to empty so TTS produces 0 samples on this forced boundary.
            yield return new SpeakableTextDelta("***", ForceSpeechBoundary: true, SpeechBoundaryCompletion: punctuationCompletion);
            // Empty text with ForceSpeechBoundary must also complete its boundary TCS without hanging.
            yield return new SpeakableTextDelta(string.Empty, ForceSpeechBoundary: true, SpeechBoundaryCompletion: emptyTextCompletion);
            yield return new SpeakableTextDelta("查询已完成。");
            await Task.CompletedTask;
        }

        // Act
        string visible = await pump.RunAsync(EmitStream(boundaryCompletion, emptyTextBoundaryCompletion), CancellationToken.None);

        // Assert
        Assert.True(boundaryCompletion.Task.IsCompletedSuccessfully);
        Assert.True(emptyTextBoundaryCompletion.Task.IsCompletedSuccessfully);
        Assert.Equal("***查询已完成。", visible);
        Assert.True(play.EnqueuedSamples > 0);
    }

    // --- Bug #19: Unowned EnqueueSpeechAsync in Idle suppresses VAD self-echo ------------------------

    [Fact]
    public async Task VoiceAssistant_UnownedEnqueueSpeechInIdle_SuppressesVadSelfEcho()
    {
        // Arrange: Keep StartupGuardMs = 0 and AutoCompletePlayback = false so unowned playback stays active
        // beyond any startup guard window and verifies unowned playback itself gates VAD capture.
        using var harness = new TestAssistantHarness(configureOptions: o =>
        {
            o.MinSentenceChars = 1;
            o.PlaybackPrerollMs = 0;
            o.PlaybackTailBufferMs = 0;
            o.BargeIn.StartupGuardMs = 0;
        });
        harness.Play.AutoCompletePlayback = false;
        await harness.Assistant.StartAsync();

        // Act 1: Start unowned host speech and emit mic frames while it is actively playing.
        SpeechEnqueueResult hostSpeech = await harness.Assistant.EnqueueSpeechAsync("系统主动播报。");
        Assert.True(SpinWait.SpinUntil(() => harness.Play.IsPlaying, TimeSpan.FromSeconds(5)));

        harness.Record.EmitData(CreateTone(320, 0.25f, 440f));
        harness.Record.EmitData(CreateTone(320, 0.25f, 440f));
        await Task.Delay(30);

        // Assert 1: Capture frames during active unowned playback must NOT reach VAD.
        Assert.Equal(0, harness.Vad.PredictCount);

        // Act 2: Complete unowned playback, then emit a mic frame -> VAD now receives live capture normally.
        harness.Play.CompletePlayback();
        await hostSpeech.Completion.WaitAsync(TimeSpan.FromSeconds(5));
        harness.Record.EmitData(CreateTone(320, 0.25f, 440f));
        Assert.True(SpinWait.SpinUntil(() => harness.Vad.PredictCount > 0, TimeSpan.FromSeconds(5)));

        await harness.Assistant.StopAsync();
    }

    // --- Helpers -------------------------------------------------------------------------------------

    private static float[] CreateTone(int samples, float amplitude, float frequencyHz)
    {
        var data = new float[samples];
        for (int i = 0; i < samples; i++)
            data[i] = amplitude * MathF.Sin(2f * MathF.PI * frequencyHz * i / 16000f);
        return data;
    }

    private static float[] GenerateLcg(int length, ulong seed, float scale)
    {
        var result = new float[length];
        ulong state = seed;
        for (int i = 0; i < length; i++)
        {
            unchecked { state = state * 6364136223846793005UL + 1442695040888963407UL; }
            double u = (state >> 40) / (double)(1UL << 24);
            result[i] = (float)((u * 2.0 - 1.0) * scale);
        }
        return result;
    }

    private sealed class SteppingClock : TimeProvider
    {
        private long _ticks = TimeSpan.TicksPerSecond;

        public override long TimestampFrequency => TimeSpan.TicksPerSecond;
        public override long GetTimestamp() => Volatile.Read(ref _ticks);
        public void Advance(TimeSpan delta) => Interlocked.Add(ref _ticks, delta.Ticks);
    }

    private sealed class ObservingAudioOutput(Action onTryEnqueue) : IAssistantAudioOutput
    {
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;
        public SampleFormat SampleFormat => SampleFormat.Float32;
        public AudioServiceState State => AudioServiceState.Active;
        public bool IsPlaying { get; private set; }
        public int CurrentQueueSize { get; private set; }
        public event EventHandler? PlaybackCompleted { add { } remove { } }
        public void ClearQueue() { IsPlaying = false; CurrentQueueSize = 0; }
        public void SetGain(float gain) { }

        public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples)
        {
            onTryEnqueue();
            droppedSamples = 0;
            IsPlaying = true;
            CurrentQueueSize = data.Length;
            return true;
        }
    }

    private sealed class CountingStubDtdService : IRenderAwareDtdService
    {
        private long _hops;
        public float NearProb { get; set; } = 0.05f;
        public int HopLength => 320;
        public int WindowLength => 640;
        public uint SampleRate => 16000;
        public uint ChannelCount => 1;
        public bool SupportsSpeakerConditioning => false;
        public bool HasActiveSpeakerProfile => false;
        public int SpeakerEmbeddingDimension => 0;

        public RenderAwareDtdObservation? Process(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate)
            => Process(microphone, render, ReadOnlySpan<float>.Empty, false, channels, sampleRate);

        public RenderAwareDtdObservation? Process(
            ReadOnlySpan<float> microphone,
            ReadOnlySpan<float> render,
            ReadOnlySpan<float> microphoneAfterAec,
            bool hasAfterAec,
            uint channels,
            uint sampleRate)
        {
            _hops++;
            if (_hops == 1)
                return null;
            return new RenderAwareDtdObservation(NearProb, NearProb, NearProb >= 0.55f, _hops - 1, TimeSpan.FromMilliseconds((_hops - 1) * 20), TimeSpan.FromMilliseconds(20));
        }

        public void Reset() => _hops = 0;
        public void Dispose() { }
    }

    private sealed class CountingPlaybackDetector : IPlaybackBargeInDetector
    {
        private int _pushCount;
        public int PushCount => Volatile.Read(ref _pushCount);

        public DtdProcessBatch Push(in DuplexAudioFrame frame, RenderDelayHint? primaryAecDelay, bool decisionEnabled, bool echoLearningEnabled = true, bool qualityObservationEnabled = false)
        {
            Interlocked.Increment(ref _pushCount);
            return default;
        }

        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms) => default;
        public RenderAwareBargeInSnapshot GetSnapshot() => default;
        public void ResetDecisionState() { }
        public void ResetStream() { }
        public void Dispose() { }
    }

    private sealed class DelegateMailboxHandler(Func<ControlMessage, ControlVerdict> onMessage, Action<AssistantFailure>? onFault = null) : IControlMailboxHandler
    {
        public ControlVerdict HandleMessage(ControlMessage message) => onMessage(message);
        public void HandleTerminalFault(AssistantFailure failure) => onFault?.Invoke(failure);
    }
}
