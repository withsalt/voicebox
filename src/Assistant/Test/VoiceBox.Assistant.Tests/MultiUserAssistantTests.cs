using System.Collections.Concurrent;
using System.Runtime.CompilerServices;
using System.Threading.Channels;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Composition.Builder;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Models;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Lifecycle.Controllers;
using VoiceBox.Assistant.Runtime.Users;
using VoiceBox.Assistant.SpeakerEnrollment;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.TTSService;
using VoiceBox.Core.Services.TTSService.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// Comprehensive black-box tests covering VoiceBox.Assistant's multi-user mechanism:
/// - Default user slot (voiceprint OFF) vs enrolled multi-user slots (voiceprint ON)
/// - Composition validation (VBX-COMP-020, VoiceAssistantUserOptions)
/// - 1:N open-set SpeakerVerifier (Top-1/Top-2 margin, H1/H2 cross-speaker switch, anti-stickiness prior)
/// - Multi-user SpeakerRegistryStore &amp; SpeakerEnrollmentCoordinator collision blocking/warnings
/// - End-to-end VoiceAssistant per-user session isolation, event ordering (EO-22~EO-25), per-user TTS,
///   continuous conversation switch locking, dual-track hybrid playback barge-in, private background
///   message gating &amp; inbox draining, and warm slot LRU eviction.
/// </summary>
public sealed class MultiUserAssistantTests
{
    private const int SampleRate = 16000;

    private static readonly float[] AliceEmbedding = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
    private static readonly float[] BobEmbedding = FakeSpeakerService.Normalize([0f, 1f, 0f, 0f]);
    private static readonly float[] StrangerEmbedding = FakeSpeakerService.Normalize([0f, 0f, 1f, 0f]);

    // -------------------------------------------------------------------------
    // Group A: Builder & Composition Validation
    // -------------------------------------------------------------------------

    [Fact]
    public async Task Build_VoiceprintEnabledWithSingleConversationSession_ThrowsVbxComp020()
    {
        // Arrange
        string registryDir = CreateTempDirectory("comp020");
        try
        {
            using var speaker = new FakeSpeakerService();
            var duplex = new MultiUserTestDuplexService();
            await SeedUserRegistryAsync(registryDir, speaker, duplex, [new(new AssistantUserProfile("alice", "Alice"), AliceEmbedding)]);

            VoiceAssistantBuilder builder = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(new FakeVadService())
                .UseAsr(new FakeAsrService())
                .UseConversation(new FakeConversationSession())
                .UseTts(new FakeTtsService())
                .AddSpeakerVerification(speaker, s => s.RegistryDirectory = registryDir);

            // Act
            AssistantCompositionException ex = Assert.Throws<AssistantCompositionException>(() => builder.Build());

            // Assert
            Assert.Equal("VBX-COMP-020", ex.Code);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task VoiceAssistant_VoiceprintDisabledWithSingleConversation_RoutesToDefaultUserSlotWithoutDisposingBorrowedSession()
    {
        // Arrange
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var asr = new FakeAsrService { ResultText = "默认用户测试" };
        var borrowedSession = new RecordingConversationSession("default", "收到默认消息");
        var tts = new RecordingTtsService();
        var defaultProfile = new AssistantUserProfile("default", "默认访客", role: "guest", ttsVoice: "voice-default", ttsSpeed: 1.05f);

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(borrowedSession)
            .UseTts(tts)
            .UseOptions(o => o.Users.DefaultUser = defaultProfile)
            .Build();

        UserSpokeEventArgs? spokeEvent = null;
        ResponsePlayedEventArgs? replyEvent = null;
        var idleAfterReply = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.UserSpoke += (_, e) => spokeEvent = e;
        assistant.ResponsePlayed += (_, e) => replyEvent = e;
        assistant.StateChanged += (_, e) =>
        {
            if (replyEvent is not null && e.To == AssistantState.Idle)
                idleAfterReply.TrySetResult(true);
        };

        // Act
        await assistant.StartAsync();
        Assert.Single(assistant.RegisteredUsers);
        Assert.Equal("default", assistant.RegisteredUsers[0].UserId);
        Assert.NotNull(assistant.ActiveUser);
        Assert.Equal("default", assistant.ActiveUser!.UserId);
        Assert.Equal("默认访客", assistant.ActiveUser.DisplayName);
        Assert.False(assistant.ActiveUser.IsAuthenticated);

        float[] speech = CreateSpeechWave(4800);
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(speech);
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(300));
        await idleAfterReply.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await assistant.StopAsync();
        assistant.Dispose();

        // Assert
        Assert.NotNull(spokeEvent);
        Assert.Equal("default", spokeEvent!.User.UserId);
        Assert.False(spokeEvent.User.IsAuthenticated);
        Assert.NotNull(replyEvent);
        Assert.Equal("default", replyEvent!.User.UserId);
        Assert.Single(borrowedSession.ReceivedRequests);
        Assert.Equal("default", borrowedSession.ReceivedRequests[0].User.UserId);
        Assert.False(borrowedSession.ReceivedRequests[0].User.IsAuthenticated);
        Assert.False(borrowedSession.Disposed);
        Assert.Contains(tts.Requests, static r => r.Options?.Voice == "voice-default" && Math.Abs((r.Options?.Speed ?? 0f) - 1.05f) < 1e-4f);
    }

    [Fact]
    public async Task VoiceAssistant_VoiceprintDisabledWithConversationFactory_UsesDefaultUserSlotAndDisposesOwnedSession()
    {
        // Arrange
        var record = new FakeAudioRecordService();
        var play = new FakeAudioPlayService();
        var vad = new FakeVadService { WriteAudioToPipeline = samples => record.EmitData(samples) };
        var asr = new FakeAsrService { ResultText = "工厂默认会话" };
        RecordingConversationSession? createdSession = null;
        var factory = new FakeConversationSessionFactory(user =>
        {
            createdSession = new RecordingConversationSession(user.UserId, "来自工厂");
            return createdSession;
        });

        using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
            .UseAudio(record, play)
            .UseVad(vad)
            .UseAsr(asr)
            .UseConversation(factory)
            .UseTts(new FakeTtsService())
            .Build();

        var replied = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
        assistant.ResponsePlayed += (_, e) => replied.TrySetResult(e);

        // Act
        await assistant.StartAsync();
        Assert.Empty(factory.CreatedUsers);

        float[] speech = CreateSpeechWave(4800);
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(speech);
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(300));
        ResponsePlayedEventArgs reply = await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
        await assistant.StopAsync();
        assistant.Dispose();

        // Assert
        Assert.Equal(ConversationUser.DefaultUserId, reply.User.UserId);
        Assert.NotNull(createdSession);
        Assert.Single(createdSession!.ReceivedRequests);
        Assert.Equal(ConversationUser.DefaultUserId, createdSession.ReceivedRequests[0].User.UserId);
        Assert.True(createdSession.Disposed);
    }

    [Theory]
    [InlineData(-1, 15, 16)]
    [InlineData(8, -1, 16)]
    [InlineData(8, 15, 0)]
    [InlineData(8, 15, -2)]
    public void ValidateOptions_InvalidUserOptions_ThrowsArgumentException(int maxWarmSlots, int idleMinutes, int inboxCapacity)
    {
        // Arrange
        var options = new VoiceAssistantOptions
        {
            Users = new VoiceAssistantUserOptions
            {
                MaxCachedSlots = maxWarmSlots,
                SlotIdleTimeout = TimeSpan.FromMinutes(idleMinutes),
                PendingBackgroundInboxCapacity = inboxCapacity,
            },
        };

        // Act & Assert
        Assert.Throws<ArgumentException>(() => VoiceAssistantBuilder.ValidateOptions(options));
    }

    [Fact]
    public void ValidateOptions_ZeroMaxWarmSlotsAndZeroIdleTimeout_AreAllowedToDisableEviction()
    {
        // Arrange
        var options = new VoiceAssistantOptions
        {
            Users = new VoiceAssistantUserOptions
            {
                MaxCachedSlots = 0,
                SlotIdleTimeout = TimeSpan.Zero,
                PendingBackgroundInboxCapacity = 1,
            },
        };

        // Act & Assert (does not throw)
        VoiceAssistantBuilder.ValidateOptions(options);
    }

    // -------------------------------------------------------------------------
    // Group B: 1:N SpeakerVerifier Open-Set, Margin Gate, Mid-Utterance Switch & Anti-Stickiness
    // -------------------------------------------------------------------------

    [Fact]
    public async Task SpeakerVerifier_MultiUserOpenSet_DistinguishesAliceAndBobAndRejectsStranger()
    {
        // Arrange
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(1.60f), CompetitorMargin = 0.75f };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechWave(8000);

            // Act 1: Alice speaks
            service.SetCaptureEmbedding(AliceEmbedding);
            verifier.OnSpeakerCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult aliceResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            // Act 2: Bob speaks
            service.SetCaptureEmbedding(BobEmbedding);
            verifier.OnSpeakerCapture(CreateFrame(1, 8000, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult bobResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 8000, 16000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            // Act 3: Stranger speaks
            service.SetCaptureEmbedding(StrangerEmbedding);
            verifier.OnSpeakerCapture(CreateFrame(1, 16000, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult strangerResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 16000, 24000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            // Assert
            Assert.Equal(SpeakerVerificationStatus.Match, aliceResult.Status);
            Assert.Equal("alice", aliceResult.MatchedUserId);
            Assert.Equal("bob", aliceResult.RunnerUpUserId);
            Assert.True(aliceResult.MarginZ >= options.CompetitorMargin);

            Assert.Equal(SpeakerVerificationStatus.Match, bobResult.Status);
            Assert.Equal("bob", bobResult.MatchedUserId);
            Assert.Equal("alice", bobResult.RunnerUpUserId);
            Assert.True(bobResult.MarginZ >= options.CompetitorMargin);

            Assert.Equal(SpeakerVerificationStatus.Mismatch, strangerResult.Status);
            Assert.Null(strangerResult.MatchedUserId);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_Top1Top2WithinCompetitorMargin_RejectsAsAmbiguousSpeakerConflict()
    {
        // Arrange: Two close speakers whose midpoint clears the absolute Z-score threshold for BOTH,
        // so the Top-1/Top-2 CompetitorMargin gate must fail closed with AmbiguousSpeakerConflict.
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(1.20f), CompetitorMargin = 0.75f };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));
        float[] closeBob = FakeSpeakerService.Normalize([0.90f, 0.4359f, 0f, 0f]);
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, closeBob),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] midpoint = FakeSpeakerService.Normalize([0.975f, 0.222f, 0f, 0f]);
            service.SetCaptureEmbedding(midpoint);
            float[] speech = CreateSpeechWave(8000);
            verifier.OnSpeakerCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));

            // Act
            SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            // Assert
            Assert.Equal(SpeakerVerificationStatus.InsufficientEvidence, result.Status);
            Assert.Equal(SpeakerVerificationReason.AmbiguousSpeakerConflict, result.Reason);
            Assert.Null(result.MatchedUserId);
            Assert.True(result.MarginZ < options.CompetitorMargin);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_MidUtteranceSpeakerSwitchAliceToBob_RejectsAsAmbiguousSpeakerConflict()
    {
        // Arrange: First 600ms of utterance produces Alice's embedding, remaining 600ms produces Bob's embedding (H1 != H2).
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        int stepIndex = 0;
        service.StepEmbeddingSelector = _ => Interlocked.Increment(ref stepIndex) <= 28 ? AliceEmbedding : BobEmbedding;

        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(1.20f), CompetitorMargin = 0.75f };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechWave(19200); // 1.2s (> HalfSplitMinSpeechMs = 800ms)
            verifier.OnSpeakerCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));

            // Act
            SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 19200, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            // Assert
            Assert.NotEqual(SpeakerVerificationStatus.Match, result.Status);
            Assert.Null(result.MatchedUserId);
            Assert.Equal(SpeakerVerificationReason.AmbiguousSpeakerConflict, result.Reason);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public async Task SpeakerVerifier_RecentSpeakerPrior_AntiStickiness_DoesNotStealBobTurnAfterAlice()
    {
        // Arrange: Alice speaks first (activating recent prior for Alice), then Bob immediately speaks.
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(500), Thresholds = new(1.60f), RecentSpeakerPriorWindow = TimeSpan.FromMilliseconds(15_000) };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, false, true));
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            float[] speech = CreateSpeechWave(9600);
            service.SetCaptureEmbedding(AliceEmbedding);
            verifier.OnSpeakerCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult aliceResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 0, 9600, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));
            Assert.Equal(SpeakerVerificationStatus.Match, aliceResult.Status);
            Assert.Equal("alice", aliceResult.MatchedUserId);

            // Act: Bob speaks immediately after Alice while Alice's prior window is still hot.
            service.SetCaptureEmbedding(BobEmbedding);
            verifier.OnSpeakerCapture(CreateFrame(1, 9600, speech, descriptor.FrontendFingerprint));
            SpeakerVerificationResult bobResult = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.SingleTalk, 1, 9600, 19200, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            // Assert: Must identify Bob cleanly without Alice's prior hijacking Bob's turn.
            Assert.Equal(SpeakerVerificationStatus.Match, bobResult.Status);
            Assert.Equal("bob", bobResult.MatchedUserId);
            Assert.False(bobResult.UsedRecentSpeakerPrior);
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    [Fact]
    public void SpeakerVerifier_TryGetConditioningEmbedding_ReturnsPerUserNormalizedEmbeddings()
    {
        // Arrange
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, new VoiceAssistantSpeakerOptions(), SampleRate, 1, new SpeakerPurposeSet(false, true, true));
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance);

        // Act & Assert
        Assert.True(verifier.TryGetConditioningEmbedding("alice", out ReadOnlyMemory<float> aliceCond));
        Assert.True(verifier.TryGetConditioningEmbedding("bob", out ReadOnlyMemory<float> bobCond));
        Assert.False(verifier.TryGetConditioningEmbedding("charlie", out ReadOnlyMemory<float> missingCond));
        Assert.True(missingCond.IsEmpty);
        Assert.True(SpeakerEmbeddingMath.CosineSimilarity(aliceCond.Span, AliceEmbedding) > 0.999f);
        Assert.True(SpeakerEmbeddingMath.CosineSimilarity(bobCond.Span, BobEmbedding) > 0.999f);
        Assert.True(MathF.Abs(SpeakerEmbeddingMath.CosineSimilarity(aliceCond.Span, bobCond.Span)) < 0.01f);
    }

    // -------------------------------------------------------------------------
    // Group C: Multi-User SpeakerRegistryStore & Enrollment Collision Detection
    // -------------------------------------------------------------------------

    [Fact]
    public async Task SpeakerEnrollmentCoordinator_DistinctUsers_PersistsRegistryAndSupportsRemoval()
    {
        // Arrange
        string registryDir = CreateTempDirectory("enroll-multi");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new SimpleEnergyVad(SampleRate);
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var speakerOptions = new VoiceAssistantSpeakerOptions { RegistryDirectory = registryDir, Thresholds = new(1.60f), MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
            var enrollOptions = CreateFastEnrollmentOptions();
            var coordinator = new SpeakerEnrollmentCoordinator(audio, vad, speaker, speakerOptions, enrollOptions);

            // Act: Enroll Alice, then Bob
            var alice = new AssistantUserProfile("alice", "爱丽丝", role: "owner", ttsVoice: "voice-alice", ttsSpeed: 1.1f);
            var bob = new AssistantUserProfile("bob", "鲍勃", role: "member", ttsVoice: "voice-bob", ttsSpeed: 0.95f);

            SpeakerEnrollmentResult aliceRes = await EnrollSyntheticUserAsync(coordinator, audio, speaker, alice, AliceEmbedding);
            SpeakerEnrollmentResult bobRes = await EnrollSyntheticUserAsync(coordinator, audio, speaker, bob, BobEmbedding);

            IReadOnlyList<AssistantUserProfile> listed = coordinator.ListRegisteredUsers();
            Assert.Equal(2, listed.Count);
            Assert.Equal("alice", aliceRes.UserId);
            Assert.Equal("bob", bobRes.UserId);
            Assert.Empty(aliceRes.CollisionWarnings);
            Assert.Empty(bobRes.CollisionWarnings);
            Assert.True(coordinator.HasUsableProfile("alice"));
            Assert.True(coordinator.HasUsableProfile("bob"));
            Assert.True(File.Exists(SpeakerRegistryStore.ResolveRegistryFilePath(registryDir)));
            Assert.True(File.Exists(SpeakerRegistryStore.ResolveUserProfilePath(registryDir, "alice")));
            Assert.True(File.Exists(SpeakerRegistryStore.ResolveUserProfilePath(registryDir, "bob")));

            // Act: Remove Bob
            bool removed = await coordinator.RemoveUserAsync("bob");

            // Assert
            Assert.True(removed);
            Assert.False(await coordinator.RemoveUserAsync("bob"));
            IReadOnlyList<AssistantUserProfile> remaining = coordinator.ListRegisteredUsers();
            AssistantUserProfile only = Assert.Single(remaining);
            Assert.Equal("alice", only.UserId);
            Assert.Equal("voice-alice", only.TtsVoice);
            Assert.Equal(1.1f, only.TtsSpeed);
            Assert.False(File.Exists(SpeakerRegistryStore.ResolveUserProfilePath(registryDir, "bob")));
            Assert.True(coordinator.HasUsableProfile("alice"));
            Assert.False(coordinator.HasUsableProfile("bob"));
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task SpeakerEnrollmentCoordinator_CollidingVoiceprint_ThrowsSpeakerCollisionWithExistingUser()
    {
        // Arrange
        string registryDir = CreateTempDirectory("enroll-collision-block");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new SimpleEnergyVad(SampleRate);
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var speakerOptions = new VoiceAssistantSpeakerOptions { RegistryDirectory = registryDir, Thresholds = new(1.60f), MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
            var enrollOptions = CreateFastEnrollmentOptions();
            var coordinator = new SpeakerEnrollmentCoordinator(audio, vad, speaker, speakerOptions, enrollOptions);

            await EnrollSyntheticUserAsync(coordinator, audio, speaker, new AssistantUserProfile("alice", "Alice"), AliceEmbedding);

            // Act: Attempt to enroll Charlie with virtually identical embedding to Alice -> must fail closed!
            float[] colliding = FakeSpeakerService.Normalize([0.995f, 0.09f, 0f, 0f]);
            SpeakerEnrollmentException ex = await Assert.ThrowsAsync<SpeakerEnrollmentException>(
                () => EnrollSyntheticUserAsync(coordinator, audio, speaker, new AssistantUserProfile("charlie", "Charlie"), colliding));

            // Assert
            Assert.Equal(SpeakerEnrollmentReasonCode.SpeakerCollisionWithExistingUser, ex.Reason);
            AssistantUserProfile soleUser = Assert.Single(coordinator.ListRegisteredUsers());
            Assert.Equal("alice", soleUser.UserId);
            Assert.False(File.Exists(SpeakerRegistryStore.ResolveUserProfilePath(registryDir, "charlie")));
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task SpeakerEnrollmentCoordinator_NearCollisionVoiceprint_SucceedsWithCollisionWarning()
    {
        // Arrange: Compute an embedding whose cross-speaker AS-Norm Z sits strictly inside [warnThreshold, blockThreshold).
        string registryDir = CreateTempDirectory("enroll-collision-warn");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new SimpleEnergyVad(SampleRate);
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var speakerOptions = new VoiceAssistantSpeakerOptions { RegistryDirectory = registryDir, Thresholds = new(2.60f), MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
            SpeakerPrototypeBank aliceBank = CreateBank(AliceEmbedding);
            float[] nearVector = FindVectorInCrossZRange(speaker, aliceBank, speakerOptions, minZ: 1.55f, maxZ: 2.15f);

            var enrollOptions = CreateFastEnrollmentOptions();
            enrollOptions.CollisionRejectMargin = 0.30f; // block >= 2.30Z
            enrollOptions.CollisionWarningMargin = 1.00f;            // warn >= 1.30Z
            var coordinator = new SpeakerEnrollmentCoordinator(audio, vad, speaker, speakerOptions, enrollOptions);

            await EnrollSyntheticUserAsync(coordinator, audio, speaker, new AssistantUserProfile("alice", "Alice"), AliceEmbedding);

            // Act
            SpeakerEnrollmentResult result = await EnrollSyntheticUserAsync(coordinator, audio, speaker, new AssistantUserProfile("twin", "Twin"), nearVector);

            // Assert
            Assert.Equal("twin", result.UserId);
            SpeakerCollisionWarning warning = Assert.Single(result.CollisionWarnings);
            Assert.Equal("alice", warning.ExistingUserId);
            Assert.Equal("Alice", warning.ExistingDisplayName);
            Assert.True(float.IsFinite(warning.CrossScoreZ) && warning.CrossScoreZ >= 1.30f && warning.CrossScoreZ < 2.30f);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    // -------------------------------------------------------------------------
    // Group D: End-to-End Multi-User VoiceAssistant Isolation, Events, TTS, Barge-In & Privacy Gate
    // -------------------------------------------------------------------------

    [Fact]
    public async Task VoiceAssistant_MultiUserSingleTalk_IsolatesSessionsAppliesPerUserTtsAndOrdersActiveUserChangedBeforeUserSpoke()
    {
        // Arrange
        string registryDir = CreateTempDirectory("e2e-single-talk");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new MultiUserTestDuplexService();
            var aliceProfile = new AssistantUserProfile("alice", "爱丽丝", role: "owner", ttsVoice: "voice-alice", ttsSpeed: 1.15f);
            var bobProfile = new AssistantUserProfile("bob", "鲍勃", role: "member", ttsVoice: "voice-bob", ttsSpeed: 0.90f);
            await SeedUserRegistryAsync(registryDir, speaker, duplex, [new(aliceProfile, AliceEmbedding), new(bobProfile, BobEmbedding)]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService();
            var tts = new RecordingTtsService();
            var sessions = new ConcurrentDictionary<string, RecordingConversationSession>(StringComparer.Ordinal);
            var factory = new FakeConversationSessionFactory(user =>
            {
                var session = new RecordingConversationSession(user.UserId, $"回复给{user.DisplayName}");
                sessions[user.UserId] = session;
                return session;
            });

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(tts)
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .Build();

            var orderedEvents = new List<string>();
            var eventLock = new object();
            TaskCompletionSource<bool> turnIdle = new(TaskCreationOptions.RunContinuationsAsynchronously);
            var rejectedEvent = new TaskCompletionSource<SpeakerRejectedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);

            assistant.ActiveUserChanged += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"ActiveUserChanged:{e.PreviousUser?.UserId ?? "none"}->{e.CurrentUser?.UserId ?? "none"}:{e.Reason}");
            };
            assistant.UserSpoke += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"UserSpoke:{e.User.UserId}:{e.Text}");
            };
            assistant.ResponseGenerated += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"ResponseGenerated:{e.User.UserId}:{e.Text}");
            };
            assistant.ResponsePlayed += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"Replied:{e.User.UserId}:{e.Text}");
            };
            assistant.SpeakerRejected += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"SpeakerRejected:{e.Stage}:{e.Reason}");
                rejectedEvent.TrySetResult(e);
            };
            assistant.StateChanged += (_, e) =>
            {
                if (e.From != AssistantState.Idle && e.To == AssistantState.Idle)
                    turnIdle.TrySetResult(true);
            };

            await assistant.StartAsync();
            Assert.Equal(2, assistant.RegisteredUsers.Count);
            Assert.Null(assistant.ActiveUser);

            // Act 1: Alice speaks
            speaker.SetCaptureEmbedding(AliceEmbedding);
            asr.ResultText = "爱丽丝的私密提问";
            EmitCompleteSingleTalkTurn(duplex, vad);
            await turnIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal("alice", assistant.ActiveUser?.UserId);

            // Act 2: Bob speaks next
            turnIdle = new(TaskCreationOptions.RunContinuationsAsynchronously);
            speaker.SetCaptureEmbedding(BobEmbedding);
            asr.ResultText = "鲍勃的公开提问";
            EmitCompleteSingleTalkTurn(duplex, vad);
            await turnIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal("bob", assistant.ActiveUser?.UserId);

            // Act 3: Stranger speaks -> must reject cleanly without calling any session
            turnIdle = new(TaskCreationOptions.RunContinuationsAsynchronously);
            speaker.SetCaptureEmbedding(StrangerEmbedding);
            asr.ResultText = "陌生人越权指令";
            EmitCompleteSingleTalkTurn(duplex, vad);
            SpeakerRejectedEventArgs rejected = await rejectedEvent.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await turnIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

            await assistant.StopAsync();

            // Assert: Strict session isolation
            Assert.Equal(2, sessions.Count);
            RecordingConversationSession aliceSession = sessions["alice"];
            RecordingConversationSession bobSession = sessions["bob"];
            ConversationRequest aliceReq = Assert.Single(aliceSession.ReceivedRequests);
            ConversationRequest bobReq = Assert.Single(bobSession.ReceivedRequests);
            Assert.Equal("alice", aliceReq.User.UserId);
            Assert.Equal("爱丽丝", aliceReq.User.DisplayName);
            Assert.True(aliceReq.User.IsAuthenticated);
            Assert.Equal("爱丽丝的私密提问", aliceReq.Text);
            Assert.Equal("bob", bobReq.User.UserId);
            Assert.Equal("鲍勃", bobReq.User.DisplayName);
            Assert.True(bobReq.User.IsAuthenticated);
            Assert.Equal("鲍勃的公开提问", bobReq.Text);

            // Assert: Per-user TTS routing
            Assert.Contains(tts.Requests, static r => r.Text.Contains("爱丽丝") && r.Options?.Voice == "voice-alice" && Math.Abs((r.Options?.Speed ?? 0f) - 1.15f) < 1e-4f);
            Assert.Contains(tts.Requests, static r => r.Text.Contains("鲍勃") && r.Options?.Voice == "voice-bob" && Math.Abs((r.Options?.Speed ?? 0f) - 0.90f) < 1e-4f);

            // Assert: Strict EO-22 / EO-23 event ordering (ActiveUserChanged strictly precedes UserSpoke)
            string[] snapshot;
            lock (eventLock)
                snapshot = orderedEvents.ToArray();
            int aliceSwitchIdx = Array.IndexOf(snapshot, "ActiveUserChanged:none->alice:SingleTalk");
            int aliceSpokeIdx = Array.IndexOf(snapshot, "UserSpoke:alice:爱丽丝的私密提问");
            int aliceReplyIdx = Array.IndexOf(snapshot, "Replied:alice:回复给爱丽丝");
            int bobSwitchIdx = Array.IndexOf(snapshot, "ActiveUserChanged:alice->bob:SingleTalk");
            int bobSpokeIdx = Array.IndexOf(snapshot, "UserSpoke:bob:鲍勃的公开提问");
            int bobReplyIdx = Array.IndexOf(snapshot, "Replied:bob:回复给鲍勃");
            Assert.True(aliceSwitchIdx >= 0 && aliceSwitchIdx < aliceSpokeIdx && aliceSpokeIdx < aliceReplyIdx);
            Assert.True(bobSwitchIdx > aliceReplyIdx && bobSwitchIdx < bobSpokeIdx && bobSpokeIdx < bobReplyIdx);
            Assert.DoesNotContain(snapshot, static e => e.Contains("陌生人越权指令", StringComparison.Ordinal));
            Assert.Equal(SpeakerRejectionStage.SingleTalk, rejected.Stage);
            Assert.Equal(SpeakerRejectionReason.UnknownSpeaker, rejected.Reason);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task VoiceAssistant_AllowContinuousConversationUserSwitchFalse_RejectsOtherUserDuringContinuousConversation()
    {
        // Arrange: Wakeup enabled, AllowContinuousConversationSwitch = false -> Bob is blocked during Alice's continuous session.
        string registryDir = CreateTempDirectory("e2e-cc-lock");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new MultiUserTestDuplexService();
            await SeedUserRegistryAsync(
                registryDir,
                speaker,
                duplex,
                [
                    new(new AssistantUserProfile("alice", "Alice"), AliceEmbedding),
                    new(new AssistantUserProfile("bob", "Bob"), BobEmbedding),
                ]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService();
            var wakeup = new FakeWakeupService();
            var sessions = new ConcurrentDictionary<string, RecordingConversationSession>(StringComparer.Ordinal);
            var factory = new FakeConversationSessionFactory(user =>
            {
                var session = new RecordingConversationSession(user.UserId, "好的");
                sessions[user.UserId] = session;
                return session;
            });

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(new FakeTtsService())
                .AddWakeup(wakeup)
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .UseOptions(o =>
                {
                    o.Wakeup.EnableContinuousConversation = true;
                    o.Wakeup.IdleTimeout = TimeSpan.FromMinutes(2);
                    o.Users.AllowContinuousConversationSwitch = false;
                })
                .Build();

            var aliceWakeup = new TaskCompletionSource<AssistantWakeupDetectedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var aliceWakeupTurnReplied = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var aliceIdleAfterWakeup = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bobRejected = new TaskCompletionSource<SpeakerRejectedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bobReturnedIdle = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            int bobAttemptStarted = 0;
            int bobLeftIdle = 0;
            int rejectObserved = 0;

            assistant.WakeupDetected += (_, e) => aliceWakeup.TrySetResult(e);
            assistant.ResponsePlayed += (_, e) =>
            {
                if (e.User.UserId == "alice")
                    aliceWakeupTurnReplied.TrySetResult(e);
            };
            assistant.SpeakerRejected += (_, e) =>
            {
                Interlocked.Exchange(ref rejectObserved, 1);
                bobRejected.TrySetResult(e);
            };
            assistant.StateChanged += (_, e) =>
            {
                if (aliceWakeupTurnReplied.Task.IsCompleted && e.To == AssistantState.Idle)
                    aliceIdleAfterWakeup.TrySetResult(true);
                if (Volatile.Read(ref bobAttemptStarted) == 1 && e.To != AssistantState.Idle)
                    Interlocked.Exchange(ref bobLeftIdle, 1);
                if (Volatile.Read(ref rejectObserved) == 1 && e.To == AssistantState.Idle)
                    bobReturnedIdle.TrySetResult(true);
            };

            await assistant.StartAsync();

            // Act 1: Alice wakes up the assistant with pure wake word (enters ContinuousConversation with focus = Alice).
            speaker.SetCaptureEmbedding(AliceEmbedding);
            wakeup.EmitOnNextFeed = true;
            float[] wakeSpeech = CreateSpeechWave(14400);
            _ = duplex.EmitIdentityAndProcessed(wakeSpeech);
            // Feed enough post-trigger audio so WakeupSessionGate completes Alice's speaker auth.
            for (int i = 0; i < 6 && !aliceWakeup.Task.IsCompleted; i++)
            {
                _ = duplex.EmitIdentityAndProcessed(CreateSpeechWave(3200));
                await Task.WhenAny(aliceWakeup.Task, Task.Delay(30));
            }
            AssistantWakeupDetectedEventArgs wakeEvent = await aliceWakeup.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal("alice", wakeEvent.User.UserId);
            Assert.Equal(AssistantWakeMode.ContinuousConversation, assistant.WakeMode);
            Assert.Equal("alice", assistant.ActiveUser?.UserId);

            // Settle Alice's pure-wakeup keyword turn back to Idle before Bob attempts to speak in Act 2.
            // (DefaultFollowUpWindowMs = 700ms after wakeEnd; 900ms already emitted -> 4800 more samples = 300ms crosses 1100ms.)
            _ = duplex.EmitIdentityAndProcessed(new float[4800]);
            _ = await aliceWakeupTurnReplied.Task.WaitAsync(TimeSpan.FromSeconds(5));
            if (assistant.State != AssistantState.Idle)
                _ = await aliceIdleAfterWakeup.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal(AssistantState.Idle, assistant.State);

            // Act 2: Bob tries to speak during Alice's locked continuous conversation -> must be rejected!
            Interlocked.Exchange(ref bobAttemptStarted, 1);
            speaker.SetCaptureEmbedding(BobEmbedding);
            asr.ResultText = "鲍勃试图抢话";
            EmitCompleteSingleTalkTurn(duplex, vad);
            SpeakerRejectedEventArgs rejected = await bobRejected.Task.WaitAsync(TimeSpan.FromSeconds(5));
            if (Volatile.Read(ref bobLeftIdle) == 1 || assistant.State != AssistantState.Idle)
                await bobReturnedIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal(AssistantState.Idle, assistant.State);
            await assistant.StopAsync();

            // Assert
            Assert.Equal(SpeakerRejectionStage.SingleTalk, rejected.Stage);
            Assert.False(sessions.ContainsKey("bob"));
            Assert.Equal("alice", assistant.ActiveUser?.UserId);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task VoiceAssistant_DualTrackBargeIn_BobInterruptsAlicePlayback_CancelsAliceAndSwitchesToBob()
    {
        // Arrange: Alice is speaking (playback held open); DTD was dynamically bound to Alice's embedding.
        // Bob speaks during playback -> DTD reports RejectImpostor (against Alice) + generic Action=Interrupt,
        // so dual-track hybrid falls through to 1:N StreamingSpeakerLane, identifies Bob, stops Alice, and routes to Bob!
        string registryDir = CreateTempDirectory("e2e-dualtrack-bargein");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new MultiUserTestDuplexService();
            await SeedUserRegistryAsync(
                registryDir,
                speaker,
                duplex,
                [
                    new(new AssistantUserProfile("alice", "Alice"), AliceEmbedding),
                    new(new AssistantUserProfile("bob", "Bob"), BobEmbedding),
                ]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService { ResultText = "爱丽丝请讲个故事" };
            var tts = new ControllablePlaybackTtsService();
            var detector = new DualTrackScriptedBargeInDetector(embeddingDim: 4);
            var sessions = new ConcurrentDictionary<string, RecordingConversationSession>(StringComparer.Ordinal);
            var factory = new FakeConversationSessionFactory(user =>
            {
                var session = new RecordingConversationSession(user.UserId, user.UserId == "alice" ? "从前有座山很长的故事。" : "鲍勃打断已处理。");
                sessions[user.UserId] = session;
                return session;
            });

            var probe = new VoiceAssistantBenchmarkProbe();
            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(tts)
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .AddBargeIn(new FakeDelayEstimatorFactory(), b =>
                {
                    b.StartupGuard = TimeSpan.Zero;
                    b.MinDuration = TimeSpan.Zero;
                })
                .UseOptions(o =>
                {
                    o.PlaybackPreRoll = TimeSpan.Zero;
                    o.PlaybackTailBuffer = TimeSpan.Zero;
                    o.ListeningMinDuration = TimeSpan.Zero;
                    o.ListeningMinRms = 0f;
                })
                .BuildForBenchmark(TimeProvider.System, probe, playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(detector));

            var orderedEvents = new List<string>();
            var eventLock = new object();
            var aliceSpeaking = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bargeInAccepted = new TaskCompletionSource<BargeInStateChangedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bobReplied = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);

            assistant.StateChanged += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"State:{e.From}->{e.To}");
                if (e.To == AssistantState.Speaking && !aliceSpeaking.Task.IsCompleted)
                    aliceSpeaking.TrySetResult(true);
            };
            assistant.BargeInStateChanged += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"BargeIn:{e.Stage}:{e.User?.UserId ?? "none"}");
                if (e.Stage == BargeInStage.Accepted)
                    bargeInAccepted.TrySetResult(e);
            };
            assistant.ActiveUserChanged += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"ActiveUserChanged:{e.PreviousUser?.UserId ?? "none"}->{e.CurrentUser?.UserId ?? "none"}:{e.Reason}");
            };
            assistant.UserSpoke += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"UserSpoke:{e.User.UserId}:{e.Text}");
            };
            assistant.ResponsePlayed += (_, e) =>
            {
                lock (eventLock)
                    orderedEvents.Add($"Replied:{e.User.UserId}:{e.Text}");
                if (e.User.UserId == "bob")
                    bobReplied.TrySetResult(e);
            };

            await assistant.StartAsync();

            // Act 1: Alice initiates a turn and enters Speaking (playback held open by ControllablePlaybackTtsService + duplex).
            tts.HoldPlayback = true;
            duplex.HoldPlaying = true;
            speaker.SetCaptureEmbedding(AliceEmbedding);
            EmitCompleteSingleTalkTurn(duplex, vad);
            await aliceSpeaking.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Verify DTD was dynamically conditioned on Alice's embedding!
            Assert.NotNull(detector.LastConditioningEmbedding);
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(detector.LastConditioningEmbedding!, AliceEmbedding) > 0.999f);

            // Act 2: Bob interrupts Alice while Alice's TTS is playing.
            // Configure DTD to emit RejectImpostor against Alice's conditioning embedding + generic Action=Interrupt!
            tts.HoldPlayback = false;
            speaker.SetCaptureEmbedding(BobEmbedding);
            asr.ResultText = "鲍勃打断说停一下";
            detector.NextTier = SpeakerConditionedDtdTier.RejectImpostor;
            detector.NextAction = BargeInAction.Interrupt;
            detector.NextHasNearEnd = true;

            // Feed duplex + identity frames for Bob until dual-track 1:N confirmation accepts Bob's barge-in.
            const int hop = 320;
            float[] renderChunk = CreateSpeechWave(hop, amplitude: 0.12f);
            float[] bobChunk = CreateSpeechWave(hop, amplitude: 0.25f);
            long bobStart = duplex.CurrentCapturePosition;
            for (int i = 0; i < 60 && !bargeInAccepted.Task.IsCompleted; i++)
            {
                duplex.EmitDuplexAndIdentity(bobChunk, renderChunk);
                await Task.WhenAny(bargeInAccepted.Task, Task.Delay(15));
            }
            BargeInStateChangedEventArgs accepted = await bargeInAccepted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            duplex.HoldPlaying = false;

            // Finish Bob's barge-in speech via VAD speech-ended so ASR completes and routes to Bob's session.
            long bobEnd = duplex.CurrentCapturePosition;
            vad.EmitSpeechEnded(new AudioSegment(1, bobStart, bobEnd), TimeSpan.FromMilliseconds((bobEnd - bobStart) * 1000.0 / SampleRate));

            ResponsePlayedEventArgs bobReply = await bobReplied.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await assistant.StopAsync();

            // Assert: Accepted speaker is Bob, Alice's playback was cleared, EO-24 ordering holds, and Bob's session got Bob's text.
            Assert.Equal("bob", accepted.User?.UserId);
            Assert.True(duplex.ClearQueueCount >= 1);
            Assert.Equal("bob", bobReply.User.UserId);
            Assert.Contains("鲍勃", bobReply.Text);

            Assert.True(sessions.TryGetValue("bob", out RecordingConversationSession? bobSession));
            ConversationRequest bobReq = Assert.Single(bobSession!.ReceivedRequests);
            Assert.Equal("bob", bobReq.User.UserId);
            Assert.Equal("鲍勃打断说停一下", bobReq.Text);
            Assert.Equal(ConversationTurnTriggerKind.BargeIn, bobReq.Metadata?.TriggerKind);

            // Verify EO-24 ordering: BargeIn:Accepted:bob -> ActiveUserChanged:alice->bob:BargeIn -> State:Speaking->Listening -> UserSpoke:bob
            string[] snapshot;
            lock (eventLock)
                snapshot = orderedEvents.ToArray();
            int acceptedIdx = Array.IndexOf(snapshot, "BargeIn:Accepted:bob");
            int switchIdx = Array.IndexOf(snapshot, "ActiveUserChanged:alice->bob:BargeIn");
            int stateListenIdx = Array.IndexOf(snapshot, "State:Speaking->Listening");
            int bobSpokeIdx = Array.IndexOf(snapshot, "UserSpoke:bob:鲍勃打断说停一下");
            Assert.True(acceptedIdx >= 0 && acceptedIdx < switchIdx && switchIdx < stateListenIdx && stateListenIdx < bobSpokeIdx);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task VoiceAssistant_DualTrackBargeIn_ActiveSpeakerAliceFastConfirmsViaConditionedDtdWithoutSwitchingUser()
    {
        // Arrange (Track 1 fast path): Alice is speaking (DTD dynamically bound to Alice's conditioning embedding);
        // Alice herself interrupts -> DTD emits SpeakerConditionedDtdTier.FastConfirm -> stops immediately & routes to Alice!
        string registryDir = CreateTempDirectory("e2e-dualtrack-fastconfirm");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new MultiUserTestDuplexService();
            await SeedUserRegistryAsync(
                registryDir,
                speaker,
                duplex,
                [
                    new(new AssistantUserProfile("alice", "Alice"), AliceEmbedding),
                    new(new AssistantUserProfile("bob", "Bob"), BobEmbedding),
                ]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService { ResultText = "爱丽丝请讲长一点" };
            var tts = new ControllablePlaybackTtsService();
            var detector = new DualTrackScriptedBargeInDetector(embeddingDim: 4);
            var sessions = new ConcurrentDictionary<string, RecordingConversationSession>(StringComparer.Ordinal);
            var factory = new FakeConversationSessionFactory(user =>
            {
                var session = new RecordingConversationSession(user.UserId, "好的爱丽丝");
                sessions[user.UserId] = session;
                return session;
            });

            var probe = new VoiceAssistantBenchmarkProbe();
            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(tts)
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .AddBargeIn(new FakeDelayEstimatorFactory(), b =>
                {
                    b.StartupGuard = TimeSpan.Zero;
                    b.MinDuration = TimeSpan.Zero;
                })
                .UseOptions(o =>
                {
                    o.PlaybackPreRoll = TimeSpan.Zero;
                    o.PlaybackTailBuffer = TimeSpan.Zero;
                    o.ListeningMinDuration = TimeSpan.Zero;
                    o.ListeningMinRms = 0f;
                })
                .BuildForBenchmark(TimeProvider.System, probe, playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(detector));

            var aliceSpeaking = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bargeInAccepted = new TaskCompletionSource<BargeInStateChangedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var aliceSecondReply = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            int activeUserChanges = 0;
            int aliceReplyCount = 0;

            assistant.StateChanged += (_, e) =>
            {
                if (e.To == AssistantState.Speaking && !aliceSpeaking.Task.IsCompleted)
                    aliceSpeaking.TrySetResult(true);
            };
            assistant.ActiveUserChanged += (_, _) => Interlocked.Increment(ref activeUserChanges);
            assistant.BargeInStateChanged += (_, e) =>
            {
                if (e.Stage == BargeInStage.Accepted)
                    bargeInAccepted.TrySetResult(e);
            };
            assistant.ResponsePlayed += (_, e) =>
            {
                if (e.User.UserId == "alice" && Interlocked.Increment(ref aliceReplyCount) >= 1 && bargeInAccepted.Task.IsCompleted)
                    aliceSecondReply.TrySetResult(e);
            };

            await assistant.StartAsync();

            // Act 1: Alice enters Speaking (held open)
            tts.HoldPlayback = true;
            duplex.HoldPlaying = true;
            speaker.SetCaptureEmbedding(AliceEmbedding);
            EmitCompleteSingleTalkTurn(duplex, vad);
            await aliceSpeaking.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Act 2: Alice herself triggers FastConfirm via speaker_conditioned_dtd (even just 2 hops, no 1:N wait needed!)
            tts.HoldPlayback = false;
            asr.ResultText = "爱丽丝自己打断";
            detector.NextTier = SpeakerConditionedDtdTier.FastConfirm;
            detector.NextAction = BargeInAction.Interrupt;
            detector.NextHasNearEnd = true;

            const int hop = 320;
            float[] renderChunk = CreateSpeechWave(hop, amplitude: 0.12f);
            float[] aliceChunk = CreateSpeechWave(hop, amplitude: 0.25f);
            long start = duplex.CurrentCapturePosition;
            for (int i = 0; i < 15 && !bargeInAccepted.Task.IsCompleted; i++)
            {
                duplex.EmitDuplexAndIdentity(aliceChunk, renderChunk);
                await Task.WhenAny(bargeInAccepted.Task, Task.Delay(15));
            }
            BargeInStateChangedEventArgs accepted = await bargeInAccepted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            duplex.HoldPlaying = false;

            long end = duplex.CurrentCapturePosition;
            vad.EmitSpeechEnded(new AudioSegment(1, start, end), TimeSpan.FromMilliseconds((end - start) * 1000.0 / SampleRate));
            ResponsePlayedEventArgs reply = await aliceSecondReply.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await assistant.StopAsync();

            // Assert: FastConfirm stamped Alice, kept Alice focused (only initial none->alice switch), routed to Alice's session.
            Assert.Equal("alice", accepted.User?.UserId);
            Assert.Equal(1, Volatile.Read(ref activeUserChanges));
            Assert.Equal("alice", reply.User.UserId);
            Assert.False(sessions.ContainsKey("bob"));
            Assert.Equal(2, sessions["alice"].ReceivedRequests.Count);
            Assert.Equal("爱丽丝自己打断", sessions["alice"].ReceivedRequests[1].Text);
            Assert.Equal(ConversationTurnTriggerKind.BargeIn, sessions["alice"].ReceivedRequests[1].Metadata?.TriggerKind);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task VoiceAssistant_PrivateBackgroundMessage_HeldWhenOwnerInactiveAndDrainedWhenOwnerReturns()
    {
        // Arrange (EO-25 privacy gate): Alice activates her session, then Bob takes focus.
        // Alice's session publishes a Private background message while Bob is focused -> MUST NOT play to Bob!
        // When Alice speaks again and returns to Idle, her held Private message drains and plays to Alice!
        string registryDir = CreateTempDirectory("e2e-privacy-bg");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new MultiUserTestDuplexService();
            await SeedUserRegistryAsync(
                registryDir,
                speaker,
                duplex,
                [
                    new(new AssistantUserProfile("alice", "Alice"), AliceEmbedding),
                    new(new AssistantUserProfile("bob", "Bob"), BobEmbedding),
                ]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService();
            var sessions = new ConcurrentDictionary<string, BackgroundCapableConversationSession>(StringComparer.Ordinal);
            var factory = new FakeConversationSessionFactory(user =>
            {
                var session = new BackgroundCapableConversationSession(user.UserId, $"收到{user.DisplayName}");
                sessions[user.UserId] = session;
                return session;
            });

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(new FakeTtsService())
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .UseOptions(o => o.Users.DeferPrivateBackgroundMessages = true)
                .Build();

            var replies = new ConcurrentQueue<(string UserId, string Text)>();
            TaskCompletionSource<bool> turnIdle = new(TaskCreationOptions.RunContinuationsAsynchronously);
            var secretReply = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);

            assistant.ResponsePlayed += (_, e) =>
            {
                replies.Enqueue((e.User.UserId, e.Text));
                if (e.Text.Contains("爱丽丝私密账单", StringComparison.Ordinal))
                    secretReply.TrySetResult(e);
            };
            assistant.StateChanged += (_, e) =>
            {
                if (e.From != AssistantState.Idle && e.To == AssistantState.Idle)
                    turnIdle.TrySetResult(true);
            };

            await assistant.StartAsync();

            // Step 1: Alice speaks -> activates Alice's session & background bridge
            speaker.SetCaptureEmbedding(AliceEmbedding);
            asr.ResultText = "帮我后台查账单";
            EmitCompleteSingleTalkTurn(duplex, vad);
            await turnIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Step 2: Bob speaks -> focus switches to Bob
            turnIdle = new(TaskCreationOptions.RunContinuationsAsynchronously);
            speaker.SetCaptureEmbedding(BobEmbedding);
            asr.ResultText = "今天天气如何";
            EmitCompleteSingleTalkTurn(duplex, vad);
            await turnIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal("bob", assistant.ActiveUser?.UserId);

            // Step 3: Alice's session emits a Private background message while Bob is focused -> must be HELD!
            sessions["alice"].EmitBackground("爱丽丝私密账单已完成", BackgroundMessageSensitivity.Private);
            await Task.Delay(120);
            Assert.False(secretReply.Task.IsCompleted);
            Assert.DoesNotContain(replies, static r => r.Text.Contains("爱丽丝私密账单", StringComparison.Ordinal));

            // Step 4: Alice returns and speaks -> after her turn completes, the held Private message drains to Alice!
            speaker.SetCaptureEmbedding(AliceEmbedding);
            asr.ResultText = "我回来了";
            EmitCompleteSingleTalkTurn(duplex, vad);
            ResponsePlayedEventArgs drained = await secretReply.Task.WaitAsync(TimeSpan.FromSeconds(5));

            await assistant.StopAsync();

            // Assert
            Assert.Equal("alice", drained.User.UserId);
            Assert.Equal("爱丽丝私密账单已完成", drained.Text);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task UserSlotManager_MaxWarmUserSlotsExceeded_EvictsLeastRecentlyUsedInactiveSlotAndRecreatesOnDemand()
    {
        // Arrange: MaxCachedSlots = 2 across 3 enrolled users (alice, bob, charlie).
        var options = new VoiceAssistantOptions
        {
            Users = new VoiceAssistantUserOptions
            {
                MaxCachedSlots = 2,
                SlotIdleTimeout = TimeSpan.FromMinutes(15),
            },
        };
        var stateStore = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var createdLog = new ConcurrentQueue<(string UserId, RecordingConversationSession Session)>();
        var factory = new FakeConversationSessionFactory(user =>
        {
            var session = new RecordingConversationSession(user.UserId, "ok");
            createdLog.Enqueue((user.UserId, session));
            return session;
        });

        AssistantUserProfile[] users =
        [
            new("alice", "Alice"),
            new("bob", "Bob"),
            new("charlie", "Charlie"),
        ];

        await using var manager = new UserSlotManager(
            options,
            voiceprintMode: true,
            users,
            borrowedDefaultSession: null,
            sessionFactory: factory,
            audioSampleRate: SampleRate,
            audioChannels: 1,
            stateStore,
            tasks,
            NullLogger.Instance);
        await manager.StartAsync(CancellationToken.None);

        // Act: Activate Alice (oldest), then Bob, then Charlie (releasing each lease) -> triggers LRU eviction of Alice!
        using (await manager.AcquireAdapterLeaseAsync("alice", CancellationToken.None)) { }
        await Task.Delay(10);
        using (await manager.AcquireAdapterLeaseAsync("bob", CancellationToken.None)) { }
        await Task.Delay(10);
        using (await manager.AcquireAdapterLeaseAsync("charlie", CancellationToken.None)) { }

        // Wait briefly for the background eviction task to dispose Alice's first session.
        RecordingConversationSession aliceFirst = createdLog.First(static x => x.UserId == "alice").Session;
        DateTime deadline = DateTime.UtcNow.AddSeconds(3);
        while (!aliceFirst.Disposed && DateTime.UtcNow < deadline)
            await Task.Delay(15);

        // Assert: Alice's first session was evicted & disposed, while Bob & Charlie remain warm.
        Assert.True(aliceFirst.Disposed);
        RecordingConversationSession bobSession = createdLog.First(static x => x.UserId == "bob").Session;
        RecordingConversationSession charlieSession = createdLog.First(static x => x.UserId == "charlie").Session;
        Assert.False(bobSession.Disposed);
        Assert.False(charlieSession.Disposed);

        // Act: Re-activating Alice transparently creates a fresh session via the factory!
        using (await manager.AcquireAdapterLeaseAsync("alice", CancellationToken.None)) { }
        Assert.Equal(2, createdLog.Count(static x => x.UserId == "alice"));
        await manager.StopAsync();
    }

    [Fact]
    public async Task UserSlotManager_ActiveLeaseProtectsFromEviction_AndIdleTimerEvictsAutomatically()
    {
        // Arrange (P0-3 + P2-5): Active lease protects Alice even over MaxCachedSlots=1;
        // once released, idle timer evicts Alice automatically without another user activating.
        var options = new VoiceAssistantOptions
        {
            Users = new VoiceAssistantUserOptions
            {
                MaxCachedSlots = 1,
                SlotIdleTimeout = TimeSpan.FromMilliseconds(200),
            },
        };
        var stateStore = new TurnStateStore();
        var tasks = new AssistantTaskSupervisor(NullLogger.Instance);
        var created = new ConcurrentDictionary<string, RecordingConversationSession>(StringComparer.Ordinal);
        var factory = new FakeConversationSessionFactory(user =>
        {
            var session = new RecordingConversationSession(user.UserId, "ok");
            created[user.UserId] = session;
            return session;
        });

        await using var manager = new UserSlotManager(
            options,
            voiceprintMode: true,
            [new AssistantUserProfile("alice", "Alice"), new AssistantUserProfile("bob", "Bob")],
            borrowedDefaultSession: null,
            sessionFactory: factory,
            audioSampleRate: SampleRate,
            audioChannels: 1,
            stateStore,
            tasks,
            NullLogger.Instance);
        await manager.StartAsync(CancellationToken.None);

        // Act 1: Hold Alice's active lease while Bob activates -> Alice MUST NOT be evicted!
        UserSlotLease aliceLease = await manager.AcquireAdapterLeaseAsync("alice", CancellationToken.None);
        using (await manager.AcquireAdapterLeaseAsync("bob", CancellationToken.None)) { }
        await Task.Delay(120);
        Assert.False(created["alice"].Disposed);

        // Act 2: Release Alice's lease -> automatic idle sweep timer evicts both idle slots without new activations!
        aliceLease.Dispose();
        DateTime deadline = DateTime.UtcNow.AddSeconds(3);
        while ((!created["alice"].Disposed || !created["bob"].Disposed) && DateTime.UtcNow < deadline)
            await Task.Delay(25);

        Assert.True(created["alice"].Disposed);
        Assert.True(created["bob"].Disposed);
        await manager.StopAsync();
    }

    [Fact]
    public async Task SpeakerRegistryStore_CaseInsensitiveUserIdCollision_ThrowsWithoutOverwritingExistingProfile()
    {
        // Arrange (P0-4): Register "Alice", then attempt to register "alice" -> must fail before touching disk.
        string registryDir = CreateTempDirectory("case-collision");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new MultiUserTestDuplexService();
            var aliceUpper = new AssistantUserProfile("Alice", "Alice Upper");
            await SeedUserRegistryAsync(registryDir, speaker, duplex, [new(aliceUpper, AliceEmbedding)]);

            SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.FromDuplexService(duplex, acousticDiagnostics: null);
            var lowerUser = new AssistantUserProfile("alice", "Alice Lower");
            EnrolledSpeakerRecord lowerRecord = CreateEnrolledRecord(lowerUser, descriptor, BobEmbedding);
            var lowerProfile = new SpeakerProfile("alice", DateTimeOffset.UtcNow, SpeakerProfileStore.DescribeProvider(speaker), [lowerRecord.Variant]);

            // Act & Assert
            await Assert.ThrowsAsync<InvalidOperationException>(
                () => SpeakerRegistryStore.UpsertUserAsync(registryDir, speaker, lowerUser, lowerProfile));

            // Original "Alice" entry and profile must remain intact and loadable!
            IReadOnlyList<EnrolledSpeakerRecord> loaded = SpeakerRegistryStore.LoadEnrolledSpeakers(
                registryDir, speaker, descriptor, [SpeakerPurposeBank.CleanNearEnd]);
            EnrolledSpeakerRecord only = Assert.Single(loaded);
            Assert.Equal("Alice", only.User.UserId);
            Assert.Equal("Alice Upper", only.User.DisplayName);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task SpeakerEnrollmentCoordinator_SwitchingUserAndCollisionRetry_ClearsStaleCheckpoint()
    {
        // Arrange (P0-2): Alice fails partway leaving a pending checkpoint; then Bob enrolls and fails during
        // StartAudio (before first Persist); Bob's retry MUST NOT inherit Alice's checkpoint or voiceprint!
        string registryDir = CreateTempDirectory("enroll-checkpoint-isolation");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new SimpleEnergyVad(SampleRate);
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var speakerOptions = new VoiceAssistantSpeakerOptions { RegistryDirectory = registryDir, Thresholds = new(1.60f), MinSpeechDuration = TimeSpan.FromMilliseconds(400) };
            var enrollOptions = CreateFastEnrollmentOptions();
            var coordinator = new SpeakerEnrollmentCoordinator(audio, vad, speaker, speakerOptions, enrollOptions);

            // Step 1: Enroll Alice cleanly, then start a second run for Alice and cancel mid-way to create a checkpoint.
            await EnrollSyntheticUserAsync(coordinator, audio, speaker, new AssistantUserProfile("alice", "Alice"), AliceEmbedding);
            using (var cancelAlice = new CancellationTokenSource())
            {
                int aliceSegs = 0;
                void CancelOnSecond(object? _, SpeakerEnrollmentProgressEventArgs e)
                {
                    if (e.Kind == SpeakerEnrollmentProgressKind.SegmentStarted && Interlocked.Increment(ref aliceSegs) == 2)
                        cancelAlice.Cancel();
                }

                coordinator.ProgressChanged += CancelOnSecond;
                try
                {
                    await Assert.ThrowsAnyAsync<OperationCanceledException>(
                        () => EnrollSyntheticUserAsync(coordinator, audio, speaker, new AssistantUserProfile("alice", "Alice"), AliceEmbedding, cancelAlice.Token));
                }
                finally
                {
                    coordinator.ProgressChanged -= CancelOnSecond;
                }
            }

            // Step 2: Switch to Bob with an already-canceled token (fails before first Persist) -> must clear Alice's checkpoint.
            using (var preCanceled = new CancellationTokenSource())
            {
                preCanceled.Cancel();
                await Assert.ThrowsAnyAsync<OperationCanceledException>(
                    () => coordinator.EnrollAsync(new AssistantUserProfile("bob", "Bob"), preCanceled.Token));
            }
            Assert.Null(coordinator.PendingResume);
            Assert.Null(coordinator.PendingUserId);

            // Step 3: Attempt to enroll Bob with Alice's colliding voiceprint -> throws collision & clears checkpoint so
            // retrying Bob immediately with Bob's real voiceprint succeeds instead of looping on SavingProfile!
            await Assert.ThrowsAsync<SpeakerEnrollmentException>(
                () => EnrollSyntheticUserAsync(coordinator, audio, speaker, new AssistantUserProfile("bob", "Bob"), AliceEmbedding));
            Assert.Null(coordinator.PendingResume);
            Assert.Null(coordinator.PendingUserId);

            SpeakerEnrollmentResult bobRes = await EnrollSyntheticUserAsync(
                coordinator, audio, speaker, new AssistantUserProfile("bob", "Bob"), BobEmbedding);
            Assert.Equal("bob", bobRes.UserId);
            Assert.True(coordinator.HasUsableProfile("bob"));
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task VoiceAssistant_PrivateBackgroundArrivingDuringActiveTurn_FocusSwitchesToBob_HeldAndNotPlayedToBob()
    {
        // Arrange (P0-1 EO-25 TOCTOU): Alice is Speaking (held open); Alice's Private background message arrives while
        // Alice is focused, then Bob interrupts Alice -> focus switches to Bob -> Alice's Private message MUST NOT
        // play to Bob after Bob finishes; only once Alice returns and finishes a turn does it drain to Alice!
        string registryDir = CreateTempDirectory("e2e-eo25-toctou");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new MultiUserTestDuplexService();
            await SeedUserRegistryAsync(
                registryDir,
                speaker,
                duplex,
                [
                    new(new AssistantUserProfile("alice", "Alice"), AliceEmbedding),
                    new(new AssistantUserProfile("bob", "Bob"), BobEmbedding),
                ]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService { ResultText = "爱丽丝正在听播报" };
            var tts = new ControllablePlaybackTtsService();
            var detector = new DualTrackScriptedBargeInDetector(embeddingDim: 4);
            var sessions = new ConcurrentDictionary<string, BackgroundCapableConversationSession>(StringComparer.Ordinal);
            var factory = new FakeConversationSessionFactory(user =>
            {
                var session = new BackgroundCapableConversationSession(user.UserId, $"收到{user.DisplayName}");
                sessions[user.UserId] = session;
                return session;
            });

            var probe = new VoiceAssistantBenchmarkProbe();
            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(tts)
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .AddBargeIn(new FakeDelayEstimatorFactory(), b =>
                {
                    b.StartupGuard = TimeSpan.Zero;
                    b.MinDuration = TimeSpan.Zero;
                })
                .UseOptions(o =>
                {
                    o.PlaybackPreRoll = TimeSpan.Zero;
                    o.PlaybackTailBuffer = TimeSpan.Zero;
                    o.ListeningMinDuration = TimeSpan.Zero;
                    o.ListeningMinRms = 0f;
                    o.Users.DeferPrivateBackgroundMessages = true;
                })
                .BuildForBenchmark(TimeProvider.System, probe, playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(detector));

            var aliceSpeaking = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bargeInAccepted = new TaskCompletionSource<BargeInStateChangedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var bobDone = new TaskCompletionSource<bool>(TaskCreationOptions.RunContinuationsAsynchronously);
            var secretPlayed = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var activeUserMismatchDetected = false;

            assistant.ActiveUserChanged += (_, e) =>
            {
                // P1-3 invariant: ActiveUser snapshot MUST already reflect e.CurrentUser inside the callback!
                if (!string.Equals(assistant.ActiveUser?.UserId, e.CurrentUser?.UserId, StringComparison.Ordinal))
                    activeUserMismatchDetected = true;
            };
            assistant.StateChanged += (_, e) =>
            {
                if (e.To == AssistantState.Speaking && !aliceSpeaking.Task.IsCompleted)
                    aliceSpeaking.TrySetResult(true);
                if (bargeInAccepted.Task.IsCompleted && e.From == AssistantState.Speaking && e.To == AssistantState.Idle)
                    bobDone.TrySetResult(true);
            };
            assistant.BargeInStateChanged += (_, e) =>
            {
                if (e.Stage == BargeInStage.Accepted)
                    bargeInAccepted.TrySetResult(e);
            };
            assistant.ResponsePlayed += (_, e) =>
            {
                if (e.Text.Contains("爱丽丝机密回执", StringComparison.Ordinal))
                    secretPlayed.TrySetResult(e);
            };

            await assistant.StartAsync();

            // Step 1: Alice enters Speaking (held open)
            tts.HoldPlayback = true;
            duplex.HoldPlaying = true;
            speaker.SetCaptureEmbedding(AliceEmbedding);
            EmitCompleteSingleTalkTurn(duplex, vad);
            await aliceSpeaking.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await tts.PlaybackEntered.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Step 2: While Alice is still Speaking & focused, Alice's Private background message arrives!
            sessions["alice"].EmitBackground("爱丽丝机密回执", BackgroundMessageSensitivity.Private);
            await Task.Delay(40);

            // Step 3: Bob interrupts Alice before Idle -> focus switches to Bob, Bob finishes and returns to Idle.
            tts.HoldPlayback = false;
            speaker.SetCaptureEmbedding(BobEmbedding);
            asr.ResultText = "鲍勃接管对话";
            detector.NextTier = SpeakerConditionedDtdTier.RejectImpostor;
            detector.NextAction = BargeInAction.Interrupt;
            detector.NextHasNearEnd = true;

            const int hop = 320;
            float[] renderChunk = CreateSpeechWave(hop, amplitude: 0.12f);
            float[] bobChunk = CreateSpeechWave(hop, amplitude: 0.25f);
            long bobStart = duplex.CurrentCapturePosition;
            for (int i = 0; i < 60 && !bargeInAccepted.Task.IsCompleted; i++)
            {
                duplex.EmitDuplexAndIdentity(bobChunk, renderChunk);
                await Task.WhenAny(bargeInAccepted.Task, Task.Delay(15));
            }
            _ = await bargeInAccepted.Task.WaitAsync(TimeSpan.FromSeconds(5));
            duplex.HoldPlaying = false;
            long bobEnd = duplex.CurrentCapturePosition;
            vad.EmitSpeechEnded(new AudioSegment(1, bobStart, bobEnd), TimeSpan.FromMilliseconds((bobEnd - bobStart) * 1000.0 / SampleRate));
            await bobDone.Task.WaitAsync(TimeSpan.FromSeconds(5));

            // Wait after Bob returns to Idle: Alice's Private message MUST NOT leak to Bob!
            await Task.Delay(150);
            Assert.False(secretPlayed.Task.IsCompleted);
            Assert.Equal("bob", assistant.ActiveUser?.UserId);

            // Step 4: Alice returns and speaks -> after Alice's turn, her held Private message drains to Alice!
            speaker.SetCaptureEmbedding(AliceEmbedding);
            asr.ResultText = "爱丽丝回来查收";
            EmitCompleteSingleTalkTurn(duplex, vad);
            ResponsePlayedEventArgs drained = await secretPlayed.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await assistant.StopAsync();

            Assert.False(activeUserMismatchDetected);
            Assert.Equal("alice", drained.User.UserId);
            Assert.Equal("爱丽丝机密回执", drained.Text);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task VoiceAssistant_PublicBackgroundMessageWhileOtherUserFocused_DoesNotHijackFocusOrUnlockPrivateInbox()
    {
        // Arrange (dsh P1-1): Alice has a held Private message while Bob is focused; then Alice emits a Public
        // background message -> Public plays without changing SessionFocusUserId from Bob and MUST NOT unlock Alice's Private inbox!
        string registryDir = CreateTempDirectory("e2e-public-no-hijack");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new MultiUserTestDuplexService();
            await SeedUserRegistryAsync(
                registryDir,
                speaker,
                duplex,
                [
                    new(new AssistantUserProfile("alice", "Alice"), AliceEmbedding),
                    new(new AssistantUserProfile("bob", "Bob"), BobEmbedding),
                ]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService();
            var sessions = new ConcurrentDictionary<string, BackgroundCapableConversationSession>(StringComparer.Ordinal);
            var factory = new FakeConversationSessionFactory(user =>
            {
                var session = new BackgroundCapableConversationSession(user.UserId, $"好的{user.DisplayName}");
                sessions[user.UserId] = session;
                return session;
            });

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(new FakeTtsService())
                .AddSpeakerVerification(speaker, s =>
                {
                    s.RegistryDirectory = registryDir;
                    s.Thresholds = new(1.60f);
                    s.MinSpeechDuration = TimeSpan.FromMilliseconds(400);
                })
                .UseOptions(o => o.Users.DeferPrivateBackgroundMessages = true)
                .Build();

            TaskCompletionSource<bool> turnIdle = new(TaskCreationOptions.RunContinuationsAsynchronously);
            var publicPlayed = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var privatePlayed = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            var focusReasons = new ConcurrentQueue<ActiveUserChangeReason>();

            assistant.ActiveUserChanged += (_, e) => focusReasons.Enqueue(e.Reason);
            assistant.ResponsePlayed += (_, e) =>
            {
                if (e.Text.Contains("公开天气广播", StringComparison.Ordinal))
                    publicPlayed.TrySetResult(e);
                if (e.Text.Contains("爱丽丝隐私密码", StringComparison.Ordinal))
                    privatePlayed.TrySetResult(e);
            };
            assistant.StateChanged += (_, e) =>
            {
                if (e.From != AssistantState.Idle && e.To == AssistantState.Idle)
                    turnIdle.TrySetResult(true);
            };

            await assistant.StartAsync();

            // Alice activates, then Bob takes focus.
            speaker.SetCaptureEmbedding(AliceEmbedding);
            asr.ResultText = "爱丽丝先说一句";
            EmitCompleteSingleTalkTurn(duplex, vad);
            await turnIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));

            turnIdle = new(TaskCreationOptions.RunContinuationsAsynchronously);
            speaker.SetCaptureEmbedding(BobEmbedding);
            asr.ResultText = "鲍勃接管焦点";
            EmitCompleteSingleTalkTurn(duplex, vad);
            await turnIdle.Task.WaitAsync(TimeSpan.FromSeconds(5));
            Assert.Equal("bob", assistant.ActiveUser?.UserId);

            // Alice emits Private (held), then Public (plays immediately without hijacking focus!).
            sessions["alice"].EmitBackground("爱丽丝隐私密码", BackgroundMessageSensitivity.Private);
            await Task.Delay(50);
            sessions["alice"].EmitBackground("公开天气广播", BackgroundMessageSensitivity.Public);

            ResponsePlayedEventArgs pubReply = await publicPlayed.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await Task.Delay(150);

            // Assert: Public played, focus stayed on Bob, NO BackgroundMessage focus switch, and Private stayed strictly held!
            Assert.Equal("alice", pubReply.User.UserId);
            Assert.Equal("bob", assistant.ActiveUser?.UserId);
            Assert.DoesNotContain(ActiveUserChangeReason.BackgroundMessage, focusReasons);
            Assert.False(privatePlayed.Task.IsCompleted);

            await assistant.StopAsync();
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task VoiceAssistant_SingleTalkDisabledBenchmarkOverride_RoutesToSoleEnrolledUserWithoutDeadlock()
    {
        // Arrange (P1-1): Benchmark BargeIn E2E builds with SpeakerPurposeSet(Wakeup:false, BargeInCommand:true, SingleTalk:false)
        // and a single enrolled user "alice". A synthetic bootstrap utterance must route to "alice" and complete cleanly.
        string registryDir = CreateTempDirectory("e2e-singletalk-disabled-override");
        try
        {
            using var speaker = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
            var duplex = new MultiUserTestDuplexService();
            await SeedUserRegistryAsync(registryDir, speaker, duplex, [new(new AssistantUserProfile("alice", "Alice"), AliceEmbedding)]);

            var vad = new FakeVadService();
            var asr = new FakeAsrService { ResultText = "引导语" };
            var factory = new FakeConversationSessionFactory(user => new RecordingConversationSession(user.UserId, "引导回复"));

            using VoiceAssistant assistant = VoiceAssistant.CreateBuilder()
                .UseAudio(duplex)
                .UseVad(vad)
                .UseAsr(asr)
                .UseConversation(factory)
                .UseTts(new FakeTtsService())
                .AddSpeakerVerification(speaker, s => s.RegistryDirectory = registryDir)
                .AddBargeIn(new FakeDelayEstimatorFactory())
                .BuildForBenchmark(
                    TimeProvider.System,
                    new VoiceAssistantBenchmarkProbe(),
                    playbackBargeInDetectorFactory: new FixedBargeInDetectorFactory(new DualTrackScriptedBargeInDetector(embeddingDim: 4)),
                    speakerPurposesOverride: new SpeakerPurposeSet(Wakeup: false, BargeInCommand: true, SingleTalk: false));

            var replied = new TaskCompletionSource<ResponsePlayedEventArgs>(TaskCreationOptions.RunContinuationsAsynchronously);
            assistant.ResponsePlayed += (_, e) => replied.TrySetResult(e);

            await assistant.StartAsync();
            EmitCompleteSingleTalkTurn(duplex, vad);
            ResponsePlayedEventArgs reply = await replied.Task.WaitAsync(TimeSpan.FromSeconds(5));
            await assistant.StopAsync();

            Assert.Equal("alice", reply.User.UserId);
            Assert.Equal("引导回复", reply.Text);
        }
        finally
        {
            DeleteDirectorySafe(registryDir);
        }
    }

    [Fact]
    public async Task SpeakerVerifier_EchoDominatedOtherUser_DoesNotPolluteRealSpeakerMargin()
    {
        // Arrange (dsh P2-1): Alice is real speaker (non-echo), while Bob's raw cosine sits well below the active
        // TTS competitor and below threshold (echo-dominated) yet still has a positive Z-score that would violate
        // CompetitorMargin if included. Bob MUST NOT pollute Alice's MarginZ!
        using var service = new FakeSpeakerService(sampleRate: SampleRate, embeddingSize: 4);
        SpeakerCaptureDescriptor descriptor = CreateDescriptor();
        var options = new VoiceAssistantSpeakerOptions { MinSpeechDuration = TimeSpan.FromMilliseconds(400), Thresholds = new(2.00f), CompetitorMargin = 2.00f };
        SpeakerDecisionPolicy policy = SpeakerDecisionPolicy.Create(service, options, SampleRate, 1, new SpeakerPurposeSet(false, true, false));
        float[] ttsCompetitor = FakeSpeakerService.Normalize([0.65f, 0.7599f, 0f, 0f]);
        EnrolledSpeakerRecord[] enrolled =
        [
            CreateEnrolledRecord(new AssistantUserProfile("alice", "Alice"), descriptor, AliceEmbedding),
            CreateEnrolledRecord(new AssistantUserProfile("bob", "Bob"), descriptor, BobEmbedding),
        ];

        using var verifier = new SpeakerVerifier(service, policy, enrolled, descriptor, NullLogger.Instance);
        verifier.Start();
        try
        {
            Assert.True(verifier.Competitors.ObservePrototype(ttsCompetitor));
            verifier.SetPlaybackActive(true);
            float[] mixedTest = FakeSpeakerService.Normalize([0.92f, 0.3919f, 0f, 0f]);
            service.SetCaptureEmbedding(mixedTest);

            float[] speech = CreateSpeechWave(8000);
            verifier.OnSpeakerCapture(CreateFrame(1, 0, speech, descriptor.FrontendFingerprint, renderRms: 0.15f));
            verifier.ObserveNearEndQuality(new SpeakerNearEndFrameQuality(1, 0, 8000, 0.90f, IsNearEndSpeech: true, IsEchoLike: false));

            SpeakerVerificationResult result = await verifier.WaitForDecisionAsync(
                new SpeakerEvidenceQuery(SpeakerVerificationPurpose.BargeInCommand, 1, 0, 8000, InputComplete: true, CandidateId: verifier.NewCandidateId()),
                TimeSpan.FromSeconds(2));

            Assert.Equal(SpeakerVerificationStatus.Match, result.Status);
            Assert.Equal("alice", result.MatchedUserId);
            Assert.Null(result.RunnerUpUserId);
            Assert.True(float.IsNaN(result.MarginZ));
        }
        finally
        {
            await verifier.StopAsync();
        }
    }

    // -------------------------------------------------------------------------
    // Helpers & Minimal Test Doubles
    // -------------------------------------------------------------------------

    private static string CreateTempDirectory(string prefix)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-multiuser-{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    private static void DeleteDirectorySafe(string path)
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

    private static SpeakerCaptureDescriptor CreateDescriptor()
        => SpeakerCaptureDescriptor.Create(SampleRate, 1, SampleFormat.Float32, highPassFilterEnabled: false, captureProcessorEnabled: false, captureProcessorId: null);

    private static SpeakerPrototypeBank CreateBank(float[] centroid)
    {
        float[] p1 = FakeSpeakerService.Normalize([centroid[0] + 0.04f, centroid[1] + 0.02f, centroid[2], centroid[3]]);
        float[] p2 = FakeSpeakerService.Normalize([centroid[0] + 0.04f, centroid[1] - 0.02f, centroid[2], centroid[3]]);
        return new SpeakerPrototypeBank(centroid, [new SpeakerPrototype("p1", p1, 0.98f), new SpeakerPrototype("p2", p2, 0.98f)]);
    }

    private static EnrolledSpeakerRecord CreateEnrolledRecord(AssistantUserProfile user, SpeakerCaptureDescriptor descriptor, float[] embedding)
    {
        SpeakerPrototypeBank bank = CreateBank(embedding);
        var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
        {
            [SpeakerPurposeBank.CleanNearEnd] = bank,
            [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
            [SpeakerPurposeBank.WakeupPhrase] = bank,
        };
        var variant = new SpeakerProfileVariant(
            $"v-{user.UserId}",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            banks,
            SpeakerProfileQuality.Empty,
            ConditioningEmbedding: embedding);
        return new EnrolledSpeakerRecord(user, variant);
    }

    private static async Task SeedUserRegistryAsync(
        string registryDirectory,
        ISpeakerService service,
        IAudioDuplexService duplex,
        IReadOnlyList<(AssistantUserProfile User, float[] Embedding)> users)
    {
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.FromDuplexService(duplex, acousticDiagnostics: null);
        foreach ((AssistantUserProfile user, float[] embedding) in users)
        {
            EnrolledSpeakerRecord record = CreateEnrolledRecord(user, descriptor, embedding);
            var profile = new SpeakerProfile(
                user.UserId,
                DateTimeOffset.UtcNow,
                SpeakerProfileStore.DescribeProvider(service),
                [record.Variant]);
            await SpeakerRegistryStore.UpsertUserAsync(registryDirectory, service, user, profile);
        }
    }

    private static SpeakerEnrollmentOptions CreateFastEnrollmentOptions()
        => new()
        {
            CleanSegmentCount = 2,
            MinCleanSegmentsRetained = 2,
            WakeupPhraseSegmentCount = 0,
            DoubleTalkSegmentCount = 0,
            SegmentDuration = TimeSpan.FromSeconds(1.0),
            ConfirmationDuration = TimeSpan.FromSeconds(1.0),
            SegmentTimeout = TimeSpan.FromSeconds(5),
        };

    private static async Task<SpeakerEnrollmentResult> EnrollSyntheticUserAsync(
        SpeakerEnrollmentCoordinator coordinator,
        FakeAudioDuplexService audio,
        FakeSpeakerService speaker,
        AssistantUserProfile user,
        float[] embedding,
        CancellationToken cancellationToken = default)
    {
        long epoch = 0;
        void OnProgress(object? _, SpeakerEnrollmentProgressEventArgs e)
        {
            if (e.Kind != SpeakerEnrollmentProgressKind.SegmentStarted)
                return;
            speaker.SetCaptureEmbedding(embedding);
            long nextEpoch = Interlocked.Increment(ref epoch);
            _ = Task.Run(async () =>
            {
                await Task.Delay(10);
                float[] pcm = CreateSpeechWave(SampleRate + 2400, amplitude: 0.25f);
                long cursor = 0;
                for (int off = 0; off < pcm.Length; off += 256)
                {
                    if (cancellationToken.IsCancellationRequested)
                        return;
                    int len = Math.Min(256, pcm.Length - off);
                    var frame = new DuplexAudioFrame(
                        cursor / 256 + 1,
                        (cursor / 256 + 1) * TimeSpan.TicksPerMillisecond * 16,
                        SampleRate,
                        1,
                        (uint)len,
                        false,
                        ReadOnlyMemory<float>.Empty,
                        pcm.AsMemory(off, len),
                        pcm.AsMemory(off, len),
                        pcm.AsMemory(off, len),
                        StreamEpoch: nextEpoch,
                        StartSample: cursor);
                    audio.EmitDuplexFrame(in frame);
                    cursor += len;
                }
            });
        }

        coordinator.ProgressChanged += OnProgress;
        try
        {
            return await coordinator.EnrollAsync(user, cancellationToken);
        }
        finally
        {
            coordinator.ProgressChanged -= OnProgress;
        }
    }

    private static float[] FindVectorInCrossZRange(
        ISpeakerService speaker,
        SpeakerPrototypeBank peerBank,
        VoiceAssistantSpeakerOptions options,
        float minZ,
        float maxZ)
    {
        for (int deg = 5; deg <= 85; deg++)
        {
            float rad = deg * MathF.PI / 180f;
            float[] candidate = FakeSpeakerService.Normalize([MathF.Cos(rad), MathF.Sin(rad), 0f, 0f]);
            SpeakerPrototypeBank candidateBank = CreateBank(candidate);
            float z = SpeakerDecisionPolicy.ComputeCrossSpeakerSimilarityZ(speaker, candidateBank, peerBank, options);
            if (float.IsFinite(z) && z >= minZ && z <= maxZ)
                return candidate;
        }

        throw new InvalidOperationException($"Could not locate test vector with cross-speaker Z in [{minZ}, {maxZ}].");
    }

    private static void EmitCompleteSingleTalkTurn(MultiUserTestDuplexService duplex, FakeVadService vad)
    {
        float[] speech = CreateSpeechWave(14400);
        AudioSegment seg = duplex.EmitIdentityAndProcessed(speech);
        vad.EmitSpeechStarted(seg);
        vad.EmitSpeaking(seg, seg);
        vad.EmitSpeechEnded(seg, TimeSpan.FromMilliseconds(900));
    }

    private static float[] CreateSpeechWave(int length, float amplitude = 0.25f)
    {
        var samples = new float[length];
        for (int i = 0; i < length; i++)
            samples[i] = amplitude * MathF.Sin(2f * MathF.PI * 300f * i / SampleRate);
        return samples;
    }

    private static SpeakerCaptureFrame CreateFrame(long streamEpoch, long startSample, float[] audio, string fingerprint, float renderRms = 0f)
        => new(new CaptureRange(streamEpoch, 1, 1, startSample, startSample + audio.Length, TimestampTicks: 1), SampleRate, 1, audio, HasDiscontinuity: false, fingerprint, RenderRms: renderRms);

    private sealed class RecordingConversationSession(string userId, string reply) : IConversationSession
    {
        public string ConversationId { get; } = $"conv-{userId}";
        public ConcurrentQueue<ConversationRequest> ReceivedRequestsQueue { get; } = new();
        public IReadOnlyList<ConversationRequest> ReceivedRequests => ReceivedRequestsQueue.ToArray();
        public bool Disposed { get; private set; }

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            ReceivedRequestsQueue.Enqueue(request);
            await Task.Yield();
            cancellationToken.ThrowIfCancellationRequested();
            yield return new ConversationTextDelta(reply);
            yield return new ConversationCompleted(reply);
        }

        public ValueTask DisposeAsync()
        {
            Disposed = true;
            return ValueTask.CompletedTask;
        }
    }

    private sealed class BackgroundCapableConversationSession(string userId, string reply)
        : IConversationSession, IConversationBackgroundOutput
    {
        private readonly Channel<ConversationBackgroundMessage> _channel = Channel.CreateUnbounded<ConversationBackgroundMessage>();
        private Guid _lastRequestId = Guid.NewGuid();

        public string ConversationId { get; } = $"bg-conv-{userId}";

        public Task StartAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopAsync() => Task.CompletedTask;

        public void EmitBackground(string text, BackgroundMessageSensitivity sensitivity = BackgroundMessageSensitivity.Private)
        {
            var message = new ConversationBackgroundMessage(
                Guid.NewGuid(),
                ConversationId,
                _lastRequestId,
                text,
                UserId: userId,
                Sensitivity: sensitivity);
            _channel.Writer.TryWrite(message);
        }

        public IAsyncEnumerable<ConversationBackgroundMessage> ReadBackgroundMessagesAsync(CancellationToken cancellationToken = default)
            => _channel.Reader.ReadAllAsync(cancellationToken);

        public async IAsyncEnumerable<ConversationEvent> StreamAsync(
            ConversationRequest request,
            [EnumeratorCancellation] CancellationToken cancellationToken = default)
        {
            _lastRequestId = request.RequestId;
            await Task.Yield();
            cancellationToken.ThrowIfCancellationRequested();
            yield return new ConversationTextDelta(reply);
            yield return new ConversationCompleted(reply);
        }

        public ValueTask DisposeAsync()
        {
            _channel.Writer.TryComplete();
            return ValueTask.CompletedTask;
        }
    }

    private sealed class RecordingTtsService : IStreamingTtsService
    {
        public int OutputSampleRate => SampleRate;
        public int OutputChannels => 1;
        public ConcurrentQueue<(string Text, TtsSynthesisOptions? Options)> Requests { get; } = new();

        public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "test" }];
        public TtsVoice? GetDefaultVoice() => new TtsVoice { Name = "test" };

        public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
        {
            Requests.Enqueue((text, options));
            return Task.FromResult(new TtsResult { Samples = new float[320], SampleRate = OutputSampleRate, Channels = 1, Voice = options?.Voice ?? "test" });
        }

        public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
            string text,
            TtsSynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            Requests.Enqueue((text, options));
            await Task.Yield();
            ct.ThrowIfCancellationRequested();
            yield return new TtsAudioChunk { Samples = new float[320], SampleRate = OutputSampleRate, Channels = 1, IsFinal = true, EmittedSeconds = 0.02 };
        }

        public void Dispose() { }
    }

    private sealed class ControllablePlaybackTtsService : IStreamingTtsService
    {
        public int OutputSampleRate => SampleRate;
        public int OutputChannels => 1;
        public volatile bool HoldPlayback;
        public TaskCompletionSource<bool> PlaybackEntered { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

        public IReadOnlyList<TtsVoice> ListVoices() => [new TtsVoice { Name = "test" }];
        public TtsVoice? GetDefaultVoice() => new TtsVoice { Name = "test" };

        public Task<TtsResult> SynthesizeAsync(string text, TtsSynthesisOptions? options = null, CancellationToken ct = default)
            => Task.FromResult(new TtsResult { Samples = new float[320], SampleRate = OutputSampleRate, Channels = 1, Voice = "test" });

        public async IAsyncEnumerable<TtsAudioChunk> SynthesizeStreamAsync(
            string text,
            TtsSynthesisOptions? options = null,
            [EnumeratorCancellation] CancellationToken ct = default)
        {
            yield return new TtsAudioChunk { Samples = new float[320], SampleRate = OutputSampleRate, Channels = 1, IsFinal = !HoldPlayback, EmittedSeconds = 0.02 };
            if (HoldPlayback)
            {
                PlaybackEntered.TrySetResult(true);
                await Task.Delay(Timeout.InfiniteTimeSpan, ct).ConfigureAwait(false);
            }
        }

        public void Dispose() { }
    }

    private sealed class DualTrackScriptedBargeInDetector(int embeddingDim) : IPlaybackBargeInDetector
    {
        private readonly ConcurrentQueue<ResolvedNearEndQuality> _qualities = new();
        private long _lastEpoch = 1;
        private long _lastStart;
        private long _lastEnd;

        public bool SupportsSpeakerConditioning => true;
        public int SpeakerEmbeddingDimension => embeddingDim;
        public float[]? LastConditioningEmbedding { get; private set; }
        public BargeInAction NextAction { get; set; } = BargeInAction.Continue;
        public SpeakerConditionedDtdTier NextTier { get; set; } = SpeakerConditionedDtdTier.Neutral;
        public bool NextHasNearEnd { get; set; }

        public void SetSpeakerEmbedding(ReadOnlySpan<float> embedding) => LastConditioningEmbedding = embedding.ToArray();
        public void ClearSpeakerEmbedding() => LastConditioningEmbedding = null;
        public void ResetSpeakerState() { }
        public void ResetDecisionState() { }
        public void ResetStream() { }
        public void Dispose() { }

        public int DrainResolvedQualities(Span<ResolvedNearEndQuality> destination)
        {
            int written = 0;
            while (written < destination.Length && _qualities.TryDequeue(out ResolvedNearEndQuality item))
                destination[written++] = item;
            return written;
        }

        public DtdProcessBatch Push(
            in DuplexAudioFrame frame,
            RenderDelayHint? primaryAecDelay,
            bool decisionEnabled,
            bool echoLearningEnabled,
            bool qualityObservationEnabled = false)
        {
            _lastEpoch = frame.StreamEpoch;
            _lastStart = frame.StartSample;
            _lastEnd = frame.EndSampleExclusive;
            if (!decisionEnabled || !NextHasNearEnd)
                return default;
            if (qualityObservationEnabled)
            {
                _qualities.Enqueue(new ResolvedNearEndQuality(
                    frame.StreamEpoch,
                    frame.StartSample,
                    frame.EndSampleExclusive,
                    NearEndProbability: 0.95f,
                    IsNearEndSpeech: true,
                    IsEchoLike: false));
            }
            return new DtdProcessBatch(
                HopCount: 1,
                ObservationCount: 1,
                HasObservation: true,
                IsNearEndSpeech: true,
                StateReset: false,
                RenderStatus: RenderTimelineStatus.Valid);
        }

        public BargeInDecision GetRecentDecision(TimeSpan window, int minDurationMs, float minRms)
        {
            if (!NextHasNearEnd)
                return default;
            return new BargeInDecision(
                Action: NextAction,
                FrameCount: 5,
                AcceptedFrameCount: 5,
                RejectedFrameCount: 0,
                EchoLikeFrameCount: 0,
                TotalDurationMs: 100,
                AcceptedDurationMs: 100,
                RequiredDurationMs: minDurationMs,
                ScoreDurationMs: 100,
                PeakScoreDurationMs: 100,
                LastFrameRms: 0.20,
                LastRequiredRms: minRms,
                MinRequiredRms: minRms,
                MaxRequiredRms: minRms,
                Reason: "scripted-dual-track",
                StreamEpoch: _lastEpoch,
                StartSample: _lastStart,
                EndSampleExclusive: _lastEnd,
                HasDiscontinuity: false,
                LatestFrameAccepted: true,
                FirstAcceptedStartSample: _lastStart,
                HasSpeakerConditioning: LastConditioningEmbedding is not null,
                LatestTargetProbability: NextTier == SpeakerConditionedDtdTier.FastConfirm ? 0.92f : 0.12f,
                PeakSmoothedTargetProbability: NextTier == SpeakerConditionedDtdTier.FastConfirm ? 0.92f : 0.12f,
                TargetConfirmedFrameCount: NextTier == SpeakerConditionedDtdTier.FastConfirm ? 3 : 0,
                SpeakerTier: NextTier);
        }

        public RenderAwareBargeInSnapshot GetSnapshot() => default;
    }

    private sealed class FixedBargeInDetectorFactory(IPlaybackBargeInDetector detector) : IPlaybackBargeInDetectorFactory
    {
        public IPlaybackBargeInDetector Create() => detector;
    }

    private sealed class MultiUserTestDuplexService : IAudioDuplexService
    {
        private readonly object _lock = new();
        private long _sequence;
        private long _capturePosition;
        private int _clearQueueCount;

        public AudioOptionsBase Options { get; } = new TestAudioOptions();
        public bool IsRecording { get; private set; }
        public bool IsPlaying { get; private set; }
        public int QueueSize => 0;
        public AudioServiceState State => IsRecording ? AudioServiceState.Active : AudioServiceState.Idle;
        public bool EnableAec { get; set; } = true;
        public bool EnableDnr { get; set; }
        public bool EnableHpf { get; set; }
        public long CurrentCapturePosition { get { lock (_lock) return _capturePosition; } }
        public int ClearQueueCount => Volatile.Read(ref _clearQueueCount);
        public volatile bool HoldPlaying;

        public event Action<ReadOnlySpan<float>>? AudioCaptured { add { } remove { } }
        public event EventHandler<AudioErrorEventArgs>? ErrorOccurred { add { } remove { } }
        public event EventHandler<AudioXrunEventArgs>? XrunOccurred { add { } remove { } }
        public event EventHandler? PlaybackCompleted;
        public event EventHandler<AudioQueueOverflowEventArgs>? QueueOverflowed { add { } remove { } }
        public event DuplexAudioFrameHandler? DuplexFrameCaptured;
        public event ProcessedCaptureFrameHandler? ProcessedCaptureFrameReady;

        public AudioSegment EmitIdentityAndProcessed(float[] samples)
        {
            lock (_lock)
            {
                long seq = ++_sequence;
                long start = _capturePosition;
                long end = checked(start + samples.Length);
                _capturePosition = end;
                var range = new CaptureRange(1, seq, seq, start, end, seq * TimeSpan.TicksPerMillisecond * 20);
                var duplexFrame = new DuplexAudioFrame(
                    seq,
                    range.TimestampTicks,
                    Options.SampleRate,
                    Options.ChannelCount,
                    (uint)samples.Length,
                    false,
                    ReadOnlyMemory<float>.Empty,
                    samples,
                    samples,
                    samples,
                    StreamEpoch: 1,
                    StartSample: start);
                DuplexFrameCaptured?.Invoke(in duplexFrame);

                var processed = new ProcessedCaptureFrame(range, Options.SampleRate, Options.ChannelCount, samples, DelaySamples: 0, HasDiscontinuity: false);
                ProcessedCaptureFrameReady?.Invoke(in processed);
                return AudioSegment.From(in range);
            }
        }

        public AudioSegment EmitDuplexAndIdentity(float[] nearEndSamples, float[] renderSamples)
        {
            lock (_lock)
            {
                long seq = ++_sequence;
                long start = _capturePosition;
                long end = checked(start + nearEndSamples.Length);
                _capturePosition = end;
                var range = new CaptureRange(1, seq, seq, start, end, seq * TimeSpan.TicksPerMillisecond * 20);
                var duplexFrame = new DuplexAudioFrame(
                    seq,
                    range.TimestampTicks,
                    Options.SampleRate,
                    Options.ChannelCount,
                    (uint)nearEndSamples.Length,
                    true,
                    renderSamples,
                    nearEndSamples,
                    nearEndSamples,
                    nearEndSamples,
                    StreamEpoch: 1,
                    StartSample: start);
                DuplexFrameCaptured?.Invoke(in duplexFrame);

                var processed = new ProcessedCaptureFrame(range, Options.SampleRate, Options.ChannelCount, nearEndSamples, DelaySamples: 0, HasDiscontinuity: false);
                ProcessedCaptureFrameReady?.Invoke(in processed);
                return AudioSegment.From(in range);
            }
        }

        public IReadOnlyList<AudioDevice> ListAudioDevices(AudioDeviceType? deviceType = null, bool includeAllBackends = false) => [];
        public int GetDefaultInputDevice() => 0;
        public int GetDefaultOutputDevice() => 0;
        public Task StartRecordingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopRecordingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StartPlayingAsync(int deviceIndex = -1, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task StopPlayingAsync(CancellationToken cancellationToken = default) => Task.CompletedTask;
        public Task SwitchDeviceAsync(int deviceIndex, CancellationToken cancellationToken = default) => Task.CompletedTask;
        public void ClearQueue() { Interlocked.Increment(ref _clearQueueCount); IsPlaying = false; }
        public bool TryEnqueue(ReadOnlySpan<float> data, out int droppedSamples)
        {
            droppedSamples = 0;
            IsPlaying = true;
            if (!HoldPlaying)
            {
                _ = Task.Run(async () =>
                {
                    await Task.Delay(5);
                    if (!HoldPlaying)
                    {
                        IsPlaying = false;
                        PlaybackCompleted?.Invoke(this, EventArgs.Empty);
                    }
                });
            }
            return true;
        }
        public Task StartAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default) { IsRecording = true; return Task.CompletedTask; }
        public Task StopAsync(int inputDeviceIndex = -1, int outputDeviceIndex = -1, CancellationToken cancellationToken = default) { IsRecording = false; IsPlaying = false; return Task.CompletedTask; }
        public Task StopAsync(CancellationToken cancellationToken = default) { IsRecording = false; IsPlaying = false; return Task.CompletedTask; }
        public void Dispose() { }
    }

    private sealed class SimpleEnergyVad(int sampleRate) : IVoiceActivityDetectionService
    {
        private const int FrameLength = 400;
        private const int FrameShift = 160;
        private readonly List<float> _remainder = [];
        private long _streamEpoch;
        private long _originSample;
        private long _frameIndex;
        private bool _hasTimeline;

        public event EventHandler<VadSpeechEventArgs>? SpeechStarted { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? Speaking { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? SpeechEnded { add { } remove { } }
        public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated;

        public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
        {
            if (samples.IsEmpty)
                return;
            if (!_hasTimeline || segment.StreamEpoch != _streamEpoch)
            {
                _hasTimeline = true;
                _streamEpoch = segment.StreamEpoch;
                _originSample = segment.StartSample;
                _frameIndex = 0;
                _remainder.Clear();
            }

            for (int i = 0; i < samples.Length; i++)
                _remainder.Add(samples[i]);

            int consumed = 0;
            while (_remainder.Count - consumed >= FrameLength)
            {
                double energy = 0;
                for (int i = 0; i < FrameLength; i++)
                {
                    float s = _remainder[consumed + i];
                    energy += (double)s * s;
                }
                float rms = MathF.Sqrt((float)(energy / FrameLength));
                bool isSpeech = rms >= 0.02f;
                long idx = ++_frameIndex;
                TimeSpan frameDuration = TimeSpan.FromSeconds(FrameShift / (double)sampleRate);
                TimeSpan timestamp = TimeSpan.FromSeconds((idx - 1) * FrameShift / (double)sampleRate);
                long frameStart = _originSample + (idx - 1) * FrameShift;
                var frameSegment = new AudioSegment(_streamEpoch, frameStart, frameStart + FrameShift);
                ProbabilityUpdated?.Invoke(
                    this,
                    new VadProbabilityEventArgs(isSpeech ? 0.95f : 0.05f, isSpeech ? 0.95f : 0.05f, isSpeech, idx, timestamp, frameDuration, frameSegment));
                consumed += FrameShift;
            }

            if (consumed > 0)
                _remainder.RemoveRange(0, consumed);
        }

        public void Reset()
        {
            _remainder.Clear();
            _hasTimeline = false;
            _frameIndex = 0;
        }

        public void Dispose() { }
    }
}
