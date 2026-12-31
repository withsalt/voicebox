using System.Diagnostics;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Policies;
using VoiceBox.Assistant.Capabilities.Speaker.Profiles;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.SpeakerEnrollment;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class SpeakerEnrollmentTests
{
    [Fact]
    public void SpeakerProfileBuilder_DiscardsOutlierAndSelectsDiversePrototypes()
    {
        using var service = new FakeSpeakerService(embeddingSize: 4, threshold: 0.65f);
        var options = new SpeakerEnrollmentOptions
        {
            MinPrototypesPerBank = 2,
            MaxPrototypesPerBank = 4,
        };
        var builder = new SpeakerProfileBuilder(service, options);
        var quality = new SpeakerEnrollmentSegmentQuality(TimeSpan.FromSeconds(2), 0.2, 0.6, 0, 0, 0.9, 0, 3, 0.95);

        SpeakerProfileBuilder.SegmentEmbedding[] segments =
        [
            new(SpeakerEnrollmentCondition.Clean, 0, FakeSpeakerService.Normalize([1.00f, 0.00f, 0.00f, 0.00f]), quality, []),
            new(SpeakerEnrollmentCondition.Clean, 1, FakeSpeakerService.Normalize([0.98f, 0.20f, 0.00f, 0.00f]), quality, []),
            new(SpeakerEnrollmentCondition.Clean, 2, FakeSpeakerService.Normalize([0.98f, -0.20f, 0.00f, 0.00f]), quality, []),
            new(SpeakerEnrollmentCondition.Clean, 3, FakeSpeakerService.Normalize([0.99f, 0.05f, 0.12f, 0.00f]), quality, []),
            new(SpeakerEnrollmentCondition.Clean, 4, FakeSpeakerService.Normalize([0.00f, 0.00f, 0.00f, 1.00f]), quality, []),
        ];

        SpeakerProfileBuilder.BankBuildResult? result = builder.TryBuildBank(segments, minRetained: 3);

        Assert.NotNull(result);
        Assert.True(result!.Bank.IsUsable);
        Assert.Equal(4, result.Retained.Count);
        Assert.Single(result.Discarded);
        Assert.Equal(4, result.Discarded[0].SegmentIndex);
        Assert.InRange(result.Bank.Prototypes.Count, 2, 4);
    }

    [Fact]
    public async Task SpeakerProfileStore_SaveLoadRoundTrip_AndRequireVariantFailsClosed()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, true, "TestAec");
        var cleanBank = new SpeakerPrototypeBank(
            FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]),
            [
                new SpeakerPrototype("clean-1", FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]), 0.95f),
                new SpeakerPrototype("clean-2", FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]), 0.95f),
            ]);
        var variant = new SpeakerProfileVariant(
            "variant-1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = cleanBank,
            },
            SpeakerProfileQuality.Empty);
        var profile = new SpeakerProfile(
            "owner",
            DateTimeOffset.UtcNow,
            SpeakerProfileStore.DescribeProvider(service),
            [variant]);

        string tempDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-spk-test-{Guid.NewGuid():N}");
        string profilePath = Path.Combine(tempDir, "owner-profile.json");
        try
        {
            await SpeakerProfileStore.SaveAsync(service, profilePath, profile, TimeProvider.System);
            SpeakerProfile loaded = SpeakerProfileStore.Load(service, profilePath, expectedSpeakerId: "owner");

            SpeakerProfileVariant matched = SpeakerProfileStore.RequireVariant(loaded, descriptor, [SpeakerPurposeBank.CleanNearEnd], profilePath);
            Assert.Equal(variant.VariantId, matched.VariantId);

            // Missing DoubleTalk bank fails closed.
            Assert.Throws<InvalidOperationException>(() =>
                SpeakerProfileStore.RequireVariant(loaded, descriptor, [SpeakerPurposeBank.DoubleTalkNearEnd], profilePath));

            // Different frontend fingerprint fails closed.
            IdentityCaptureDescriptor wrongDescriptor = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, true, true, "OtherAec");
            Assert.Throws<InvalidOperationException>(() =>
                SpeakerProfileStore.RequireVariant(loaded, wrongDescriptor, [SpeakerPurposeBank.CleanNearEnd], profilePath));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public async Task SpeakerProfileStore_Decode_ThrowsInvalidDataException_OnJsonNullEntries_AndHasUsableProfileFailsClosed()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        var options = new SpeakerEnrollmentOptions();
        var builder = new SpeakerProfileBuilder(
            service,
            options,
            descriptor,
            new VoiceAssistantSpeakerOptions { Thresholds = new(0.65f) },
            NullLogger.Instance);

        string tempDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-spk-null-{Guid.NewGuid():N}");
        string nullVariantDir = Path.Combine(tempDir, "null-variant");
        string nullBankDir = Path.Combine(tempDir, "null-bank");
        string nullVariantPath = SpeakerRegistryStore.ResolveUserProfilePath(nullVariantDir, "owner");
        string nullBankPath = SpeakerRegistryStore.ResolveUserProfilePath(nullBankDir, "owner");
        Directory.CreateDirectory(Path.GetDirectoryName(nullVariantPath)!);
        Directory.CreateDirectory(Path.GetDirectoryName(nullBankPath)!);
        try
        {
            const string registryJson = "{\"formatVersion\":1,\"schema\":\"speaker-registry-v1\","
                + "\"users\":[{\"userId\":\"owner\",\"displayName\":\"Owner\",\"enabled\":true}]}";
            await File.WriteAllTextAsync(SpeakerRegistryStore.ResolveRegistryFilePath(nullVariantDir), registryJson);
            await File.WriteAllTextAsync(SpeakerRegistryStore.ResolveRegistryFilePath(nullBankDir), registryJson);

            string providerJson = $"{{\"serviceId\":\"FakeSpeakerService\",\"serviceType\":\"{service.GetType().FullName}\","
                + "\"sampleRate\":16000,\"embeddingSize\":4,\"chunkSamples\":1280,\"stepSamples\":320}";
            string nullVariantDoc = $"{{\"formatVersion\":9,\"schema\":\"speaker-profile-v4\",\"speakerId\":\"owner\","
                + $"\"provider\":{providerJson},\"variants\":[null]}}";
            string nullBankDoc = $"{{\"formatVersion\":9,\"schema\":\"speaker-profile-v4\",\"speakerId\":\"owner\","
                + $"\"provider\":{providerJson},"
                + "\"variants\":[{\"variantId\":\"v1\",\"frontendFingerprint\":\"fp\",\"tapId\":\"t\",\"banks\":{\"cleanNearEnd\":null}}]}";
            await File.WriteAllTextAsync(nullVariantPath, nullVariantDoc);
            await File.WriteAllTextAsync(nullBankPath, nullBankDoc);

            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, nullVariantPath, expectedSpeakerId: "owner"));
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, nullBankPath, expectedSpeakerId: "owner"));
            Assert.False(builder.HasUsableProfile(nullVariantDir, "owner", requireDoubleTalkBank: false));
            Assert.False(builder.HasUsableProfile(nullBankDir, "owner", requireDoubleTalkBank: false));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public async Task SpeakerProfileStore_Decode_ThrowsInvalidDataException_OnOverflowingOrNonPositiveEmbeddingSize()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4);
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        var options = new SpeakerEnrollmentOptions();
        var builder = new SpeakerProfileBuilder(
            service,
            options,
            descriptor,
            new VoiceAssistantSpeakerOptions { Thresholds = new(0.65f) },
            NullLogger.Instance);

        string tempDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-spk-overflow-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            (string CaseName, int EmbeddingDimension, string CentroidBase64)[] cases =
            [
                ("overflow-4b", 0x40000001, "AAAAAA=="),
                ("overflow-0b", 0x40000000, ""),
                ("negative", -1, ""),
                ("zero", 0, ""),
            ];

            foreach ((string caseName, int embeddingSize, string centroid) in cases)
            {
                string caseDir = Path.Combine(tempDir, caseName);
                string path = SpeakerRegistryStore.ResolveUserProfilePath(caseDir, "owner");
                Directory.CreateDirectory(Path.GetDirectoryName(path)!);
                await File.WriteAllTextAsync(
                    SpeakerRegistryStore.ResolveRegistryFilePath(caseDir),
                    "{\"formatVersion\":1,\"schema\":\"speaker-registry-v1\",\"users\":[{\"userId\":\"owner\",\"displayName\":\"Owner\",\"enabled\":true}]}");
                string providerJson = $"{{\"serviceId\":\"FakeSpeakerService\",\"serviceType\":\"{service.GetType().FullName}\","
                    + $"\"sampleRate\":16000,\"embeddingSize\":{embeddingSize},\"chunkSamples\":1280,\"stepSamples\":320}}";
                string docJson = $"{{\"formatVersion\":9,\"schema\":\"speaker-profile-v4\",\"speakerId\":\"owner\",\"provider\":{providerJson},"
                    + $"\"variants\":[{{\"variantId\":\"v1\",\"frontendFingerprint\":\"fp\",\"tapId\":\"t\","
                    + $"\"banks\":{{\"cleanNearEnd\":{{\"centroid\":\"{centroid}\",\"prototypes\":[]}}}}}}]}}";
                await File.WriteAllTextAsync(path, docJson);

                Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, path, expectedSpeakerId: "owner"));
                Assert.False(builder.HasUsableProfile(caseDir, "owner", requireDoubleTalkBank: false));
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public async Task SpeakerProfileBuilder_SaveProfileAsync_PreservesOtherVariantsAndUpdatesMatchingVariantInPlace()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, threshold: 0.65f);
        IdentityCaptureDescriptor descriptorA = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, true, "FrontendA");
        IdentityCaptureDescriptor descriptorB = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, true, true, "FrontendB");

        var options = new SpeakerEnrollmentOptions
        {
            MinPrototypesPerBank = 2,
            MaxPrototypesPerBank = 4,
        };
        var speakerOptions = new VoiceAssistantSpeakerOptions { Thresholds = new(0.65f) };
        var builderA = new SpeakerProfileBuilder(service, options, descriptorA, speakerOptions, NullLogger.Instance);
        var builderB = new SpeakerProfileBuilder(service, options, descriptorB, speakerOptions, NullLogger.Instance);
        var quality = new SpeakerEnrollmentSegmentQuality(TimeSpan.FromSeconds(2), 0.2, 0.6, 0, 0, 0.9, 0, 3, 0.95);

        SpeakerProfileBuilder.BankBuildResult BuildClean(float[] e0, float[] e1, float[] e2)
        {
            SpeakerProfileBuilder.SegmentEmbedding[] segments =
            [
                new(SpeakerEnrollmentCondition.Clean, 0, FakeSpeakerService.Normalize(e0), quality, []),
                new(SpeakerEnrollmentCondition.Clean, 1, FakeSpeakerService.Normalize(e1), quality, []),
                new(SpeakerEnrollmentCondition.Clean, 2, FakeSpeakerService.Normalize(e2), quality, []),
            ];
            return builderA.TryBuildBank(segments, minRetained: 2) ?? throw new InvalidOperationException("Failed to build test bank.");
        }

        SpeakerProfileBuilder.BankBuildResult bankA1 = BuildClean([1.00f, 0.00f, 0.00f, 0.00f], [0.99f, 0.14f, 0.00f, 0.00f], [0.99f, -0.14f, 0.00f, 0.00f]);
        SpeakerProfileBuilder.BankBuildResult bankB = BuildClean([0.00f, 1.00f, 0.00f, 0.00f], [0.14f, 0.99f, 0.00f, 0.00f], [-0.14f, 0.99f, 0.00f, 0.00f]);
        SpeakerProfileBuilder.BankBuildResult bankBDt = BuildClean([0.00f, 0.98f, 0.20f, 0.00f], [0.12f, 0.98f, 0.16f, 0.00f], [-0.12f, 0.98f, 0.16f, 0.00f]);
        SpeakerProfileBuilder.BankBuildResult bankA2 = BuildClean([0.00f, 0.00f, 1.00f, 0.00f], [0.00f, 0.14f, 0.99f, 0.00f], [0.00f, -0.14f, 0.99f, 0.00f]);

        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-spk-variants-{Guid.NewGuid():N}");
        string profilePath = SpeakerRegistryStore.ResolveUserProfilePath(registryDir, "owner");
        var owner = new AssistantUserProfile("owner", "Owner");
        try
        {
            SpeakerEnrollmentResult resA1 = await builderA.SaveProfileAsync(registryDir, owner, bankA1, null, 0.90, 0, 0, CancellationToken.None);
            SpeakerEnrollmentResult resB = await builderB.SaveProfileAsync(registryDir, owner, bankB, bankBDt, 0.88, 0.82, 0, CancellationToken.None);

            SpeakerProfile afterTwo = SpeakerProfileStore.Load(service, profilePath, expectedSpeakerId: "owner");
            Assert.Equal(2, afterTwo.Variants.Count);
            SpeakerProfileVariant loadedA1 = SpeakerProfileStore.RequireVariant(afterTwo, descriptorA, [SpeakerPurposeBank.CleanNearEnd], profilePath);
            SpeakerProfileVariant loadedB1 = SpeakerProfileStore.RequireVariant(
                afterTwo, descriptorB, [SpeakerPurposeBank.CleanNearEnd, SpeakerPurposeBank.DoubleTalkNearEnd], profilePath);
            Assert.Equal(resA1.VariantId, loadedA1.VariantId);
            Assert.Equal(resB.VariantId, loadedB1.VariantId);

            SpeakerEnrollmentResult resA2 = await builderA.SaveProfileAsync(registryDir, owner, bankA2, null, 0.92, 0, 0, CancellationToken.None);
            Assert.NotEqual(resA1.VariantId, resA2.VariantId);

            SpeakerProfile afterReenroll = SpeakerProfileStore.Load(service, profilePath, expectedSpeakerId: "owner");
            Assert.Equal(2, afterReenroll.Variants.Count);
            SpeakerProfileVariant loadedA2 = SpeakerProfileStore.RequireVariant(afterReenroll, descriptorA, [SpeakerPurposeBank.CleanNearEnd], profilePath);
            SpeakerProfileVariant loadedB2 = SpeakerProfileStore.RequireVariant(
                afterReenroll, descriptorB, [SpeakerPurposeBank.CleanNearEnd, SpeakerPurposeBank.DoubleTalkNearEnd], profilePath);
            Assert.Equal(resA2.VariantId, loadedA2.VariantId);
            Assert.Equal(resB.VariantId, loadedB2.VariantId);
        }
        finally
        {
            if (Directory.Exists(registryDir))
                Directory.Delete(registryDir, recursive: true);
        }
    }

    [Theory]
    [InlineData(0.0)]
    [InlineData(0.6)]
    [InlineData(2.6)]
    public async Task CaptureSession_PreSpeechWait_0s_0p6s_2p6s_AllPassWith256To160Alignment(double preSilenceSeconds)
    {
        const int sampleRate = 16000;
        const int blockSamples = 256;
        int requiredSamples = sampleRate * 5 / 2;
        int preSilenceSamples = (int)Math.Round(preSilenceSeconds * sampleRate);

        using var audio = new FakeAudioDuplexService();
        using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, threshold: 0.65f);
        var options = new SpeakerEnrollmentOptions
        {
            SegmentDuration = TimeSpan.FromSeconds(2.5),
            SegmentTimeout = TimeSpan.FromSeconds(10),
        };
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frames = new IdentityCaptureFrameFactory(descriptor);
        var quality = new SpeakerEnrollmentQualityEvaluator(speaker, options);

        await using var session = new SpeakerEnrollmentCaptureSession(audio, vad, sampleRate, options, stimulus: null, frames, quality, NullLogger.Instance);
        session.AttachSubscriptions();
        await session.StartAudioAsync(CancellationToken.None);

        float[] pcm = new float[preSilenceSamples + requiredSamples + 1600];
        for (int i = 0; i < requiredSamples + 800; i++)
            pcm[preSilenceSamples + i] = 0.25f * MathF.Sin(2f * MathF.PI * 300f * i / sampleRate);

        Task<SpeakerEnrollmentCaptureSession.SegmentEvaluation> recordTask = session.RecordSegmentAsync(
            SpeakerEnrollmentStage.CleanEnrollment,
            SpeakerEnrollmentCondition.Clean,
            index: 0,
            count: 5,
            attempt: 1,
            requiredSamples: requiredSamples,
            pacer: null,
            CancellationToken.None);

        await WaitUntilAsync(() => vad.ResetCount >= 2);
        EmitPcmInBlocks(audio, pcm, sampleRate, blockSamples, streamEpoch: 1, startSampleOffset: 1024, renderAmplitude: 0f);

        SpeakerEnrollmentCaptureSession.SegmentEvaluation evaluation = await recordTask;
        Assert.Equal(SpeakerEnrollmentReasonCode.SegmentAccepted, evaluation.Reason);
        Assert.True(evaluation.Accepted);
        Assert.NotNull(evaluation.Embedding);
        Assert.True(evaluation.Quality.SpeechRatio >= 0.95);
        Assert.True(evaluation.Quality.EmbeddingWindowCount >= 2);
    }

    [Fact]
    public async Task SegmentCollector_PauseSplitsIntoIndependentRuns_AndNeverSplicesWindowsAcrossPause()
    {
        const int sampleRate = 16000;
        const int blockSamples = 256;
        int run1Samples = sampleRate * 6 / 5; // 1.2s
        int pauseSamples = sampleRate / 2;    // 0.5s > 150ms bridge
        int run2Samples = sampleRate * 13 / 10; // 1.3s
        int requiredSamples = sampleRate * 5 / 2; // 2.5s

        var collector = new SpeakerEnrollmentSegmentCollector(sampleRate, TimeSpan.FromMilliseconds(150));
        using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frameFactory = new IdentityCaptureFrameFactory(descriptor);

        Task<SpeakerEnrollmentSegmentCollector.Capture> task = collector.Begin(requiredSamples, out long attemptId);
        vad.ProbabilityUpdated += (_, e) => collector.OnProbability(attemptId, e);

        float[] pcm = new float[run1Samples + pauseSamples + run2Samples + 1600];
        for (int i = 0; i < run1Samples; i++)
            pcm[i] = 0.20f * MathF.Sin(2f * MathF.PI * 220f * i / sampleRate);
        for (int i = 0; i < run2Samples + 800; i++)
            pcm[run1Samples + pauseSamples + i] = 0.30f * MathF.Sin(2f * MathF.PI * 440f * i / sampleRate);

        long seq = 1;
        for (int offset = 0; offset + blockSamples <= pcm.Length && !task.IsCompleted; offset += blockSamples)
        {
            var chunk = pcm.AsMemory(offset, blockSamples);
            var duplex = new DuplexAudioFrame(
                seq++,
                offset,
                sampleRate,
                1,
                blockSamples,
                true,
                ReadOnlyMemory<float>.Empty,
                chunk,
                chunk,
                chunk,
                StreamEpoch: 1,
                StartSample: 500 + offset);
            Assert.True(frameFactory.TryCreate(in duplex, out IdentityCaptureFrame identity));
            Assert.True(collector.TryAcceptIdentityFrame(attemptId, in identity, renderActive: false, out _));
            CaptureRange sourceRange = identity.SourceRange;
            var segment = AudioSegment.From(in sourceRange);
            vad.FeedAudio(identity.Audio.Span, in segment);
        }

        Assert.True(task.IsCompletedSuccessfully);
        SpeakerEnrollmentSegmentCollector.Capture capture = await task;
        Assert.Equal(2, capture.SpeechRuns.Count);
        Assert.True(capture.SpeechRuns[0].Length >= sampleRate);
        Assert.True(capture.SpeechRuns[1].Length >= sampleRate);

        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, threshold: 0.65f);
        var evaluator = new SpeakerEnrollmentQualityEvaluator(speaker, new SpeakerEnrollmentOptions());
        SpeakerEnrollmentCaptureSession.SegmentEvaluation eval = evaluator.Evaluate(capture, SpeakerEnrollmentCondition.Clean, 0, requiredSamples);
        Assert.True(eval.Accepted);
        Assert.Equal(4, eval.Quality.EmbeddingWindowCount);
    }

    [Fact]
    public async Task SegmentCollector_TimelineGap_FailsWithTimelineGapAndIgnoresStaleProbabilities()
    {
        const int sampleRate = 16000;
        var collector = new SpeakerEnrollmentSegmentCollector(sampleRate, TimeSpan.FromMilliseconds(150));
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frameFactory = new IdentityCaptureFrameFactory(descriptor);

        Task<SpeakerEnrollmentSegmentCollector.Capture> attempt1 = collector.Begin(1600, out long id1);
        float[] tone = Enumerable.Range(0, 256).Select(i => 0.2f * MathF.Sin(2f * MathF.PI * 300f * i / sampleRate)).ToArray();

        var frame1 = new DuplexAudioFrame(1, 0, sampleRate, 1, 256, true, default, tone, tone, tone, StreamEpoch: 1, StartSample: 0);
        Assert.True(frameFactory.TryCreate(in frame1, out IdentityCaptureFrame idFrame1));
        Assert.True(collector.TryAcceptIdentityFrame(id1, in idFrame1, renderActive: false, out bool gap1));
        Assert.False(gap1);

        // Non-contiguous jump triggers TimelineGap and resets alignment state.
        var gapped = new DuplexAudioFrame(2, 1, sampleRate, 1, 256, true, default, tone, tone, tone, StreamEpoch: 1, StartSample: 1024);
        Assert.True(frameFactory.TryCreate(in gapped, out IdentityCaptureFrame idGapped));
        Assert.False(collector.TryAcceptIdentityFrame(id1, in idGapped, renderActive: false, out bool gap2));
        Assert.True(gap2);

        SpeakerEnrollmentSegmentCollector.Capture gapResult = await attempt1;
        Assert.Equal(SpeakerEnrollmentReasonCode.TimelineGap, gapResult.FailureReason);
        Assert.Equal(0, collector.ActiveAttemptId);

        // Start a fresh attempt and fire a stale probability tagged with id1: must be ignored.
        Task<SpeakerEnrollmentSegmentCollector.Capture> attempt2 = collector.Begin(320, out long id2);
        Assert.NotEqual(id1, id2);
        var frame2 = new DuplexAudioFrame(3, 2, sampleRate, 1, 256, true, default, tone, tone, tone, StreamEpoch: 2, StartSample: 0);
        Assert.True(frameFactory.TryCreate(in frame2, out IdentityCaptureFrame idFrame2));
        Assert.True(collector.TryAcceptIdentityFrame(id2, in idFrame2, renderActive: false, out _));

        collector.OnProbability(
            id1,
            new VadProbabilityEventArgs(0.95f, 0.95f, true, 1, TimeSpan.Zero, TimeSpan.FromMilliseconds(10), new AudioSegment(2, 0, 160)));
        // Same active attempt id2 with wrong stream epoch (1 != 2) or out-of-bounds segment ([256, 416)) must also be ignored.
        collector.OnProbability(
            id2,
            new VadProbabilityEventArgs(0.95f, 0.95f, true, 2, TimeSpan.Zero, TimeSpan.FromMilliseconds(10), new AudioSegment(1, 0, 160)));
        collector.OnProbability(
            id2,
            new VadProbabilityEventArgs(0.95f, 0.95f, true, 3, TimeSpan.FromMilliseconds(16), TimeSpan.FromMilliseconds(10), new AudioSegment(2, 256, 416)));
        Assert.False(attempt2.IsCompleted);
        SpeakerEnrollmentSegmentCollector.Capture? partial = collector.End();
        Assert.NotNull(partial);
        Assert.Equal(0, partial!.VadSpeechSamples);

        // Positive control: active attempt with matching epoch and in-bounds segment IS counted.
        Task<SpeakerEnrollmentSegmentCollector.Capture> attempt3 = collector.Begin(320, out long id3);
        var frame3 = new DuplexAudioFrame(4, 3, sampleRate, 1, 256, true, default, tone, tone, tone, StreamEpoch: 2, StartSample: 0);
        Assert.True(frameFactory.TryCreate(in frame3, out IdentityCaptureFrame idFrame3));
        Assert.True(collector.TryAcceptIdentityFrame(id3, in idFrame3, renderActive: false, out _));
        collector.OnProbability(
            id3,
            new VadProbabilityEventArgs(0.95f, 0.95f, true, 4, TimeSpan.Zero, TimeSpan.FromMilliseconds(10), new AudioSegment(2, 0, 160)));
        SpeakerEnrollmentSegmentCollector.Capture? validPartial = collector.End();
        Assert.NotNull(validPartial);
        Assert.Equal(160, validPartial!.VadSpeechSamples);
        Assert.True(attempt3.IsCompleted);
    }

    [Fact]
    public async Task CaptureSession_TimelineGap_ResetsVadAndAllowsNextAttemptToRecoverCleanly()
    {
        const int sampleRate = 16000;
        const int blockSamples = 256;
        int requiredSamples = sampleRate;
        using var audio = new FakeAudioDuplexService();
        using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, threshold: 0.65f);
        var options = new SpeakerEnrollmentOptions
        {
            SegmentDuration = TimeSpan.FromSeconds(1.0),
            SegmentTimeout = TimeSpan.FromSeconds(5),
            MinCleanSnrDb = 0.0,
            MinNoiseFloorFrames = 1,
            MinSpeechRatio = 0.5,
        };
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frames = new IdentityCaptureFrameFactory(descriptor);
        var quality = new SpeakerEnrollmentQualityEvaluator(speaker, options);

        await using var session = new SpeakerEnrollmentCaptureSession(audio, vad, sampleRate, options, stimulus: null, frames, quality, NullLogger.Instance);
        session.AttachSubscriptions();
        await session.StartAudioAsync(CancellationToken.None);

        float[] block = Enumerable.Range(0, blockSamples).Select(i => 0.25f * MathF.Sin(2f * MathF.PI * 300f * i / sampleRate)).ToArray();

        // Attempt 1 encounters a timeline gap: session must fail with TimelineGap and reset strict VAD so attempt 2 does not throw.
        Task<SpeakerEnrollmentCaptureSession.SegmentEvaluation> attempt1 = session.RecordSegmentAsync(
            SpeakerEnrollmentStage.CleanEnrollment,
            SpeakerEnrollmentCondition.Clean,
            index: 0,
            count: 1,
            attempt: 1,
            requiredSamples: requiredSamples,
            pacer: null,
            CancellationToken.None);
        await WaitUntilAsync(() => vad.ResetCount >= 1);
        int resetsBeforeGap = vad.ResetCount;
        EmitPcmInBlocks(audio, block, sampleRate, blockSamples, streamEpoch: 1, startSampleOffset: 0, renderAmplitude: 0f);
        EmitPcmInBlocks(audio, block, sampleRate, blockSamples, streamEpoch: 1, startSampleOffset: 1024, renderAmplitude: 0f);

        SpeakerEnrollmentCaptureSession.SegmentEvaluation eval1 = await attempt1;
        Assert.Equal(SpeakerEnrollmentReasonCode.TimelineGap, eval1.Reason);
        Assert.True(vad.ResetCount > resetsBeforeGap);

        // Attempt 2 starts on a fresh timeline; strict contiguity VAD must accept it cleanly without non-contiguous failure.
        float[] cleanSpeech = Enumerable.Range(0, requiredSamples + 1600)
            .Select(i => 0.25f * MathF.Sin(2f * MathF.PI * 300f * i / sampleRate))
            .ToArray();
        int resetsBeforeAttempt2 = vad.ResetCount;
        Task<SpeakerEnrollmentCaptureSession.SegmentEvaluation> attempt2 = session.RecordSegmentAsync(
            SpeakerEnrollmentStage.CleanEnrollment,
            SpeakerEnrollmentCondition.Clean,
            index: 0,
            count: 1,
            attempt: 2,
            requiredSamples: requiredSamples,
            pacer: null,
            CancellationToken.None);
        await WaitUntilAsync(() => vad.ResetCount > resetsBeforeAttempt2);
        EmitPcmInBlocks(audio, cleanSpeech, sampleRate, blockSamples, streamEpoch: 2, startSampleOffset: 0, renderAmplitude: 0f);

        SpeakerEnrollmentCaptureSession.SegmentEvaluation eval2 = await attempt2;
        Assert.Equal(SpeakerEnrollmentReasonCode.SegmentAccepted, eval2.Reason);
        Assert.True(eval2.Accepted);
    }

    [Fact]
    public void QualityEvaluator_ClassifiesDistinctSignalFailures_AndDoubleTalkRenderOverlapExcludesWait()
    {
        const int sampleRate = 16000;
        int required = sampleRate;
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, threshold: 0.65f);
        var options = new SpeakerEnrollmentOptions
        {
            MinRms = 0.01f,
            MaxClippingRatio = 0.002,
            MaxDcOffset = 0.02,
            MinCleanSnrDb = 6.0,
            MinNoiseFloorFrames = 10,
            MinRenderActiveRatio = 0.7,
        };
        var evaluator = new SpeakerEnrollmentQualityEvaluator(speaker, options);

        float[] cleanTone = CreateSine(required, sampleRate, amplitude: 0.20f);

        // 1. NoSpeechDetected
        var noSpeech = new SpeakerEnrollmentSegmentCollector.Capture([], 0, sampleRate, 0, 0, 20);
        Assert.Equal(SpeakerEnrollmentReasonCode.NoSpeechDetected, evaluator.Evaluate(noSpeech, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 2. Non-finite sample -> InvalidEmbedding
        float[] nanAudio = (float[])cleanTone.Clone();
        nanAudio[123] = float.NaN;
        var nanCapture = new SpeakerEnrollmentSegmentCollector.Capture([nanAudio], required, required, 0, 0, 0);
        Assert.Equal(SpeakerEnrollmentReasonCode.InvalidEmbedding, evaluator.Evaluate(nanCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 3. Clipping
        float[] clippedAudio = Enumerable.Repeat(1.0f, required).ToArray();
        var clippedCapture = new SpeakerEnrollmentSegmentCollector.Capture([clippedAudio], required, required, 0, 0, 0);
        Assert.Equal(SpeakerEnrollmentReasonCode.Clipping, evaluator.Evaluate(clippedCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 4. DcOffset
        float[] dcAudio = cleanTone.Select(v => v + 0.10f).ToArray();
        var dcCapture = new SpeakerEnrollmentSegmentCollector.Capture([dcAudio], required, required, 0, 0, 0);
        Assert.Equal(SpeakerEnrollmentReasonCode.DcOffset, evaluator.Evaluate(dcCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 5. LowEnergy
        float[] quietAudio = CreateSine(required, sampleRate, amplitude: 0.002f);
        var quietCapture = new SpeakerEnrollmentSegmentCollector.Capture([quietAudio], required, required, 0, 0, 0);
        Assert.Equal(SpeakerEnrollmentReasonCode.LowEnergy, evaluator.Evaluate(quietCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 6. TooNoisy (clean SNR < 6 dB with >= 10 noise floor frames)
        var noisyCapture = new SpeakerEnrollmentSegmentCollector.Capture([cleanTone], required, required * 2, 0, NoiseFloorRms: 0.12, NonSpeechFrameCount: 20);
        Assert.Equal(SpeakerEnrollmentReasonCode.TooNoisy, evaluator.Evaluate(noisyCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 7. DoubleTalk without render overlap -> NoRenderDuringDoubleTalk
        var noRenderDt = new SpeakerEnrollmentSegmentCollector.Capture(
            [cleanTone],
            required,
            required * 3,
            SpeechSamplesWithRender: required / 4,
            NoiseFloorRms: 0.12,
            NonSpeechFrameCount: 20);
        Assert.Equal(
            SpeakerEnrollmentReasonCode.NoRenderDuringDoubleTalk,
            evaluator.Evaluate(noRenderDt, SpeakerEnrollmentCondition.DoubleTalk, 0, required).Reason);

        // 8. DoubleTalk with render active during speech (even with long non-render pre-wait and loud echo floor) -> SegmentAccepted
        var validDt = new SpeakerEnrollmentSegmentCollector.Capture(
            [cleanTone],
            required,
            required * 4,
            SpeechSamplesWithRender: required,
            NoiseFloorRms: 0.12,
            NonSpeechFrameCount: 20);
        Assert.Equal(SpeakerEnrollmentReasonCode.SegmentAccepted, evaluator.Evaluate(validDt, SpeakerEnrollmentCondition.DoubleTalk, 0, required).Reason);
    }

    [Fact]
    public async Task CaptureSession_TimeoutDistinguishesNoSpeechDetectedFromPartialSpeechTimeout()
    {
        const int sampleRate = 16000;
        using var audio = new FakeAudioDuplexService();
        using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, threshold: 0.65f);
        var options = new SpeakerEnrollmentOptions
        {
            SegmentDuration = TimeSpan.FromSeconds(1.0),
            SegmentTimeout = TimeSpan.FromMilliseconds(150),
        };
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frames = new IdentityCaptureFrameFactory(descriptor);
        var quality = new SpeakerEnrollmentQualityEvaluator(speaker, options);

        await using var session = new SpeakerEnrollmentCaptureSession(audio, vad, sampleRate, options, stimulus: null, frames, quality, NullLogger.Instance);
        session.AttachSubscriptions();
        await session.StartAudioAsync(CancellationToken.None);

        // Case 1: silence only -> NoSpeechDetected
        Task<SpeakerEnrollmentCaptureSession.SegmentEvaluation> silentTask = session.RecordSegmentAsync(
            SpeakerEnrollmentStage.CleanEnrollment,
            SpeakerEnrollmentCondition.Clean,
            0,
            5,
            1,
            sampleRate,
            null,
            CancellationToken.None);
        await WaitUntilAsync(() => vad.ResetCount >= 2);
        EmitPcmInBlocks(audio, new float[1600], sampleRate, 256, streamEpoch: 1, startSampleOffset: 0, renderAmplitude: 0f);
        SpeakerEnrollmentCaptureSession.SegmentEvaluation silentOutcome = await silentTask;
        Assert.Equal(SpeakerEnrollmentReasonCode.NoSpeechDetected, silentOutcome.Reason);

        // Case 2: partial speech (0.3s < 1.0s) -> SegmentTimeout
        int expectedReset = vad.ResetCount + 1;
        Task<SpeakerEnrollmentCaptureSession.SegmentEvaluation> partialTask = session.RecordSegmentAsync(
            SpeakerEnrollmentStage.CleanEnrollment,
            SpeakerEnrollmentCondition.Clean,
            0,
            5,
            2,
            sampleRate,
            null,
            CancellationToken.None);
        await WaitUntilAsync(() => vad.ResetCount >= expectedReset);
        EmitPcmInBlocks(audio, CreateSine(4800, sampleRate, 0.25f), sampleRate, 256, streamEpoch: 2, startSampleOffset: 0, renderAmplitude: 0f);
        SpeakerEnrollmentCaptureSession.SegmentEvaluation partialOutcome = await partialTask;
        Assert.Equal(SpeakerEnrollmentReasonCode.SegmentTimeout, partialOutcome.Reason);
        Assert.True(partialOutcome.Quality.Duration > TimeSpan.Zero);
    }

    [Fact]
    public async Task SegmentCollector_DoubleTalk_StartsFromRenderActive_ProtectsEarlySpeech_AndFailsOnMissingRender()
    {
        const int sampleRate = 16000;
        const int blockSamples = 256;
        var collector = new SpeakerEnrollmentSegmentCollector(sampleRate, TimeSpan.FromMilliseconds(150));
        using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frameFactory = new IdentityCaptureFrameFactory(descriptor);

        // Case 1: Render never starts within DoubleTalkRenderStartTimeout -> NoRenderDuringDoubleTalk.
        Task<SpeakerEnrollmentSegmentCollector.Capture> noRenderTask = collector.Begin(
            requiredSpeechSamples: sampleRate,
            requireRenderActive: true,
            renderStartTimeoutSamples: 2048,
            convergenceSamples: 4800,
            out long idNoRender);
        vad.ProbabilityUpdated += (_, e) => collector.OnProbability(idNoRender, e);
        float[] quiet = new float[4096];
        long seq = 1;
        for (int off = 0; off + blockSamples <= quiet.Length && !noRenderTask.IsCompleted; off += blockSamples)
        {
            var chunk = quiet.AsMemory(off, blockSamples);
            var duplex = new DuplexAudioFrame(seq++, off, sampleRate, 1, blockSamples, true, default, chunk, chunk, chunk, StreamEpoch: 1, StartSample: off);
            Assert.True(frameFactory.TryCreate(in duplex, out IdentityCaptureFrame identity));
            collector.TryAcceptIdentityFrame(idNoRender, in identity, renderActive: false, out _);
        }
        SpeakerEnrollmentSegmentCollector.Capture noRenderResult = await noRenderTask;
        Assert.Equal(SpeakerEnrollmentReasonCode.NoRenderDuringDoubleTalk, noRenderResult.FailureReason);

        // Case 2: 0.3s pre-render wait + render active + early user speech 100ms into 600ms convergence.
        vad.Reset();
        int preRender = 4800; // 0.3s
        int earlySilence = 1600; // 0.1s (< 0.6s convergence)
        int speechLen = sampleRate + 1600; // 1.1s
        float[] pcm = new float[preRender + earlySilence + speechLen];
        for (int i = 0; i < speechLen; i++)
            pcm[preRender + earlySilence + i] = 0.25f * MathF.Sin(2f * MathF.PI * 300f * i / sampleRate);

        Task<SpeakerEnrollmentSegmentCollector.Capture> earlyTask = collector.Begin(
            requiredSpeechSamples: sampleRate,
            requireRenderActive: true,
            renderStartTimeoutSamples: sampleRate * 2,
            convergenceSamples: 9600, // 600ms
            out long idEarly);
        vad.ProbabilityUpdated += (_, e) => collector.OnProbability(idEarly, e);

        seq = 1;
        for (int off = 0; off + blockSamples <= pcm.Length && !earlyTask.IsCompleted; off += blockSamples)
        {
            bool renderActive = off >= preRender;
            float[] renderBuf = renderActive ? CreateSine(blockSamples, sampleRate, 0.2f) : [];
            var chunk = pcm.AsMemory(off, blockSamples);
            var duplex = new DuplexAudioFrame(seq++, off, sampleRate, 1, blockSamples, true, renderBuf, chunk, chunk, chunk, StreamEpoch: 2, StartSample: off);
            Assert.True(frameFactory.TryCreate(in duplex, out IdentityCaptureFrame identity));
            Assert.True(collector.TryAcceptIdentityFrame(idEarly, in identity, renderActive, out _));
            CaptureRange sourceRange = identity.SourceRange;
            var segment = AudioSegment.From(in sourceRange);
            vad.FeedAudio(identity.Audio.Span, in segment);
        }

        SpeakerEnrollmentSegmentCollector.Capture captured = await earlyTask;
        Assert.True(captured.VadSpeechSamples >= sampleRate);
        Assert.Equal(captured.VadSpeechSamples, captured.SpeechSamplesWithRender);
        // Early user speech was NOT misclassified into non-speech echo floor.
        Assert.True(captured.NoiseFloorRms < 0.05);
    }

    [Fact]
    public void SpeakerDecisionPolicy_ConfirmSpeechRuns_UsesOnlineScoringAndDecision_WithZeroPrior()
    {
        const int sampleRate = 16000;
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4);
        var bank = new SpeakerPrototypeBank(
            FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]),
            [
                new SpeakerPrototype("p1", FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]), 0.96f),
                new SpeakerPrototype("p2", FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]), 0.96f),
            ]);
        var options = new VoiceAssistantSpeakerOptions
        {
            Thresholds = new(1.60f),
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
        };
        float[] speechRun = CreateSine(sampleRate * 2, sampleRate, 0.25f);

        speaker.SetCaptureEmbedding([0.99f, 0.08f, 0f, 0f]);
        SpeakerDecisionPolicy.ConfirmationEvaluation ownerResult = SpeakerOfflineEvaluator.ConfirmSpeechRuns(speaker, bank, [speechRun], options);
        Assert.True(ownerResult.Passed);
        Assert.True(ownerResult.Score > 2.0f);

        speaker.SetCaptureEmbedding([0f, 0f, 0f, 1f]);
        SpeakerDecisionPolicy.ConfirmationEvaluation impostorResult = SpeakerOfflineEvaluator.ConfirmSpeechRuns(speaker, bank, [speechRun], options);
        Assert.False(impostorResult.Passed);
        Assert.True(impostorResult.Score < 0f);

        // Fail-closed: missing cohort must throw immediately across ConfirmSpeechRuns and Coordinator construction.
        speaker.CohortPath = null;
        Assert.Throws<InvalidOperationException>(() => SpeakerDecisionPolicy.ValidateCohort(speaker, options));
        Assert.Throws<InvalidOperationException>(() => SpeakerOfflineEvaluator.ConfirmSpeechRuns(speaker, bank, [speechRun], options));
        using var audio = new FakeAudioDuplexService();
        using var vad = new FakeVadService();
        Assert.Throws<InvalidOperationException>(() => new SpeakerEnrollmentCoordinator(audio, vad, speaker, options));
    }

    [Fact]
    public void ConfirmSpeechRuns_PerPurposeThresholds_UsesSingleTalkAndBargeInRespectively()
    {
        // Arrange
        const int sampleRate = 16000;
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4);
        var bank = new SpeakerPrototypeBank(
            FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]),
            [
                new SpeakerPrototype("p1", FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]), 0.96f),
                new SpeakerPrototype("p2", FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]), 0.96f),
            ]);
        var options = new VoiceAssistantSpeakerOptions
        {
            Thresholds = new VoiceAssistantSpeakerThresholds(2.80f, 3.60f, 1.60f),
            MinSpeechDuration = TimeSpan.FromMilliseconds(400),
        };
        float[] speechRun = CreateSine(sampleRate * 2, sampleRate, 0.25f);
        speaker.SetCaptureEmbedding([0.99f, 0.08f, 0f, 0f]);

        // Act
        SpeakerDecisionPolicy.ConfirmationEvaluation cleanResult = SpeakerOfflineEvaluator.ConfirmSpeechRuns(
            speaker,
            bank,
            [speechRun],
            options,
            isDoubleTalkContext: false);
        SpeakerDecisionPolicy.ConfirmationEvaluation doubleTalkResult = SpeakerOfflineEvaluator.ConfirmSpeechRuns(
            speaker,
            bank,
            [speechRun],
            options,
            isDoubleTalkContext: true);

        // Assert
        Assert.Equal(1.60f, cleanResult.Threshold, precision: 5);
        Assert.Equal(3.60f, doubleTalkResult.Threshold, precision: 5);

        using var audio = new FakeAudioDuplexService();
        using var vad = new FakeVadService();
        var invalidOptions = new VoiceAssistantSpeakerOptions { Thresholds = new VoiceAssistantSpeakerThresholds(null, 25f, null) };
        Assert.Throws<ArgumentException>(() => new SpeakerEnrollmentCoordinator(audio, vad, speaker, invalidOptions));
    }

    [Fact]
    public async Task Coordinator_TargetedOutlierSupplement_PreservesGoodSegmentsAndCompletes5Plus2Plus1()
    {
        const int sampleRate = 16000;
        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-enroll-supp-{Guid.NewGuid():N}");
        var owner = new AssistantUserProfile("owner", "Owner");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
            using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, threshold: 0.65f);
            var stimulus = new FakeStimulusPlayer();
            var speakerOptions = new VoiceAssistantSpeakerOptions
            {
                RegistryDirectory = registryDir,
                Thresholds = new(1.60f),
                MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            };
            var enrollOptions = new SpeakerEnrollmentOptions
            {
                CleanSegmentCount = 5,
                WakeupPhraseSegmentCount = 3,
                WakeupPhraseDuration = TimeSpan.FromMilliseconds(550),
                DoubleTalkSegmentCount = 2,
                EnableDoubleTalkConfirmation = false,
                SegmentDuration = TimeSpan.FromSeconds(1.0),
                ConfirmationDuration = TimeSpan.FromSeconds(1.0),
                SegmentTimeout = TimeSpan.FromSeconds(5),
                DoubleTalkAecConvergenceDelay = TimeSpan.FromMilliseconds(50),
                MinCleanSegmentsRetained = 4,
                MinDoubleTalkSegmentsRetained = 2,
            };

            var coordinator = new SpeakerEnrollmentCoordinator(audio, vad, speaker, speakerOptions, enrollOptions, stimulus);
            int cleanRecorded = 0;
            int wakeupRecorded = 0;
            int dtRecorded = 0;
            int confirmRecorded = 0;
            long streamEpoch = 1;

            coordinator.ProgressChanged += (_, e) =>
            {
                if (e.Kind != SpeakerEnrollmentProgressKind.SegmentStarted)
                    return;

                bool isDt = e.Condition == SpeakerEnrollmentCondition.DoubleTalk;
                if (e.Stage == SpeakerEnrollmentStage.CleanEnrollment)
                {
                    cleanRecorded++;
                    // Inject 2 outliers at clean segments #2 and #4 so initial 5 segments yield 3 retained (< 4),
                    // forcing targeted replacement of ONLY the 2 outliers (total clean recordings = 7, NOT 10).
                    bool outlier = cleanRecorded is 2 or 4;
                    speaker.SetCaptureEmbedding(outlier ? [0f, 0f, 0f, 1f] : [0.99f, 0.05f * (cleanRecorded % 3 - 1), 0f, 0f]);
                }
                else if (e.Stage == SpeakerEnrollmentStage.WakeupPhraseEnrollment)
                {
                    wakeupRecorded++;
                    speaker.SetCaptureEmbedding([0.85f, 0.52f, 0.04f * (wakeupRecorded - 2), 0f]);
                }
                else if (e.Stage == SpeakerEnrollmentStage.DoubleTalkEnrollment)
                {
                    dtRecorded++;
                    speaker.SetCaptureEmbedding([0.97f, 0.12f * (dtRecorded == 1 ? 1 : -1), 0.08f, 0f]);
                }
                else
                {
                    confirmRecorded++;
                    speaker.SetCaptureEmbedding([0.99f, 0.03f, 0f, 0f]);
                }

                long epoch = Interlocked.Increment(ref streamEpoch);
                _ = Task.Run(async () =>
                {
                    await Task.Delay(15);
                    int len = e.Stage == SpeakerEnrollmentStage.WakeupPhraseEnrollment ? 11200 : sampleRate + 3200;
                    float[] speech = CreateSine(len, sampleRate, 0.25f);
                    EmitPcmInBlocks(audio, speech, sampleRate, 256, epoch, 0, renderAmplitude: isDt ? 0.20f : 0f);
                });
            };

            SpeakerEnrollmentResult result = await coordinator.EnrollAsync(owner);
            Assert.Equal("owner", result.UserId);
            Assert.Equal(7, cleanRecorded); // 5 initial - 2 outliers + 2 targeted supplements (3 good segments kept!)
            Assert.Equal(3, wakeupRecorded);
            Assert.Equal(2, dtRecorded);
            Assert.Equal(1, confirmRecorded);
            Assert.True(result.CleanSegmentsRetained >= 4);
            Assert.Equal(3, result.WakeupPhraseSegmentsRetained);
            Assert.True(result.WakeupPhrasePrototypeCount >= 2);
            Assert.Equal(2, result.DoubleTalkSegmentsRetained);
            Assert.Equal(2, stimulus.StartCount);
            Assert.True(stimulus.StopCount >= 2);
            Assert.True(coordinator.HasUsableProfile("owner", requireDoubleTalkBank: true));
            Assert.True(coordinator.HasAnyUsableProfile(requireDoubleTalkBank: true));
        }
        finally
        {
            if (Directory.Exists(registryDir))
                Directory.Delete(registryDir, recursive: true);
        }
    }

    [Fact]
    public async Task Coordinator_CancellationDuringDoubleTalk_StopsStimulusAndDetachesSubscriptions()
    {
        const int sampleRate = 16000;
        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-enroll-cancel-{Guid.NewGuid():N}");
        var owner = new AssistantUserProfile("owner", "Owner");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
            using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, threshold: 0.65f);
            var stimulus = new FakeStimulusPlayer();
            var speakerOptions = new VoiceAssistantSpeakerOptions { RegistryDirectory = registryDir };
            var enrollOptions = new SpeakerEnrollmentOptions
            {
                CleanSegmentCount = 2,
                MinCleanSegmentsRetained = 2,
                WakeupPhraseSegmentCount = 0,
                DoubleTalkSegmentCount = 2,
                MinDoubleTalkSegmentsRetained = 2,
                SegmentDuration = TimeSpan.FromSeconds(1.0),
                ConfirmationDuration = TimeSpan.FromSeconds(1.0),
                SegmentTimeout = TimeSpan.FromSeconds(5),
            };

            var coordinator = new SpeakerEnrollmentCoordinator(audio, vad, speaker, speakerOptions, enrollOptions, stimulus);
            using var cts = new CancellationTokenSource();
            long epoch = 0;
            coordinator.ProgressChanged += (_, e) =>
            {
                if (e.Kind != SpeakerEnrollmentProgressKind.SegmentStarted)
                    return;
                if (e.Stage == SpeakerEnrollmentStage.DoubleTalkEnrollment)
                {
                    _ = Task.Run(async () =>
                    {
                        await Task.Delay(25);
                        cts.Cancel();
                    });
                    return;
                }

                long nextEpoch = Interlocked.Increment(ref epoch);
                _ = Task.Run(async () =>
                {
                    await Task.Delay(10);
                    EmitPcmInBlocks(audio, CreateSine(sampleRate + 2400, sampleRate, 0.25f), sampleRate, 256, nextEpoch, 0, 0f);
                });
            };

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => coordinator.EnrollAsync(owner, cts.Token));
            Assert.False(audio.IsRecording);
            Assert.False(stimulus.IsPlaying);
            Assert.True(stimulus.StopCount >= 1);

            // Emitting frames after cancellation must not invoke VAD Predict or leak subscriptions.
            int resetsAfter = vad.ResetCount;
            EmitPcmInBlocks(audio, CreateSine(2048, sampleRate, 0.25f), sampleRate, 256, 99, 0, 0f);
            Assert.Equal(resetsAfter, vad.ResetCount);
        }
        finally
        {
            if (Directory.Exists(registryDir))
                Directory.Delete(registryDir, recursive: true);
        }
    }

    private sealed class FakeStimulusPlayer : ISpeakerEnrollmentStimulusPlayer
    {
        public int StartCount { get; private set; }
        public int StopCount { get; private set; }
        public bool IsPlaying { get; private set; }

        public Task StartAsync(CancellationToken cancellationToken)
        {
            StartCount++;
            IsPlaying = true;
            return Task.CompletedTask;
        }

        public Task StopAsync(CancellationToken cancellationToken)
        {
            StopCount++;
            IsPlaying = false;
            return Task.CompletedTask;
        }
    }

    [Fact]
    public async Task SpeakerProfileStore_PreservesUnknownHigherVersionBackup_AndEnforcesModelDigestAndConditioningIsolation()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4)
        {
            ModelId = "voicebox_stream_sv_fl12m_v1",
            ModelDigest = "78817ca21a9707ad886d50745162231027a09c997fbf2ecf741c5d8ff4db1bf8",
        };
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, true, "TestAec");
        float[] cleanCentroid = FakeSpeakerService.Normalize([0.80f, 0.60f, 0f, 0f]);
        float[] isolatedConditioning = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
        var cleanBank = new SpeakerPrototypeBank(
            cleanCentroid,
            [
                new SpeakerPrototype("clean-1", FakeSpeakerService.Normalize([0.85f, 0.52f, 0f, 0f]), 0.95f),
                new SpeakerPrototype("clean-2", FakeSpeakerService.Normalize([0.75f, 0.66f, 0f, 0f]), 0.95f),
            ]);
        var variant = new SpeakerProfileVariant(
            "variant-iso",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = cleanBank,
            },
            SpeakerProfileQuality.Empty,
            ConditioningEmbedding: isolatedConditioning);
        var profile = new SpeakerProfile(
            "owner",
            DateTimeOffset.UtcNow,
            SpeakerProfileStore.DescribeProvider(service),
            [variant]);

        string tempDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-spk-v4-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string profilePath = Path.Combine(tempDir, "owner-speaker.json");
        try
        {
            // Retired legacy profiles must fail closed.
            string legacyV3Path = Path.Combine(tempDir, "legacy-v3.json");
            await File.WriteAllTextAsync(legacyV3Path, "{\"formatVersion\":8,\"schema\":\"owner-speaker-profile-v4\",\"speakerId\":\"owner\"}");
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, legacyV3Path, expectedSpeakerId: "owner"));

            // Seed an unknown higher-version v5/format-10 file first.
            const string v5Content = "{\"formatVersion\":10,\"schema\":\"speaker-profile-v5\",\"speakerId\":\"owner\"}";
            await File.WriteAllTextAsync(profilePath, v5Content);
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, profilePath, expectedSpeakerId: "owner"));

            // Saving format-9 must preserve a .v10.bak copy of the unknown higher-version file before overwriting.
            await SpeakerProfileStore.SaveAsync(service, profilePath, profile, TimeProvider.System);
            string backupPath = $"{profilePath}.v10.bak";
            Assert.True(File.Exists(backupPath));
            Assert.Equal(v5Content, await File.ReadAllTextAsync(backupPath));

            // Reloading verifies real ModelDigest and isolated ConditioningEmbedding decoupled from CleanNearEnd.Centroid.
            SpeakerProfile loaded = SpeakerProfileStore.Load(service, profilePath, expectedSpeakerId: "owner");
            Assert.Equal(service.ModelDigest, loaded.Provider.ModelDigest);
            SpeakerProfileVariant loadedVariant = SpeakerProfileStore.RequireVariant(loaded, descriptor, [SpeakerPurposeBank.CleanNearEnd], profilePath);
            Assert.NotNull(loadedVariant.ConditioningEmbedding);
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(isolatedConditioning, loadedVariant.ConditioningEmbedding!) > 0.99999f);
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(cleanCentroid, loadedVariant.ConditioningEmbedding!) < 0.90f);

            // Model digest mismatch must fail closed.
            using var otherModel = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4)
            {
                ModelId = "voicebox_stream_sv_fl12m_v1",
                ModelDigest = "0000000000000000000000000000000000000000000000000000000000000000",
            };
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(otherModel, profilePath, expectedSpeakerId: "owner"));

            // Corrupted conditioningEmbedding must fail closed.
            string corruptedJson = (await File.ReadAllTextAsync(profilePath)).Replace(
                SpeakerProfileStore.EncodeEmbedding(isolatedConditioning),
                Convert.ToBase64String(new byte[4]),
                StringComparison.Ordinal);
            string corruptPath = Path.Combine(tempDir, "corrupt-cond.json");
            await File.WriteAllTextAsync(corruptPath, corruptedJson);
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, corruptPath, expectedSpeakerId: "owner"));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public async Task Coordinator_DefaultWakeupPhraseOptions_3x550ms_WorksWithCausalStreamingEncoderAndPreservesDtdIsolation()
    {
        const int sampleRate = 16000;
        var defaults = new SpeakerEnrollmentOptions();
        Assert.Equal(3, defaults.WakeupPhraseSegmentCount);
        Assert.Equal(TimeSpan.FromMilliseconds(550), defaults.WakeupPhraseDuration);

        string registryDir = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-enroll-wk550-{Guid.NewGuid():N}");
        var owner = new AssistantUserProfile("owner", "Owner");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
            using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, threshold: 0.65f);
            var speakerOptions = new VoiceAssistantSpeakerOptions
            {
                RegistryDirectory = registryDir,
                Thresholds = new(1.60f),
                MinSpeechDuration = TimeSpan.FromMilliseconds(400),
            };
            var enrollOptions = new SpeakerEnrollmentOptions
            {
                CleanSegmentCount = 2,
                MinCleanSegmentsRetained = 2,
                DoubleTalkSegmentCount = 0,
                SegmentDuration = TimeSpan.FromSeconds(1.0),
                ConfirmationDuration = TimeSpan.FromSeconds(1.0),
                SegmentTimeout = TimeSpan.FromSeconds(5),
            };

            var coordinator = new SpeakerEnrollmentCoordinator(audio, vad, speaker, speakerOptions, enrollOptions);
            int wakeupCount = 0;
            long streamEpoch = 1;
            float[] cleanEmb = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
            float[] wakeupEmb = FakeSpeakerService.Normalize([0.75f, 0.6614f, 0f, 0f]);

            coordinator.ProgressChanged += (_, e) =>
            {
                if (e.Kind != SpeakerEnrollmentProgressKind.SegmentStarted)
                    return;

                bool isWakeup = e.Stage == SpeakerEnrollmentStage.WakeupPhraseEnrollment;
                if (isWakeup)
                {
                    wakeupCount++;
                    speaker.SetCaptureEmbedding(wakeupEmb);
                }
                else
                {
                    speaker.SetCaptureEmbedding(cleanEmb);
                }

                long epoch = Interlocked.Increment(ref streamEpoch);
                _ = Task.Run(async () =>
                {
                    await Task.Delay(10);
                    // One ~0.70s wakeup call (11200 samples) naturally satisfies 0.55s (8800 >= 7920 WeSpeaker window).
                    int pcmLen = isWakeup ? 11200 : sampleRate + 2400;
                    EmitPcmInBlocks(audio, CreateSine(pcmLen, sampleRate, 0.25f), sampleRate, 256, epoch, 0, 0f);
                });
            };

            SpeakerEnrollmentResult result = await coordinator.EnrollAsync(owner);
            Assert.Equal("owner", result.UserId);
            Assert.Equal(3, wakeupCount);
            Assert.Equal(3, result.WakeupPhraseSegmentsRetained);
            Assert.True(result.WakeupPhrasePrototypeCount >= 2);
            Assert.Equal(speakerOptions.Thresholds, result.Thresholds);

            string profilePath = SpeakerRegistryStore.ResolveUserProfilePath(registryDir, "owner");
            SpeakerProfile loaded = SpeakerProfileStore.Load(speaker, profilePath, expectedSpeakerId: "owner");
            SpeakerProfileVariant variant = loaded.Variants[0];
            Assert.True(variant.TryGetBank(SpeakerPurposeBank.WakeupPhrase, out SpeakerPrototypeBank? wakeupBank));
            Assert.True(wakeupBank!.IsUsable);
            Assert.NotNull(variant.ConditioningEmbedding);
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(cleanEmb, variant.ConditioningEmbedding!) > 0.99999f);
        }
        finally
        {
            if (Directory.Exists(registryDir))
                Directory.Delete(registryDir, recursive: true);
        }
    }

    private static float[] CreateSine(int length, int sampleRate, float amplitude)
    {
        var audio = new float[length];
        for (int i = 0; i < length; i++)
            audio[i] = amplitude * MathF.Sin(2f * MathF.PI * 300f * i / sampleRate);
        return audio;
    }

    private static void EmitPcmInBlocks(
        FakeAudioDuplexService audio,
        float[] pcm,
        int sampleRate,
        int blockSamples,
        long streamEpoch,
        long startSampleOffset,
        float renderAmplitude)
    {
        float[] render = renderAmplitude > 0f ? CreateSine(blockSamples, sampleRate, renderAmplitude) : [];
        long seq = 1;
        for (int offset = 0; offset + blockSamples <= pcm.Length; offset += blockSamples)
        {
            ReadOnlyMemory<float> chunk = pcm.AsMemory(offset, blockSamples);
            var duplex = new DuplexAudioFrame(
                seq++,
                offset,
                (uint)sampleRate,
                1,
                (uint)blockSamples,
                true,
                render,
                chunk,
                chunk,
                chunk,
                StreamEpoch: streamEpoch,
                StartSample: startSampleOffset + offset);
            audio.EmitDuplexFrame(in duplex);
        }
    }

    private static async Task WaitUntilAsync(Func<bool> predicate, int timeoutMs = 2000)
    {
        long startedAt = Stopwatch.GetTimestamp();
        TimeSpan timeout = TimeSpan.FromMilliseconds(timeoutMs);
        while (!predicate())
        {
            if (Stopwatch.GetElapsedTime(startedAt) >= timeout)
                throw new TimeoutException("Timed out waiting for test condition.");
            await Task.Delay(5);
        }
    }

    /// <summary>
    /// Simulates FireRed VAD's 400-sample analysis window / 160-sample frame shift / 1-based FrameIndex
    /// OnProbability emission without carrying PCM payloads.
    /// </summary>
    private sealed class FireRedFrameProbabilityVad : IVoiceActivityDetectionService
    {
        private readonly int _sampleRate;
        private readonly int _frameLength;
        private readonly int _frameShift;
        private readonly float _energyThreshold;
        private readonly List<float> _remainder = [];
        private long _streamEpoch;
        private long _originSample;
        private long _expectedNextSample;
        private bool _hasTimeline;
        private long _frameIndex;
        private int _resetCount;

        public FireRedFrameProbabilityVad(int sampleRate, int frameLengthSamples, int frameShiftSamples, float energyThreshold)
        {
            _sampleRate = sampleRate;
            _frameLength = frameLengthSamples;
            _frameShift = frameShiftSamples;
            _energyThreshold = energyThreshold;
        }

        public int ResetCount => Volatile.Read(ref _resetCount);

        public event EventHandler<VadSpeechEventArgs>? SpeechEnded { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? SpeechStarted { add { } remove { } }
        public event EventHandler<VadSpeechEventArgs>? Speaking { add { } remove { } }
        public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated;

        public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
        {
            if (samples.IsEmpty)
                return;

            if (!_hasTimeline)
            {
                _hasTimeline = true;
                _streamEpoch = segment.StreamEpoch;
                _originSample = segment.StartSample;
                _expectedNextSample = segment.EndSampleExclusive;
            }
            else
            {
                if (segment.StreamEpoch != _streamEpoch || segment.StartSample != _expectedNextSample)
                {
                    throw new InvalidOperationException(
                        $"Non-contiguous FeedAudio segment {segment}; expected epoch={_streamEpoch}, start={_expectedNextSample}.");
                }
                _expectedNextSample = segment.EndSampleExclusive;
            }

            for (int i = 0; i < samples.Length; i++)
                _remainder.Add(samples[i]);

            int consumed = 0;
            while (_remainder.Count - consumed >= _frameLength)
            {
                double energy = 0;
                for (int i = 0; i < _frameLength; i++)
                {
                    float s = _remainder[consumed + i];
                    energy += (double)s * s;
                }
                float rms = (float)Math.Sqrt(energy / _frameLength);
                bool isSpeech = rms >= _energyThreshold;
                long idx = ++_frameIndex;
                TimeSpan frameDuration = TimeSpan.FromSeconds(_frameShift / (double)_sampleRate);
                TimeSpan timestamp = TimeSpan.FromSeconds((idx - 1) * _frameShift / (double)_sampleRate);
                long frameStart = _originSample + (idx - 1) * _frameShift;
                var frameSegment = new AudioSegment(_streamEpoch, frameStart, frameStart + _frameShift);
                ProbabilityUpdated?.Invoke(
                    this,
                    new VadProbabilityEventArgs(isSpeech ? 0.95f : 0.05f, isSpeech ? 0.95f : 0.05f, isSpeech, idx, timestamp, frameDuration, frameSegment));
                consumed += _frameShift;
            }

            if (consumed > 0)
                _remainder.RemoveRange(0, consumed);
        }

        public void Reset()
        {
            _remainder.Clear();
            _hasTimeline = false;
            _streamEpoch = 0;
            _originSample = 0;
            _expectedNextSample = 0;
            _frameIndex = 0;
            Interlocked.Increment(ref _resetCount);
        }

        public void Dispose() { }
    }
}
