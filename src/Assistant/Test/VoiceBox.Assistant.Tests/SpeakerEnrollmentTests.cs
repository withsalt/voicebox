using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Policies;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.SpeakerEnrollment;
using VoiceBox.Assistant.Tests.Fakes;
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

        SpeakerEnrollmentSegmentEmbedding[] segments =
        [
            new(SpeakerEnrollmentCondition.Clean, 0, FakeSpeakerService.Normalize([1.00f, 0.00f, 0.00f, 0.00f]), [], quality),
            new(SpeakerEnrollmentCondition.Clean, 1, FakeSpeakerService.Normalize([0.98f, 0.20f, 0.00f, 0.00f]), [], quality),
            new(SpeakerEnrollmentCondition.Clean, 2, FakeSpeakerService.Normalize([0.98f, -0.20f, 0.00f, 0.00f]), [], quality),
            new(SpeakerEnrollmentCondition.Clean, 3, FakeSpeakerService.Normalize([0.99f, 0.05f, 0.12f, 0.00f]), [], quality),
            new(SpeakerEnrollmentCondition.Clean, 4, FakeSpeakerService.Normalize([0.00f, 0.00f, 0.00f, 1.00f]), [], quality),
        ];

        SpeakerBankBuildResult? result = builder.TryBuildBank(segments, minRetained: 3);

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
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, true, "TestAec");
        var cleanBank = new SpeakerPrototypeBank(
            FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]),
            [
                new SpeakerPrototype("clean-1", FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]), 0.95f),
                new SpeakerPrototype("clean-2", FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]), 0.95f),
            ]);
        var variant = new OwnerSpeakerProfileVariant(
            "variant-1",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = cleanBank,
            },
            OwnerSpeakerProfileQuality.Empty);
        var profile = new OwnerSpeakerProfile(
            OwnerSpeakerProfile.OwnerSpeakerId,
            DateTimeOffset.UtcNow,
            SpeakerProfileStore.DescribeProvider(service),
            [variant]);

        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-test-{Guid.NewGuid():N}");
        string profilePath = Path.Combine(tempDir, "owner-profile.json");
        try
        {
            await SpeakerProfileStore.SaveAsync(service, profilePath, profile);
            OwnerSpeakerProfile loaded = SpeakerProfileStore.Load(service, profilePath);

            OwnerSpeakerProfileVariant matched = SpeakerProfileStore.RequireVariant(loaded, descriptor, [SpeakerPurposeBank.CleanNearEnd], profilePath);
            Assert.Equal(variant.VariantId, matched.VariantId);

            // Missing DoubleTalk bank fails closed.
            Assert.Throws<InvalidOperationException>(() =>
                SpeakerProfileStore.RequireVariant(loaded, descriptor, [SpeakerPurposeBank.DoubleTalkNearEnd], profilePath));

            // Different frontend fingerprint fails closed.
            SpeakerCaptureDescriptor wrongDescriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, true, true, "OtherAec");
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
    public void SpeakerEnrollmentCheckpoint_ResetDoubleTalkForRebuild_ResetsDoubleTalkOnly()
    {
        var checkpoint = new SpeakerEnrollmentCheckpoint
        {
            CleanConfirmationPassed = true,
            CleanConfirmationScore = 0.86,
            DoubleTalkConfirmationPassed = true,
            DoubleTalkConfirmationScore = 0.74,
        };
        SpeakerEnrollmentSegmentQuality quality = SpeakerEnrollmentSegmentQuality.Empty;
        checkpoint.Clean.Add(new SpeakerEnrollmentSegmentEmbedding(SpeakerEnrollmentCondition.Clean, 0, [1f, 0f, 0f, 0f], [], quality));
        checkpoint.DoubleTalk.Add(new SpeakerEnrollmentSegmentEmbedding(SpeakerEnrollmentCondition.DoubleTalk, 0, [1f, 0f, 0f, 0f], [], quality));

        checkpoint.ResetDoubleTalkForRebuild();

        Assert.Empty(checkpoint.DoubleTalk);
        Assert.False(checkpoint.DoubleTalkConfirmationPassed);
        Assert.Equal(0, checkpoint.DoubleTalkConfirmationScore);
        Assert.Single(checkpoint.Clean);
        Assert.True(checkpoint.CleanConfirmationPassed);
        Assert.Equal(0.86, checkpoint.CleanConfirmationScore);
    }

    [Fact]
    public async Task SpeakerProfileStore_Decode_ThrowsInvalidDataException_OnJsonNullEntries_AndHasUsableProfileFailsClosed()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        var options = new SpeakerEnrollmentOptions();
        var assembler = new SpeakerEnrollmentProfileAssembler(service, descriptor, options, new SpeakerProfileBuilder(service, options), 0.65f, NullLogger.Instance);

        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-null-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string nullVariantPath = Path.Combine(tempDir, "null-variant.json");
        string nullBankPath = Path.Combine(tempDir, "null-bank.json");
        try
        {
            string providerJson =
                $"{{\"serviceId\":\"FakeSpeakerService\",\"serviceType\":\"{service.GetType().FullName}\",\"sampleRate\":16000,\"embeddingSize\":4,\"windowSamples\":4000,\"hopSamples\":2000}}";
            await File.WriteAllTextAsync(nullVariantPath, $"{{\"formatVersion\":6,\"schema\":\"owner-speaker-profile-v2\",\"speakerId\":\"owner\",\"provider\":{providerJson},\"variants\":[null]}}");
            await File.WriteAllTextAsync(nullBankPath, $"{{\"formatVersion\":6,\"schema\":\"owner-speaker-profile-v2\",\"speakerId\":\"owner\",\"provider\":{providerJson},\"variants\":[{{\"variantId\":\"v1\",\"frontendFingerprint\":\"fp\",\"tapId\":\"t\",\"banks\":{{\"cleanNearEnd\":null}}}}]}}");

            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, nullVariantPath));
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, nullBankPath));
            Assert.False(assembler.HasUsableProfile(nullVariantPath, requireDoubleTalkBank: false));
            Assert.False(assembler.HasUsableProfile(nullBankPath, requireDoubleTalkBank: false));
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
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        var options = new SpeakerEnrollmentOptions();
        var builder = new SpeakerProfileBuilder(service, options);
        var assembler = new SpeakerEnrollmentProfileAssembler(service, descriptor, options, builder, 0.65f, NullLogger.Instance);

        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-overflow-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        try
        {
            (string FileName, int EmbeddingSize, string CentroidBase64)[] cases =
            [
                ("overflow-4b.json", 0x40000001, "AAAAAA=="),
                ("overflow-0b.json", 0x40000000, ""),
                ("negative.json", -1, ""),
                ("zero.json", 0, ""),
            ];

            foreach ((string fileName, int embeddingSize, string centroid) in cases)
            {
                string path = Path.Combine(tempDir, fileName);
                string providerJson = $"{{\"serviceId\":\"FakeSpeakerService\",\"serviceType\":\"{service.GetType().FullName}\","
                    + $"\"sampleRate\":16000,\"embeddingSize\":{embeddingSize},\"windowSamples\":4000,\"hopSamples\":2000}}";
                string docJson = $"{{\"formatVersion\":6,\"schema\":\"owner-speaker-profile-v2\",\"speakerId\":\"owner\",\"provider\":{providerJson},"
                    + $"\"variants\":[{{\"variantId\":\"v1\",\"frontendFingerprint\":\"fp\",\"tapId\":\"t\","
                    + $"\"banks\":{{\"cleanNearEnd\":{{\"centroid\":\"{centroid}\",\"prototypes\":[]}}}}}}]}}";
                await File.WriteAllTextAsync(path, docJson);

                Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, path));
                Assert.False(assembler.HasUsableProfile(path, requireDoubleTalkBank: false));
            }
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public void SpeakerEnrollmentProfileAssembler_EvaluateMultiPrototypeWindow_AppliesConsensusRule()
    {
        using var service = new FakeSpeakerService(embeddingSize: 4);
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        var options = new SpeakerEnrollmentOptions();
        var assembler = new SpeakerEnrollmentProfileAssembler(service, descriptor, options, new SpeakerProfileBuilder(service, options), 1.60f, NullLogger.Instance);

        var bank = new SpeakerPrototypeBank(
            FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]),
            [
                new SpeakerPrototype("p1", FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]), 0.98f),
                new SpeakerPrototype("p2", FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]), 0.98f),
            ]);

        Assert.True(assembler.EvaluateMultiPrototypeWindow(bank, FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]), 1.60f, out float ownerScore));
        Assert.True(ownerScore > 2.0f);

        Assert.False(assembler.EvaluateMultiPrototypeWindow(bank, FakeSpeakerService.Normalize([0f, 0f, 0f, 1f]), 1.60f, out float impostorScore));
        Assert.True(impostorScore < 0f);
    }

    [Fact]
    public async Task SpeakerEnrollmentProfileAssembler_SaveProfileAsync_PreservesOtherVariantsAndUpdatesMatchingVariantInPlace()
    {
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
        SpeakerCaptureDescriptor descriptorA = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, true, "FrontendA");
        SpeakerCaptureDescriptor descriptorB = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, true, true, "FrontendB");

        var options = new SpeakerEnrollmentOptions
        {
            MinPrototypesPerBank = 2,
            MaxPrototypesPerBank = 4,
        };
        var builder = new SpeakerProfileBuilder(service, options);
        var quality = new SpeakerEnrollmentSegmentQuality(TimeSpan.FromSeconds(2), 0.2, 0.6, 0, 0, 0.9, 0, 3, 0.95);

        SpeakerBankBuildResult BuildClean(float[] e0, float[] e1, float[] e2)
        {
            SpeakerEnrollmentSegmentEmbedding[] segments =
            [
                new(SpeakerEnrollmentCondition.Clean, 0, FakeSpeakerService.Normalize(e0), [], quality),
                new(SpeakerEnrollmentCondition.Clean, 1, FakeSpeakerService.Normalize(e1), [], quality),
                new(SpeakerEnrollmentCondition.Clean, 2, FakeSpeakerService.Normalize(e2), [], quality),
            ];
            return builder.TryBuildBank(segments, minRetained: 2) ?? throw new InvalidOperationException("Failed to build test bank.");
        }

        SpeakerBankBuildResult bankA1 = BuildClean([1.00f, 0.00f, 0.00f, 0.00f], [0.99f, 0.14f, 0.00f, 0.00f], [0.99f, -0.14f, 0.00f, 0.00f]);
        SpeakerBankBuildResult bankB = BuildClean([0.00f, 1.00f, 0.00f, 0.00f], [0.14f, 0.99f, 0.00f, 0.00f], [-0.14f, 0.99f, 0.00f, 0.00f]);
        SpeakerBankBuildResult bankBDt = BuildClean([0.00f, 0.98f, 0.20f, 0.00f], [0.12f, 0.98f, 0.16f, 0.00f], [-0.12f, 0.98f, 0.16f, 0.00f]);
        SpeakerBankBuildResult bankA2 = BuildClean([0.00f, 0.00f, 1.00f, 0.00f], [0.00f, 0.14f, 0.99f, 0.00f], [0.00f, -0.14f, 0.99f, 0.00f]);

        var assemblerA = new SpeakerEnrollmentProfileAssembler(service, descriptorA, options, builder, 0.65f, NullLogger.Instance);
        var assemblerB = new SpeakerEnrollmentProfileAssembler(service, descriptorB, options, builder, 0.65f, NullLogger.Instance);

        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-variants-{Guid.NewGuid():N}");
        string profilePath = Path.Combine(tempDir, "owner-profile.json");
        try
        {
            // Step 1: Enroll FrontendA.
            SpeakerEnrollmentResult resA1 = await assemblerA.SaveProfileAsync(profilePath, bankA1, null, 0.90, 0, 0, CancellationToken.None);

            // Step 2: Enroll FrontendB to the SAME profile path — must preserve FrontendA.
            SpeakerEnrollmentResult resB = await assemblerB.SaveProfileAsync(profilePath, bankB, bankBDt, 0.88, 0.82, 0, CancellationToken.None);

            OwnerSpeakerProfile afterTwo = SpeakerProfileStore.Load(service, profilePath);
            Assert.Equal(2, afterTwo.Variants.Count);
            OwnerSpeakerProfileVariant loadedA1 = SpeakerProfileStore.RequireVariant(afterTwo, descriptorA, [SpeakerPurposeBank.CleanNearEnd], profilePath);
            OwnerSpeakerProfileVariant loadedB1 = SpeakerProfileStore.RequireVariant(
                afterTwo,
                descriptorB,
                [SpeakerPurposeBank.CleanNearEnd, SpeakerPurposeBank.DoubleTalkNearEnd],
                profilePath);
            Assert.Equal(resA1.VariantId, loadedA1.VariantId);
            Assert.Equal(resB.VariantId, loadedB1.VariantId);

            // Step 3: Re-enroll FrontendA — must update FrontendA in-place and leave FrontendB untouched.
            SpeakerEnrollmentResult resA2 = await assemblerA.SaveProfileAsync(profilePath, bankA2, null, 0.92, 0, 0, CancellationToken.None);
            Assert.NotEqual(resA1.VariantId, resA2.VariantId);

            OwnerSpeakerProfile afterReenroll = SpeakerProfileStore.Load(service, profilePath);
            Assert.Equal(2, afterReenroll.Variants.Count);
            OwnerSpeakerProfileVariant loadedA2 = SpeakerProfileStore.RequireVariant(afterReenroll, descriptorA, [SpeakerPurposeBank.CleanNearEnd], profilePath);
            OwnerSpeakerProfileVariant loadedB2 = SpeakerProfileStore.RequireVariant(
                afterReenroll,
                descriptorB,
                [SpeakerPurposeBank.CleanNearEnd, SpeakerPurposeBank.DoubleTalkNearEnd],
                profilePath);
            Assert.Equal(resA2.VariantId, loadedA2.VariantId);
            Assert.Equal(resB.VariantId, loadedB2.VariantId);
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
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
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, windowSamples: 7920, hopSamples: 3200, threshold: 0.65f);
        var options = new SpeakerEnrollmentOptions
        {
            SegmentSpeech = TimeSpan.FromSeconds(2.5),
            SegmentTimeout = TimeSpan.FromSeconds(10),
        };
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frames = new SpeakerCaptureFrameFactory(descriptor);
        var quality = new SpeakerEnrollmentQualityEvaluator(speaker, options);

        await using var session = new SpeakerEnrollmentCaptureSession(audio, vad, sampleRate, options, stimulus: null, frames, quality, NullLogger.Instance);
        session.AttachSubscriptions();
        await session.StartAudioAsync(CancellationToken.None);

        float[] pcm = new float[preSilenceSamples + requiredSamples + 1600];
        for (int i = 0; i < requiredSamples + 800; i++)
            pcm[preSilenceSamples + i] = 0.25f * MathF.Sin(2f * MathF.PI * 300f * i / sampleRate);

        Task<SpeakerEnrollmentSegmentEvaluation> recordTask = session.RecordSegmentAsync(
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

        SpeakerEnrollmentSegmentEvaluation evaluation = await recordTask;
        Assert.Equal(SpeakerEnrollmentReasonCode.SegmentAccepted, evaluation.Reason);
        Assert.True(evaluation.Accepted);
        Assert.NotNull(evaluation.Embedding);
        Assert.True(evaluation.Quality.SpeechRatio >= 0.95);
        Assert.True(evaluation.Quality.EmbeddingWindowCount >= 10);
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
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frameFactory = new SpeakerCaptureFrameFactory(descriptor);

        Task<SpeakerEnrollmentSegmentCapture> task = collector.Begin(requiredSamples, out long attemptId);
        vad.OnProbability += (_, e) => collector.OnProbability(attemptId, e);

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
            Assert.True(frameFactory.TryCreate(in duplex, out SpeakerCaptureFrame identity));
            Assert.True(collector.TryAcceptIdentityFrame(attemptId, in identity, renderActive: false, out _));
            vad.Predict(identity.Audio.Span);
        }

        Assert.True(task.IsCompletedSuccessfully);
        SpeakerEnrollmentSegmentCapture capture = await task;
        Assert.Equal(2, capture.SpeechRuns.Count);
        Assert.True(capture.SpeechRuns[0].Length >= sampleRate);
        Assert.True(capture.SpeechRuns[1].Length >= sampleRate);

        // Verify zero silence-gap samples leaked into runs and windows never span across runs.
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, windowSamples: 7920, hopSamples: 3200, threshold: 0.65f);
        var evaluator = new SpeakerEnrollmentQualityEvaluator(speaker, new SpeakerEnrollmentOptions());
        List<float[]> windows = evaluator.ExtractWindowEmbeddings(capture.SpeechRuns, allowShortRunFallback: false, out int eligibleCount);
        int expectedRun1Windows = (capture.SpeechRuns[0].Length - 7920) / 3200 + 1;
        int expectedRun2Windows = (capture.SpeechRuns[1].Length - 7920) / 3200 + 1;
        Assert.Equal(expectedRun1Windows + expectedRun2Windows, eligibleCount);
        Assert.Equal(eligibleCount, windows.Count);
    }

    [Fact]
    public async Task SegmentCollector_TimelineGap_FailsWithTimelineGapAndIgnoresStaleProbabilities()
    {
        const int sampleRate = 16000;
        var collector = new SpeakerEnrollmentSegmentCollector(sampleRate, TimeSpan.FromMilliseconds(150));
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frameFactory = new SpeakerCaptureFrameFactory(descriptor);

        Task<SpeakerEnrollmentSegmentCapture> attempt1 = collector.Begin(1600, out long id1);
        float[] tone = Enumerable.Range(0, 256).Select(i => 0.2f * MathF.Sin(2f * MathF.PI * 300f * i / sampleRate)).ToArray();

        var frame1 = new DuplexAudioFrame(1, 0, sampleRate, 1, 256, true, default, tone, tone, tone, StreamEpoch: 1, StartSample: 0);
        Assert.True(frameFactory.TryCreate(in frame1, out SpeakerCaptureFrame idFrame1));
        Assert.True(collector.TryAcceptIdentityFrame(id1, in idFrame1, renderActive: false, out bool gap1));
        Assert.False(gap1);

        // Non-contiguous jump triggers TimelineGap and resets alignment state.
        var gapped = new DuplexAudioFrame(2, 1, sampleRate, 1, 256, true, default, tone, tone, tone, StreamEpoch: 1, StartSample: 1024);
        Assert.True(frameFactory.TryCreate(in gapped, out SpeakerCaptureFrame idGapped));
        Assert.False(collector.TryAcceptIdentityFrame(id1, in idGapped, renderActive: false, out bool gap2));
        Assert.True(gap2);

        SpeakerEnrollmentSegmentException ex = await Assert.ThrowsAsync<SpeakerEnrollmentSegmentException>(() => attempt1);
        Assert.Equal(SpeakerEnrollmentReasonCode.TimelineGap, ex.Reason);
        Assert.Equal(0, collector.ActiveAttemptId);

        // Start a fresh attempt and fire a stale probability tagged with id1: must be ignored.
        Task<SpeakerEnrollmentSegmentCapture> attempt2 = collector.Begin(320, out long id2);
        Assert.NotEqual(id1, id2);
        var frame2 = new DuplexAudioFrame(3, 2, sampleRate, 1, 256, true, default, tone, tone, tone, StreamEpoch: 2, StartSample: 0);
        Assert.True(frameFactory.TryCreate(in frame2, out SpeakerCaptureFrame idFrame2));
        Assert.True(collector.TryAcceptIdentityFrame(id2, in idFrame2, renderActive: false, out _));

        collector.OnProbability(id1, new VadProbabilityEventArgs(0.95f, 0.95f, true, 1, TimeSpan.Zero, TimeSpan.FromMilliseconds(10)));
        Assert.False(attempt2.IsCompleted);
        SpeakerEnrollmentSegmentCapture? partial = collector.End();
        Assert.NotNull(partial);
        Assert.Equal(0, partial!.VadSpeechSamples);
    }

    [Fact]
    public void QualityEvaluator_ClassifiesDistinctSignalFailures_AndDoubleTalkRenderOverlapExcludesWait()
    {
        const int sampleRate = 16000;
        int required = sampleRate;
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
        var options = new SpeakerEnrollmentOptions
        {
            MinimumRms = 0.01f,
            MaxClippingRatio = 0.002,
            MaxDcOffset = 0.02,
            MinCleanSnrDb = 6.0,
            MinNoiseFloorFrames = 10,
            MinRenderActiveRatio = 0.7,
        };
        var evaluator = new SpeakerEnrollmentQualityEvaluator(speaker, options);

        float[] cleanTone = CreateSine(required, sampleRate, amplitude: 0.20f);

        // 1. NoSpeechDetected
        var noSpeech = new SpeakerEnrollmentSegmentCapture([], 0, sampleRate, 0, 0, 20);
        Assert.Equal(SpeakerEnrollmentReasonCode.NoSpeechDetected, evaluator.Evaluate(noSpeech, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 2. Non-finite sample -> InvalidEmbedding
        float[] nanAudio = (float[])cleanTone.Clone();
        nanAudio[123] = float.NaN;
        var nanCapture = new SpeakerEnrollmentSegmentCapture([nanAudio], required, required, 0, 0, 0);
        Assert.Equal(SpeakerEnrollmentReasonCode.InvalidEmbedding, evaluator.Evaluate(nanCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 3. Clipping
        float[] clippedAudio = Enumerable.Repeat(1.0f, required).ToArray();
        var clippedCapture = new SpeakerEnrollmentSegmentCapture([clippedAudio], required, required, 0, 0, 0);
        Assert.Equal(SpeakerEnrollmentReasonCode.Clipping, evaluator.Evaluate(clippedCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 4. DcOffset
        float[] dcAudio = cleanTone.Select(v => v + 0.10f).ToArray();
        var dcCapture = new SpeakerEnrollmentSegmentCapture([dcAudio], required, required, 0, 0, 0);
        Assert.Equal(SpeakerEnrollmentReasonCode.DcOffset, evaluator.Evaluate(dcCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 5. LowEnergy
        float[] quietAudio = CreateSine(required, sampleRate, amplitude: 0.002f);
        var quietCapture = new SpeakerEnrollmentSegmentCapture([quietAudio], required, required, 0, 0, 0);
        Assert.Equal(SpeakerEnrollmentReasonCode.LowEnergy, evaluator.Evaluate(quietCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 6. TooNoisy (clean SNR < 6 dB with >= 10 noise floor frames)
        var noisyCapture = new SpeakerEnrollmentSegmentCapture([cleanTone], required, required * 2, 0, NoiseFloorRms: 0.12, NonSpeechFrameCount: 20);
        Assert.Equal(SpeakerEnrollmentReasonCode.TooNoisy, evaluator.Evaluate(noisyCapture, SpeakerEnrollmentCondition.Clean, 0, required).Reason);

        // 7. DoubleTalk without render overlap -> NoRenderDuringDoubleTalk
        var noRenderDt = new SpeakerEnrollmentSegmentCapture([cleanTone], required, required * 3, SpeechSamplesWithRender: required / 4, NoiseFloorRms: 0.12, NonSpeechFrameCount: 20);
        Assert.Equal(SpeakerEnrollmentReasonCode.NoRenderDuringDoubleTalk, evaluator.Evaluate(noRenderDt, SpeakerEnrollmentCondition.DoubleTalk, 0, required).Reason);

        // 8. DoubleTalk with render active during speech (even with long non-render pre-wait and loud echo floor) -> SegmentAccepted
        var validDt = new SpeakerEnrollmentSegmentCapture([cleanTone], required, required * 4, SpeechSamplesWithRender: required, NoiseFloorRms: 0.12, NonSpeechFrameCount: 20);
        Assert.Equal(SpeakerEnrollmentReasonCode.SegmentAccepted, evaluator.Evaluate(validDt, SpeakerEnrollmentCondition.DoubleTalk, 0, required).Reason);
    }

    [Fact]
    public async Task CaptureSession_TimeoutDistinguishesNoSpeechDetectedFromPartialSpeechTimeout()
    {
        const int sampleRate = 16000;
        using var audio = new FakeAudioDuplexService();
        using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
        var options = new SpeakerEnrollmentOptions
        {
            SegmentSpeech = TimeSpan.FromSeconds(1.0),
            SegmentTimeout = TimeSpan.FromMilliseconds(150),
        };
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frames = new SpeakerCaptureFrameFactory(descriptor);
        var quality = new SpeakerEnrollmentQualityEvaluator(speaker, options);

        await using var session = new SpeakerEnrollmentCaptureSession(audio, vad, sampleRate, options, stimulus: null, frames, quality, NullLogger.Instance);
        session.AttachSubscriptions();
        await session.StartAudioAsync(CancellationToken.None);

        // Case 1: silence only -> NoSpeechDetected
        Task<SpeakerEnrollmentSegmentEvaluation> silentTask = session.RecordSegmentAsync(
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
        SpeakerEnrollmentSegmentEvaluation silentOutcome = await silentTask;
        Assert.Equal(SpeakerEnrollmentReasonCode.NoSpeechDetected, silentOutcome.Reason);

        // Case 2: partial speech (0.3s < 1.0s) -> SegmentTimeout
        int expectedReset = vad.ResetCount + 1;
        Task<SpeakerEnrollmentSegmentEvaluation> partialTask = session.RecordSegmentAsync(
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
        SpeakerEnrollmentSegmentEvaluation partialOutcome = await partialTask;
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
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(sampleRate, 1, SampleFormat.Float32, false, true, "TestAec");
        var frameFactory = new SpeakerCaptureFrameFactory(descriptor);

        // Case 1: Render never starts within DoubleTalkRenderStartTimeout -> NoRenderDuringDoubleTalk.
        Task<SpeakerEnrollmentSegmentCapture> noRenderTask = collector.Begin(
            requiredSpeechSamples: sampleRate,
            requireRenderActive: true,
            renderStartTimeoutSamples: 2048,
            convergenceSamples: 4800,
            out long idNoRender);
        vad.OnProbability += (_, e) => collector.OnProbability(idNoRender, e);
        float[] quiet = new float[4096];
        long seq = 1;
        for (int off = 0; off + blockSamples <= quiet.Length && !noRenderTask.IsCompleted; off += blockSamples)
        {
            var chunk = quiet.AsMemory(off, blockSamples);
            var duplex = new DuplexAudioFrame(seq++, off, sampleRate, 1, blockSamples, true, default, chunk, chunk, chunk, StreamEpoch: 1, StartSample: off);
            Assert.True(frameFactory.TryCreate(in duplex, out SpeakerCaptureFrame identity));
            collector.TryAcceptIdentityFrame(idNoRender, in identity, renderActive: false, out _);
        }
        SpeakerEnrollmentSegmentException noRenderEx = await Assert.ThrowsAsync<SpeakerEnrollmentSegmentException>(() => noRenderTask);
        Assert.Equal(SpeakerEnrollmentReasonCode.NoRenderDuringDoubleTalk, noRenderEx.Reason);

        // Case 2: 0.3s pre-render wait + render active + early user speech 100ms into 600ms convergence.
        vad.Reset();
        int preRender = 4800; // 0.3s
        int earlySilence = 1600; // 0.1s (< 0.6s convergence)
        int speechLen = sampleRate + 1600; // 1.1s
        float[] pcm = new float[preRender + earlySilence + speechLen];
        for (int i = 0; i < speechLen; i++)
            pcm[preRender + earlySilence + i] = 0.25f * MathF.Sin(2f * MathF.PI * 300f * i / sampleRate);

        Task<SpeakerEnrollmentSegmentCapture> earlyTask = collector.Begin(
            requiredSpeechSamples: sampleRate,
            requireRenderActive: true,
            renderStartTimeoutSamples: sampleRate * 2,
            convergenceSamples: 9600, // 600ms
            out long idEarly);
        vad.OnProbability += (_, e) => collector.OnProbability(idEarly, e);

        seq = 1;
        for (int off = 0; off + blockSamples <= pcm.Length && !earlyTask.IsCompleted; off += blockSamples)
        {
            bool renderActive = off >= preRender;
            float[] renderBuf = renderActive ? CreateSine(blockSamples, sampleRate, 0.2f) : [];
            var chunk = pcm.AsMemory(off, blockSamples);
            var duplex = new DuplexAudioFrame(seq++, off, sampleRate, 1, blockSamples, true, renderBuf, chunk, chunk, chunk, StreamEpoch: 2, StartSample: off);
            Assert.True(frameFactory.TryCreate(in duplex, out SpeakerCaptureFrame identity));
            Assert.True(collector.TryAcceptIdentityFrame(idEarly, in identity, renderActive, out _));
            vad.Predict(identity.Audio.Span);
        }

        SpeakerEnrollmentSegmentCapture captured = await earlyTask;
        Assert.True(captured.VadSpeechSamples >= sampleRate);
        Assert.Equal(captured.VadSpeechSamples, captured.SpeechSamplesWithRender);
        // Early user speech was NOT misclassified into non-speech echo floor.
        Assert.True(captured.NoiseFloorRms < 0.05);
    }

    [Fact]
    public void SpeakerConfirmationEvaluator_UsesOnlineScoringAndDecision_WithZeroPrior()
    {
        const int sampleRate = 16000;
        using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000);
        var bank = new SpeakerPrototypeBank(
            FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]),
            [
                new SpeakerPrototype("p1", FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]), 0.96f),
                new SpeakerPrototype("p2", FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]), 0.96f),
            ]);
        var options = new VoiceAssistantSpeakerOptions
        {
            Threshold = 1.60f,
            Confirmation =
            {
                Enable = true,
                WindowCount = 3,
                RequiredMatches = 2,
                MinimumSpeechMs = 220,
            },
        };
        float[] speechRun = CreateSine(sampleRate * 2, sampleRate, 0.25f);

        speaker.SetCaptureEmbedding([0.99f, 0.08f, 0f, 0f]);
        SpeakerConfirmationEvaluation ownerResult = SpeakerConfirmationEvaluator.Evaluate(speaker, bank, [speechRun], options);
        Assert.True(ownerResult.Passed);
        Assert.True(ownerResult.Score > 2.0f);

        speaker.SetCaptureEmbedding([0f, 0f, 0f, 1f]);
        SpeakerConfirmationEvaluation impostorResult = SpeakerConfirmationEvaluator.Evaluate(speaker, bank, [speechRun], options);
        Assert.False(impostorResult.Passed);
        Assert.True(impostorResult.Score < 0f);

        // Non-unit vectors passed to public EvaluateWindow / EvaluateEmbeddings normalize safely and match unit vectors.
        float[] unitOwner = FakeSpeakerService.Normalize([0.99f, 0.08f, 0f, 0f]);
        float[] scaledOwner = unitOwner.Select(static v => v * 5.0f).ToArray();
        Assert.True(SpeakerConfirmationEvaluator.EvaluateWindow(speaker, bank, unitOwner, options, out float unitWinScore));
        Assert.True(SpeakerConfirmationEvaluator.EvaluateWindow(speaker, bank, scaledOwner, options, out float scaledWinScore));
        Assert.Equal(unitWinScore, scaledWinScore, precision: 4);

        SpeakerConfirmationEvaluation embUnit = SpeakerConfirmationEvaluator.EvaluateEmbeddings(speaker, bank, [unitOwner, unitOwner], options);
        SpeakerConfirmationEvaluation embScaled = SpeakerConfirmationEvaluator.EvaluateEmbeddings(speaker, bank, [scaledOwner, scaledOwner], options);
        Assert.True(embUnit.Passed && embScaled.Passed);
        Assert.Equal(embUnit.Score, embScaled.Score, precision: 4);

        // Fail-closed: missing cohort must throw immediately across Evaluator and Coordinator construction.
        speaker.CohortPath = null;
        Assert.Throws<InvalidOperationException>(() => SpeakerConfirmationEvaluator.ValidateCohort(speaker, options));
        Assert.Throws<InvalidOperationException>(() => SpeakerConfirmationEvaluator.Evaluate(speaker, bank, [speechRun], options));
        Assert.Throws<InvalidOperationException>(() => SpeakerConfirmationEvaluator.EvaluateEmbeddings(speaker, bank, [unitOwner], options));
        using var audio = new FakeAudioDuplexService();
        using var vad = new FakeVadService();
        Assert.Throws<InvalidOperationException>(() => new SpeakerEnrollmentCoordinator(audio, vad, speaker, options));
    }

    [Fact]
    public async Task Coordinator_TargetedOutlierSupplement_PreservesGoodSegmentsAndCompletes5Plus2Plus1()
    {
        const int sampleRate = 16000;
        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-enroll-supp-{Guid.NewGuid():N}");
        string profilePath = Path.Combine(tempDir, "owner-profile.json");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
            using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
            var stimulus = new FakeStimulusPlayer();
            var speakerOptions = new VoiceAssistantSpeakerOptions
            {
                ProfilePath = profilePath,
                Threshold = 1.60f,
                Confirmation =
                {
                    Enable = true,
                    WindowCount = 3,
                    RequiredMatches = 2,
                    MinimumSpeechMs = 220,
                },
            };
            var enrollOptions = new SpeakerEnrollmentOptions
            {
                CleanSegmentCount = 5,
                WakeupPhraseSegmentCount = 3,
                WakeupPhraseSpeech = TimeSpan.FromMilliseconds(550),
                DoubleTalkSegmentCount = 2,
                ConfirmDoubleTalkBank = false,
                SegmentSpeech = TimeSpan.FromSeconds(1.0),
                ConfirmationSpeech = TimeSpan.FromSeconds(1.0),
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

            SpeakerEnrollmentResult result = await coordinator.EnrollAsync();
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
            Assert.True(coordinator.HasUsableProfile(requireDoubleTalkBank: true));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public async Task Coordinator_CancellationDuringDoubleTalk_StopsStimulusAndDetachesSubscriptions()
    {
        const int sampleRate = 16000;
        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-enroll-cancel-{Guid.NewGuid():N}");
        string profilePath = Path.Combine(tempDir, "owner-profile.json");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
            using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
            var stimulus = new FakeStimulusPlayer();
            var speakerOptions = new VoiceAssistantSpeakerOptions { ProfilePath = profilePath };
            var enrollOptions = new SpeakerEnrollmentOptions
            {
                CleanSegmentCount = 2,
                MinCleanSegmentsRetained = 2,
                WakeupPhraseSegmentCount = 0,
                DoubleTalkSegmentCount = 2,
                MinDoubleTalkSegmentsRetained = 2,
                SegmentSpeech = TimeSpan.FromSeconds(1.0),
                ConfirmationSpeech = TimeSpan.FromSeconds(1.0),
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

            await Assert.ThrowsAnyAsync<OperationCanceledException>(() => coordinator.EnrollAsync(cts.Token));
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
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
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
        using var service = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 7920, hopSamples: 3200)
        {
            ModelId = "wespeaker_cnceleb_resnet34",
            ModelDigest = "78817ca21a9707ad886d50745162231027a09c997fbf2ecf741c5d8ff4db1bf8",
        };
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, true, "TestAec");
        float[] cleanCentroid = FakeSpeakerService.Normalize([0.80f, 0.60f, 0f, 0f]);
        float[] isolatedConditioning = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
        var cleanBank = new SpeakerPrototypeBank(
            cleanCentroid,
            [
                new SpeakerPrototype("clean-1", FakeSpeakerService.Normalize([0.85f, 0.52f, 0f, 0f]), 0.95f),
                new SpeakerPrototype("clean-2", FakeSpeakerService.Normalize([0.75f, 0.66f, 0f, 0f]), 0.95f),
            ]);
        var variant = new OwnerSpeakerProfileVariant(
            "variant-iso",
            descriptor.FrontendFingerprint,
            descriptor.TapId,
            DateTimeOffset.UtcNow,
            new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = cleanBank,
            },
            OwnerSpeakerProfileQuality.Empty,
            ConditioningEmbedding: isolatedConditioning);
        var profile = new OwnerSpeakerProfile(
            OwnerSpeakerProfile.OwnerSpeakerId,
            DateTimeOffset.UtcNow,
            SpeakerProfileStore.DescribeProvider(service),
            [variant]);

        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-spk-v3-{Guid.NewGuid():N}");
        Directory.CreateDirectory(tempDir);
        string profilePath = Path.Combine(tempDir, "owner-speaker.json");
        try
        {
            // Seed an unknown higher-version v4/format-8 file first (like local historical artifact).
            const string v4Content = "{\"formatVersion\":8,\"schema\":\"owner-speaker-profile-v4\",\"speakerId\":\"owner\"}";
            await File.WriteAllTextAsync(profilePath, v4Content);
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, profilePath));

            // Saving v3 must preserve a .v8.bak copy of the unknown higher-version file before overwriting.
            await SpeakerProfileStore.SaveAsync(service, profilePath, profile);
            string backupPath = $"{profilePath}.v8.bak";
            Assert.True(File.Exists(backupPath));
            Assert.Equal(v4Content, await File.ReadAllTextAsync(backupPath));

            // Reloading verifies real ModelDigest and isolated ConditioningEmbedding decoupled from CleanNearEnd.Centroid.
            OwnerSpeakerProfile loaded = SpeakerProfileStore.Load(service, profilePath);
            Assert.Equal(service.ModelDigest, loaded.Provider.ModelDigest);
            OwnerSpeakerProfileVariant loadedVariant = SpeakerProfileStore.RequireVariant(loaded, descriptor, [SpeakerPurposeBank.CleanNearEnd], profilePath);
            Assert.NotNull(loadedVariant.ConditioningEmbedding);
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(isolatedConditioning, loadedVariant.ConditioningEmbedding!) > 0.99999f);
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(cleanCentroid, loadedVariant.ConditioningEmbedding!) < 0.90f);

            // Model digest mismatch must fail closed.
            using var otherModel = new FakeSpeakerService(sampleRate: 16000, embeddingSize: 4, windowSamples: 7920, hopSamples: 3200)
            {
                ModelId = "wespeaker_cnceleb_resnet34",
                ModelDigest = "0000000000000000000000000000000000000000000000000000000000000000",
            };
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(otherModel, profilePath));

            // Corrupted conditioningEmbedding must fail closed.
            string corruptedJson = (await File.ReadAllTextAsync(profilePath)).Replace(
                SpeakerProfileStore.EncodeEmbedding(isolatedConditioning),
                Convert.ToBase64String(new byte[4]),
                StringComparison.Ordinal);
            string corruptPath = Path.Combine(tempDir, "corrupt-cond.json");
            await File.WriteAllTextAsync(corruptPath, corruptedJson);
            Assert.Throws<InvalidDataException>(() => SpeakerProfileStore.Load(service, corruptPath));
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public async Task Coordinator_OptInWakeupPhraseAndAdaptiveCleanSupplement_KeepDtdConditioningIsolated()
    {
        const int sampleRate = 16000;
        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-enroll-ab-{Guid.NewGuid():N}");
        string profilePath = Path.Combine(tempDir, "owner-ab.json");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
            using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, windowSamples: 4000, hopSamples: 2000, threshold: 0.65f);
            var speakerOptions = new VoiceAssistantSpeakerOptions
            {
                ProfilePath = profilePath,
                Threshold = 1.60f,
                Confirmation =
                {
                    Enable = true,
                    WindowCount = 3,
                    RequiredMatches = 2,
                    MinimumSpeechMs = 220,
                },
            };
            var enrollOptions = new SpeakerEnrollmentOptions
            {
                CleanSegmentCount = 5,
                DoubleTalkSegmentCount = 0,
                WakeupPhraseSegmentCount = 2,
                WakeupPhraseSpeech = TimeSpan.FromSeconds(0.8),
                EnableAdaptiveCleanSupplement = true,
                AdaptiveCleanInitialSegments = 3,
                SegmentSpeech = TimeSpan.FromSeconds(1.0),
                ConfirmationSpeech = TimeSpan.FromSeconds(1.0),
                SegmentTimeout = TimeSpan.FromSeconds(5),
            };

            var coordinator = new SpeakerEnrollmentCoordinator(audio, vad, speaker, speakerOptions, enrollOptions);
            int cleanCount = 0;
            int wakeupCount = 0;
            long streamEpoch = 1;
            float[] cleanEmb = FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]);
            float[] wakeupEmb = FakeSpeakerService.Normalize([0.70f, 0.714f, 0f, 0f]);

            coordinator.ProgressChanged += (_, e) =>
            {
                if (e.Kind != SpeakerEnrollmentProgressKind.SegmentStarted)
                    return;

                if (e.Stage == SpeakerEnrollmentStage.CleanEnrollment)
                {
                    cleanCount++;
                    speaker.SetCaptureEmbedding(cleanEmb);
                }
                else if (e.Stage == SpeakerEnrollmentStage.WakeupPhraseEnrollment)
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
                    EmitPcmInBlocks(audio, CreateSine(sampleRate + 2400, sampleRate, 0.25f), sampleRate, 256, epoch, 0, 0f);
                });
            };

            SpeakerEnrollmentResult result = await coordinator.EnrollAsync();
            Assert.Equal(3, cleanCount);
            Assert.Equal(2, wakeupCount);
            Assert.Equal(3, result.CleanSegmentsRetained);

            OwnerSpeakerProfile loaded = SpeakerProfileStore.Load(speaker, profilePath);
            OwnerSpeakerProfileVariant variant = loaded.Variants[0];
            Assert.True(variant.TryGetBank(SpeakerPurposeBank.WakeupPhrase, out SpeakerPrototypeBank? wakeupBank));
            Assert.True(wakeupBank!.IsUsable);
            Assert.NotNull(variant.ConditioningEmbedding);
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(cleanEmb, variant.ConditioningEmbedding!) > 0.99999f);
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
        }
    }

    [Fact]
    public async Task Coordinator_DefaultWakeupPhraseOptions_3x550ms_WorksWithWeSpeaker7920WindowAndPreservesDtdIsolation()
    {
        const int sampleRate = 16000;
        var defaults = new SpeakerEnrollmentOptions();
        Assert.Equal(3, defaults.WakeupPhraseSegmentCount);
        Assert.Equal(TimeSpan.FromMilliseconds(550), defaults.WakeupPhraseSpeech);

        string tempDir = Path.Combine(Path.GetTempPath(), $"vbx-enroll-wk550-{Guid.NewGuid():N}");
        string profilePath = Path.Combine(tempDir, "owner-wk.json");
        try
        {
            using var audio = new FakeAudioDuplexService();
            using var vad = new FireRedFrameProbabilityVad(sampleRate, frameLengthSamples: 400, frameShiftSamples: 160, energyThreshold: 0.02f);
            // Exact WeSpeaker geometry: 7920-sample (495ms) window, 3200-sample (200ms) hop.
            using var speaker = new FakeSpeakerService(sampleRate: sampleRate, embeddingSize: 4, windowSamples: 7920, hopSamples: 3200, threshold: 0.65f);
            var speakerOptions = new VoiceAssistantSpeakerOptions
            {
                ProfilePath = profilePath,
                Threshold = 1.60f,
                Confirmation =
                {
                    Enable = true,
                    WindowCount = 3,
                    RequiredMatches = 2,
                    MinimumSpeechMs = 220,
                },
            };
            var enrollOptions = new SpeakerEnrollmentOptions
            {
                CleanSegmentCount = 2,
                MinCleanSegmentsRetained = 2,
                DoubleTalkSegmentCount = 0,
                SegmentSpeech = TimeSpan.FromSeconds(1.0),
                ConfirmationSpeech = TimeSpan.FromSeconds(1.0),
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

            SpeakerEnrollmentResult result = await coordinator.EnrollAsync();
            Assert.Equal(3, wakeupCount);
            Assert.Equal(3, result.WakeupPhraseSegmentsRetained);
            Assert.True(result.WakeupPhrasePrototypeCount >= 2);

            OwnerSpeakerProfile loaded = SpeakerProfileStore.Load(speaker, profilePath);
            OwnerSpeakerProfileVariant variant = loaded.Variants[0];
            Assert.True(variant.TryGetBank(SpeakerPurposeBank.WakeupPhrase, out SpeakerPrototypeBank? wakeupBank));
            Assert.True(wakeupBank!.IsUsable);
            Assert.NotNull(variant.ConditioningEmbedding);
            Assert.True(SpeakerEmbeddingMath.CosineSimilarity(cleanEmb, variant.ConditioningEmbedding!) > 0.99999f);
        }
        finally
        {
            if (Directory.Exists(tempDir))
                Directory.Delete(tempDir, recursive: true);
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
        DateTime deadline = DateTime.UtcNow.AddMilliseconds(timeoutMs);
        while (!predicate())
        {
            if (DateTime.UtcNow >= deadline)
                throw new TimeoutException("Timed out waiting for test condition.");
            await Task.Delay(5);
        }
    }

    /// <summary>
    /// Simulates FireRed VAD's 400-sample analysis window / 160-sample frame shift / 1-based FrameIndex
    /// OnProbability emission without carrying PCM payloads.
    /// </summary>
    private sealed class FireRedFrameProbabilityVad : IVoiceActivityDetectService
    {
        private readonly int _sampleRate;
        private readonly int _frameLength;
        private readonly int _frameShift;
        private readonly float _energyThreshold;
        private readonly List<float> _remainder = [];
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

        public event EventHandler<VADEventArgs>? OnSpeechEnded { add { } remove { } }
        public event EventHandler<EventArgs>? OnSpeechStarted { add { } remove { } }
        public event EventHandler<VADEventArgs>? OnSpeaking { add { } remove { } }
        public event EventHandler<VadProbabilityEventArgs>? OnProbability;

        public void Predict(ReadOnlySpan<float> audioData)
        {
            for (int i = 0; i < audioData.Length; i++)
                _remainder.Add(audioData[i]);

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
                OnProbability?.Invoke(this, new VadProbabilityEventArgs(isSpeech ? 0.95f : 0.05f, isSpeech ? 0.95f : 0.05f, isSpeech, idx, timestamp, frameDuration));
                consumed += _frameShift;
            }

            if (consumed > 0)
                _remainder.RemoveRange(0, consumed);
        }

        public void Reset()
        {
            _remainder.Clear();
            _frameIndex = 0;
            Interlocked.Increment(ref _resetCount);
        }

        public void Dispose() { }
    }
}
