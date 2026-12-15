using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.Speaker.Profiles;
using VoiceBox.Assistant.SpeakerEnrollment;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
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
        using var service = new FakeSpeakerService(embeddingSize: 4, threshold: 0.65f);
        SpeakerCaptureDescriptor descriptor = SpeakerCaptureDescriptor.Create(16000, 1, SampleFormat.Float32, false, false, null);
        var options = new SpeakerEnrollmentOptions();
        var assembler = new SpeakerEnrollmentProfileAssembler(service, descriptor, options, new SpeakerProfileBuilder(service, options), 0.65f, NullLogger.Instance);

        var bank = new SpeakerPrototypeBank(
            FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]),
            [
                new SpeakerPrototype("p1", FakeSpeakerService.Normalize([0.99f, 0.14f, 0f, 0f]), 0.98f),
                new SpeakerPrototype("p2", FakeSpeakerService.Normalize([0.99f, -0.14f, 0f, 0f]), 0.98f),
            ]);

        Assert.True(assembler.EvaluateMultiPrototypeWindow(bank, FakeSpeakerService.Normalize([1f, 0f, 0f, 0f]), 0.65f, out float ownerScore));
        Assert.True(ownerScore > 0.95f);

        Assert.False(assembler.EvaluateMultiPrototypeWindow(bank, FakeSpeakerService.Normalize([0f, 0f, 0f, 1f]), 0.65f, out float impostorScore));
        Assert.True(impostorScore < 0.1f);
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
}
