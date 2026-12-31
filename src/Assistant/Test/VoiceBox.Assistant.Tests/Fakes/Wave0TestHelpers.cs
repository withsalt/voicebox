using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.Speaker.Models;
using VoiceBox.Assistant.Capabilities.Speaker.Profiles;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Tests.Fakes;

internal static class Wave0TestHelpers
{
    public const int SampleRate = 16000;

    public static float[] CreateSpeechWave(int length, float amplitude = 0.25f)
    {
        var buffer = new float[length];
        for (int i = 0; i < length; i++)
            buffer[i] = amplitude * MathF.Sin(i * 0.08f);
        return buffer;
    }

    public static void EmitVadUtterance(FakeVadService vad, float[] samples)
    {
        vad.EmitSpeechStarted();
        vad.EmitSpeaking(samples);
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(samples.Length * 1000.0 / SampleRate));
    }

    public static void EmitDuplexUtterance(ControllableDuplexService duplex, FakeVadService vad, float[] samples)
    {
        AudioSegment seg = duplex.EmitIdentityAndProcessed(samples);
        vad.EmitSpeechStarted(seg);
        vad.EmitSpeaking(seg, seg);
        vad.EmitSpeechEnded(TimeSpan.FromMilliseconds(samples.Length * 1000.0 / SampleRate));
    }

    public static async Task<T> PumpUntilAsync<T>(Task<T> target, Action pumpFrame, TimeSpan timeout, int maxFrames = 120)
    {
        DateTime deadline = DateTime.UtcNow + timeout;
        int frames = 0;
        while (!target.IsCompleted && DateTime.UtcNow < deadline && frames < maxFrames)
        {
            pumpFrame();
            frames++;
            await Task.WhenAny(target, Task.Delay(15)).ConfigureAwait(false);
        }

        TimeSpan remaining = deadline - DateTime.UtcNow;
        if (remaining <= TimeSpan.Zero)
            remaining = TimeSpan.FromMilliseconds(1);
        return await target.WaitAsync(remaining).ConfigureAwait(false);
    }

    public static async Task WaitUntilAsync(Func<bool> condition, TimeSpan timeout)
    {
        DateTime deadline = DateTime.UtcNow + timeout;
        while (!condition())
        {
            if (DateTime.UtcNow >= deadline)
                throw new TimeoutException("Condition was not satisfied within timeout.");
            await Task.Delay(10).ConfigureAwait(false);
        }
    }

    public static async Task SeedUsersAsync(
        string registryDir,
        ISpeakerService speaker,
        IAudioDuplexService duplex,
        IReadOnlyList<(AssistantUserProfile Profile, float[] Embedding)> users,
        TimeProvider? timeProvider = null)
    {
        TimeProvider effectiveTime = timeProvider ?? TimeProvider.System;
        IdentityCaptureDescriptor descriptor = IdentityCaptureDescriptorFactory.FromDuplexService(duplex, acousticDiagnostics: null);
        DateTimeOffset now = effectiveTime.GetUtcNow();
        foreach ((AssistantUserProfile profile, float[] embedding) in users)
        {
            float[] p1 = FakeSpeakerService.Normalize([embedding[0] + 0.04f, embedding[1] + 0.02f, embedding[2], embedding[3]]);
            float[] p2 = FakeSpeakerService.Normalize([embedding[0] + 0.04f, embedding[1] - 0.02f, embedding[2], embedding[3]]);
            var bank = new SpeakerPrototypeBank(embedding, [new SpeakerPrototype("p1", p1, 0.98f), new SpeakerPrototype("p2", p2, 0.98f)]);
            var banks = new Dictionary<SpeakerPurposeBank, SpeakerPrototypeBank>
            {
                [SpeakerPurposeBank.CleanNearEnd] = bank,
                [SpeakerPurposeBank.DoubleTalkNearEnd] = bank,
                [SpeakerPurposeBank.WakeupPhrase] = bank,
            };
            var variant = new SpeakerProfileVariant(
                $"v-{profile.UserId}",
                descriptor.FrontendFingerprint,
                descriptor.TapId,
                now,
                banks,
                SpeakerProfileQuality.Empty,
                ConditioningEmbedding: embedding);
            var stored = new SpeakerProfile(profile.UserId, now, SpeakerProfileStore.DescribeProvider(speaker), [variant]);
            await SpeakerRegistryStore.UpsertUserAsync(registryDir, speaker, profile, stored, effectiveTime).ConfigureAwait(false);
        }
    }

    public static string CreateTempDirectory(string prefix)
    {
        string path = Path.Combine(AppContext.BaseDirectory, "tmp-tests", $"vbx-{prefix}-{Guid.NewGuid():N}");
        Directory.CreateDirectory(path);
        return path;
    }

    public static void DeleteDirectorySafe(string path)
    {
        try
        {
            if (Directory.Exists(path))
                Directory.Delete(path, recursive: true);
        }
        catch (Exception ex)
        {
            System.Diagnostics.Debug.WriteLine($"Failed to clean temp directory '{path}': {ex.Message}");
        }
    }
}
