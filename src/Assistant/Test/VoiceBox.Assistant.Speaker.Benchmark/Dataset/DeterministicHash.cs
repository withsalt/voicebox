using System.Buffers.Binary;
using System.Security.Cryptography;
using System.Text;
using VoiceBox.Assistant.Speaker.Benchmark.Audio;
using VoiceBox.Assistant.Speaker.Benchmark.Models;

namespace VoiceBox.Assistant.Speaker.Benchmark.Dataset;

internal static class DeterministicHash
{
    public static double StableUnitFloat(string key)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(key));
        ulong value = BinaryPrimitives.ReadUInt64BigEndian(hash.AsSpan(0, 8));
        return value / (double)ulong.MaxValue;
    }

    public static int StableBucket(string key, int modulo)
    {
        if (modulo <= 0)
            throw new ArgumentOutOfRangeException(nameof(modulo));
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes(key));
        ulong value = BinaryPrimitives.ReadUInt64BigEndian(hash.AsSpan(0, 8));
        return (int)(value % (ulong)modulo);
    }

    public static int StableSeed(int baseSeed, string key)
    {
        byte[] hash = SHA256.HashData(Encoding.UTF8.GetBytes($"{baseSeed}:{key}"));
        return BinaryPrimitives.ReadInt32LittleEndian(hash.AsSpan(0, 4)) & 0x7FFFFFFF;
    }

    public static List<T> StableShuffle<T>(IEnumerable<T> items, int seed)
    {
        var list = items.ToList();
        var rng = new Random(seed);
        for (int i = list.Count - 1; i > 0; i--)
        {
            int j = rng.Next(i + 1);
            (list[i], list[j]) = (list[j], list[i]);
        }
        return list;
    }

    public static string ComputeFileSha256(string path)
    {
        using var stream = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        return Convert.ToHexString(SHA256.HashData(stream)).ToLowerInvariant();
    }

    public static string ComputePcm16Sha256(string wavPath)
    {
        WaveAudioData audio = WaveAudioCodec.LoadMono(wavPath, SpeakerBenchmarkOptions.TargetSampleRate);
        float[] samples = audio.Samples;
        var bytes = new byte[samples.Length * sizeof(short)];
        for (int i = 0; i < samples.Length; i++)
        {
            short pcm = (short)Math.Clamp(Math.Round(samples[i] * 32767.0), short.MinValue, short.MaxValue);
            BinaryPrimitives.WriteInt16LittleEndian(bytes.AsSpan(i * sizeof(short), sizeof(short)), pcm);
        }
        return Convert.ToHexString(SHA256.HashData(bytes)).ToLowerInvariant();
    }

    public static string ComputeTextSha256(string text)
        => Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(text))).ToLowerInvariant();
}
