using System.Buffers.Binary;
using System.Diagnostics;
using System.Globalization;
using System.Runtime.InteropServices;
using System.Text;
using VoiceBox.Audio.Common.AudioReader;
using VoiceBox.Audio.Common.Resampling;

namespace VoiceBox.Assistant.Speaker.Benchmark.Audio;

internal static class WaveAudioCodec
{
    public static WaveAudioData LoadMono(string path, int targetSampleRate, int channelIndex = -1)
    {
        using var reader = new WaveStreamReader(path);
        int sourceRate = checked((int)reader.FormatChunk.SampleRate);
        int channels = reader.FormatChunk.NumChannels;
        if (sourceRate <= 0)
            throw new InvalidDataException($"Invalid sample rate in '{path}'.");
        if (channels <= 0)
            throw new InvalidDataException($"Invalid channel count in '{path}'.");

        int bytesPerSample = reader.FormatChunk.BitsPerSample / 8;
        if (bytesPerSample <= 0)
            throw new InvalidDataException($"Invalid bits per sample in '{path}'.");

        long interleavedCountLong = reader.RemainingBytes / bytesPerSample;
        if (interleavedCountLong > int.MaxValue)
            throw new InvalidDataException($"WAVE file is too large: '{path}'.");

        var interleaved = new float[(int)interleavedCountLong];
        int total = 0;
        while (total < interleaved.Length)
        {
            int read = reader.ReadSamples(interleaved.AsSpan(total));
            if (read == 0)
                break;
            total += read;
        }
        if (total != interleaved.Length)
            Array.Resize(ref interleaved, total);

        float[] mono = channels == 1
            ? interleaved
            : (channelIndex >= 0 && channelIndex < channels ? ExtractChannel(interleaved, channels, channelIndex) : Downmix(interleaved, channels));
        if (sourceRate == targetSampleRate)
            return new WaveAudioData(mono, sourceRate, sourceRate, Resampled: false);

        using var resampler = new StreamingSpeexResampler(sourceRate, targetSampleRate, quality: 10);
        float[] main = [];
        int mainCount = resampler.Process(mono, ref main);
        float[] tail = [];
        int tailCount = resampler.Flush(ref tail);
        var output = new float[mainCount + tailCount];
        main.AsSpan(0, mainCount).CopyTo(output);
        tail.AsSpan(0, tailCount).CopyTo(output.AsSpan(mainCount));
        return new WaveAudioData(output, targetSampleRate, sourceRate, Resampled: true);
    }

    public static WaveAudioData LoadMonoSlice(string path, double startSeconds, double endSeconds, int targetSampleRate, int channelIndex = 0)
    {
        using var reader = new WaveStreamReader(path);
        int sourceRate = checked((int)reader.FormatChunk.SampleRate);
        int channels = reader.FormatChunk.NumChannels;
        int bytesPerSample = reader.FormatChunk.BitsPerSample / 8;
        int frameBytes = checked(channels * bytesPerSample);
        long totalFrames = reader.RemainingBytes / frameBytes;

        long startFrame = Math.Clamp((long)Math.Round(Math.Max(0, startSeconds) * sourceRate), 0, totalFrames);
        long endFrame = endSeconds > startSeconds ? Math.Clamp((long)Math.Round(endSeconds * sourceRate), startFrame, totalFrames) : totalFrames;
        long frameCount = endFrame - startFrame;
        if (frameCount <= 0)
            return new WaveAudioData([], targetSampleRate, sourceRate, Resampled: false);

        // Stream directly to target frame offset via FileStream + Wave format parsing for large multi-channel meeting files.
        float[] mono = ReadWaveSliceMono(path, startFrame, checked((int)frameCount), channels, reader.FormatChunk.BitsPerSample, (int)reader.FormatChunk.AudioFormat, channelIndex);
        if (sourceRate == targetSampleRate)
            return new WaveAudioData(mono, sourceRate, sourceRate, Resampled: false);

        using var resampler = new StreamingSpeexResampler(sourceRate, targetSampleRate, quality: 10);
        float[] main = [];
        int mainCount = resampler.Process(mono, ref main);
        float[] tail = [];
        int tailCount = resampler.Flush(ref tail);
        var output = new float[mainCount + tailCount];
        main.AsSpan(0, mainCount).CopyTo(output);
        tail.AsSpan(0, tailCount).CopyTo(output.AsSpan(mainCount));
        return new WaveAudioData(output, targetSampleRate, sourceRate, Resampled: true);
    }

    public static void WritePcm16Mono(string path, ReadOnlySpan<float> samples, int sampleRate)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(path));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        int dataBytes = checked(samples.Length * sizeof(short));
        using var stream = new FileStream(path, FileMode.Create, FileAccess.Write, FileShare.None, bufferSize: 16384);
        Span<byte> header = stackalloc byte[44];
        Encoding.ASCII.GetBytes("RIFF", header.Slice(0, 4));
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(4, 4), 36 + dataBytes);
        Encoding.ASCII.GetBytes("WAVE", header.Slice(8, 4));
        Encoding.ASCII.GetBytes("fmt ", header.Slice(12, 4));
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(16, 4), 16);
        BinaryPrimitives.WriteInt16LittleEndian(header.Slice(20, 2), 1); // PCM
        BinaryPrimitives.WriteInt16LittleEndian(header.Slice(22, 2), 1); // Mono
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(24, 4), sampleRate);
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(28, 4), sampleRate * 2);
        BinaryPrimitives.WriteInt16LittleEndian(header.Slice(32, 2), 2);
        BinaryPrimitives.WriteInt16LittleEndian(header.Slice(34, 2), 16);
        Encoding.ASCII.GetBytes("data", header.Slice(36, 4));
        BinaryPrimitives.WriteInt32LittleEndian(header.Slice(40, 4), dataBytes);
        stream.Write(header);

        var buffer = new byte[Math.Min(65536, Math.Max(2, dataBytes))];
        int writtenSamples = 0;
        while (writtenSamples < samples.Length)
        {
            int batch = Math.Min(samples.Length - writtenSamples, buffer.Length / 2);
            for (int i = 0; i < batch; i++)
            {
                float clamped = Math.Clamp(samples[writtenSamples + i], -1f, 1f);
                short pcm = (short)Math.Clamp((int)Math.Round(clamped * 32767f), short.MinValue, short.MaxValue);
                BinaryPrimitives.WriteInt16LittleEndian(buffer.AsSpan(i * 2, 2), pcm);
            }
            stream.Write(buffer, 0, batch * 2);
            writtenSamples += batch;
        }
    }

    public static bool TryGetWaveInfo(string path, out int sampleRate, out int channels, out double durationSeconds)
    {
        sampleRate = 0;
        channels = 0;
        durationSeconds = 0;
        try
        {
            using var reader = new WaveStreamReader(path);
            sampleRate = checked((int)reader.FormatChunk.SampleRate);
            channels = reader.FormatChunk.NumChannels;
            int bytesPerSample = reader.FormatChunk.BitsPerSample / 8;
            if (sampleRate <= 0 || channels <= 0 || bytesPerSample <= 0)
                return false;
            long frames = reader.RemainingBytes / (channels * bytesPerSample);
            durationSeconds = frames / (double)sampleRate;
            return durationSeconds > 0;
        }
        catch
        {
            return false;
        }
    }

    public static void MaterializeWaveOrTranscode(
        string sourcePath,
        string destinationPath,
        string materializationMode,
        string ffmpegPath,
        int targetSampleRate = 16000,
        double? maxDurationSeconds = null)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(destinationPath));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);
        if (File.Exists(destinationPath))
            return;

        bool isWav = sourcePath.EndsWith(".wav", StringComparison.OrdinalIgnoreCase);
        if (isWav && TryGetWaveInfo(sourcePath, out int sr, out int ch, out double dur))
        {
            bool needsTrim = maxDurationSeconds.HasValue && maxDurationSeconds.Value > 0 && dur > maxDurationSeconds.Value + 0.05;
            if (!needsTrim && sr == targetSampleRate && ch == 1)
            {
                if (string.Equals(materializationMode, "hardlink", StringComparison.OrdinalIgnoreCase) && TryCreateHardLink(destinationPath, sourcePath))
                    return;
                File.Copy(sourcePath, destinationPath, overwrite: true);
                return;
            }

            WaveAudioData loaded = needsTrim
                ? LoadMonoSlice(sourcePath, 0, maxDurationSeconds!.Value, targetSampleRate, channelIndex: 0)
                : LoadMono(sourcePath, targetSampleRate, channelIndex: 0);
            WritePcm16Mono(destinationPath, loaded.Samples, targetSampleRate);
            return;
        }

        TranscodeWithFfmpeg(ffmpegPath, sourcePath, destinationPath, targetSampleRate, durationSeconds: maxDurationSeconds);
    }

    public static void TranscodeWithFfmpeg(
        string ffmpegPath,
        string sourcePath,
        string destinationPath,
        int targetSampleRate = 16000,
        double? startSeconds = null,
        double? durationSeconds = null)
    {
        string? dir = Path.GetDirectoryName(Path.GetFullPath(destinationPath));
        if (!string.IsNullOrEmpty(dir))
            Directory.CreateDirectory(dir);

        var psi = new ProcessStartInfo
        {
            FileName = ffmpegPath,
            RedirectStandardOutput = true,
            RedirectStandardError = true,
            UseShellExecute = false,
            CreateNoWindow = true,
        };
        psi.ArgumentList.Add("-hide_banner");
        psi.ArgumentList.Add("-loglevel");
        psi.ArgumentList.Add("error");
        psi.ArgumentList.Add("-y");
        if (startSeconds.HasValue && startSeconds.Value > 0)
        {
            psi.ArgumentList.Add("-ss");
            psi.ArgumentList.Add(startSeconds.Value.ToString("F3", CultureInfo.InvariantCulture));
        }
        psi.ArgumentList.Add("-i");
        psi.ArgumentList.Add(sourcePath);
        if (durationSeconds.HasValue && durationSeconds.Value > 0)
        {
            psi.ArgumentList.Add("-t");
            psi.ArgumentList.Add(durationSeconds.Value.ToString("F3", CultureInfo.InvariantCulture));
        }
        psi.ArgumentList.Add("-ac");
        psi.ArgumentList.Add("1");
        psi.ArgumentList.Add("-ar");
        psi.ArgumentList.Add(targetSampleRate.ToString(CultureInfo.InvariantCulture));
        psi.ArgumentList.Add("-c:a");
        psi.ArgumentList.Add("pcm_s16le");
        psi.ArgumentList.Add(destinationPath);

        using Process process = Process.Start(psi) ?? throw new InvalidOperationException($"Failed to start ffmpeg at '{ffmpegPath}'.");
        string stderr = process.StandardError.ReadToEnd();
        process.WaitForExit();
        if (process.ExitCode != 0 || !File.Exists(destinationPath))
            throw new InvalidOperationException($"ffmpeg failed (exit={process.ExitCode}) converting '{sourcePath}': {stderr}");
    }

    public static bool TryCreateHardLink(string destinationPath, string existingFilePath)
    {
        if (!OperatingSystem.IsWindows())
            return false;
        return CreateHardLinkW(destinationPath, existingFilePath, nint.Zero);
    }

    private static float[] ReadWaveSliceMono(
        string path,
        long startFrame,
        int frameCount,
        int channels,
        int bitsPerSample,
        int audioFormat,
        int channelIndex)
    {
        using var fs = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.Read);
        Span<byte> chunkHeader = stackalloc byte[8];
        fs.Position = 12; // Skip RIFF + size + WAVE
        long dataOffset = -1;
        long dataLength = 0;
        while (fs.Position + 8 <= fs.Length)
        {
            fs.ReadExactly(chunkHeader);
            string id = Encoding.ASCII.GetString(chunkHeader.Slice(0, 4));
            uint size = BinaryPrimitives.ReadUInt32LittleEndian(chunkHeader.Slice(4, 4));
            if (id == "data")
            {
                dataOffset = fs.Position;
                dataLength = size;
                break;
            }
            fs.Position += size + (size & 1);
        }

        if (dataOffset < 0)
            throw new InvalidDataException($"WAV file has no data chunk: '{path}'.");

        int bytesPerSample = bitsPerSample / 8;
        int frameBytes = channels * bytesPerSample;
        long maxFrames = dataLength / frameBytes;
        int actualFrames = (int)Math.Min(frameCount, Math.Max(0, maxFrames - startFrame));
        if (actualFrames <= 0)
            return [];

        fs.Position = dataOffset + startFrame * frameBytes;
        var raw = new byte[checked(actualFrames * frameBytes)];
        fs.ReadExactly(raw);

        var mono = new float[actualFrames];
        int selectedChannel = channelIndex >= 0 && channelIndex < channels ? channelIndex : -1;
        for (int f = 0; f < actualFrames; f++)
        {
            int frameOffset = f * frameBytes;
            if (selectedChannel >= 0)
            {
                mono[f] = DecodeSample(raw.AsSpan(frameOffset + selectedChannel * bytesPerSample, bytesPerSample), bitsPerSample, audioFormat);
            }
            else
            {
                double sum = 0;
                for (int c = 0; c < channels; c++)
                    sum += DecodeSample(raw.AsSpan(frameOffset + c * bytesPerSample, bytesPerSample), bitsPerSample, audioFormat);
                mono[f] = (float)(sum / channels);
            }
        }
        return mono;
    }

    private static float DecodeSample(ReadOnlySpan<byte> bytes, int bitsPerSample, int audioFormat)
    {
        if (audioFormat == 3 && bitsPerSample == 32)
            return BinaryPrimitives.ReadSingleLittleEndian(bytes);
        if (bitsPerSample == 16)
            return BinaryPrimitives.ReadInt16LittleEndian(bytes) / 32768f;
        if (bitsPerSample == 24)
        {
            int val = bytes[0] | (bytes[1] << 8) | ((sbyte)bytes[2] << 16);
            return val / 8388608f;
        }
        if (bitsPerSample == 32)
            return BinaryPrimitives.ReadInt32LittleEndian(bytes) / 2147483648f;
        throw new NotSupportedException($"Unsupported WAV sample format: format={audioFormat}, bits={bitsPerSample}.");
    }

    private static float[] ExtractChannel(float[] interleaved, int channels, int channelIndex)
    {
        int frames = interleaved.Length / channels;
        var mono = new float[frames];
        for (int i = 0; i < frames; i++)
            mono[i] = interleaved[i * channels + channelIndex];
        return mono;
    }

    private static float[] Downmix(float[] interleaved, int channels)
    {
        int frames = interleaved.Length / channels;
        var mono = new float[frames];
        for (int frame = 0; frame < frames; frame++)
        {
            double sum = 0;
            int offset = frame * channels;
            for (int ch = 0; ch < channels; ch++)
                sum += interleaved[offset + ch];
            mono[frame] = (float)(sum / channels);
        }
        return mono;
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Unicode, SetLastError = true)]
    private static extern bool CreateHardLinkW(string lpFileName, string lpExistingFileName, nint lpSecurityAttributes);
}
