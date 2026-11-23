using System.Diagnostics;
using Microsoft.Extensions.Options;
using VoiceBox.Core.Onnx;
using VoiceBox.Core.Services.DNRService;
using VoiceBox.DNR.GRENet;
using VoiceBox.DNR.GRENet.Models;
using Xunit;

namespace VoiceBox.DNR.GRENet.Tests;

public sealed class GRENetDNRServiceTests
{
    [Fact]
    public void ProcessAllReturnsFiniteSourceLengthForArbitraryChunks()
    {
        float[] input = CreateSignal(16000 / 2);
        using var service = CreateService();

        float[] output = service.ProcessAll(input, chunkSize: 137);

        Assert.Equal(input.Length, output.Length);
        Assert.All(output, sample => Assert.True(float.IsFinite(sample)));
        Assert.Contains(output, sample => MathF.Abs(sample) > 1e-5f);
    }

    [Fact]
    public void ProcessingIsStableAcrossChunkBoundaries()
    {
        float[] input = CreateSignal(16000 / 4);
        using var first = CreateService();
        using var second = CreateService();

        float[] firstOutput = first.ProcessAll(input, chunkSize: 200);
        float[] secondOutput = second.ProcessAll(input, chunkSize: 73);

        Assert.Equal(firstOutput.Length, secondOutput.Length);
        for (int i = 400; i < firstOutput.Length; i++)
        {
            Assert.InRange(MathF.Abs(firstOutput[i] - secondOutput[i]), 0f, 2e-3f);
        }
    }

    [Fact]
    public void ResetStartsAnIndependentStream()
    {
        float[] input = CreateSignal(16000 / 5);
        using var service = CreateService();

        float[] first = service.ProcessAll(input, chunkSize: 200);
        service.Reset();
        float[] second = service.ProcessAll(input, chunkSize: 200);

        Assert.Equal(first.Length, second.Length);
        for (int i = 0; i < first.Length; i++)
        {
            Assert.InRange(MathF.Abs(first[i] - second[i]), 0f, 1e-5f);
        }
    }

    [Theory]
    [InlineData(OnnxExecutionProvider.Cpu)]
#if GRENET_CUDA_TESTS
    [InlineData(OnnxExecutionProvider.Cuda)]
#endif
    public void BundledModelMatchesFullStateReferenceAcrossRingWrapsAndReset(OnnxExecutionProvider provider)
    {
        var options = new GRENetOptions
        {
            ExecutionProvider = provider,
        };
        using var service = new GRENetDNRService(Options.Create(options));
        float[] input = CreateSignal(210 * service.FrameSize);
        var noise = new Random(42);
        for (int i = 0; i < input.Length; i++)
        {
            input[i] += 0.04f * (noise.NextSingle() - 0.5f);
        }

        // Eight complete reference hops from the previous full-state CPU model, two threads, with the same input.
        string path = Path.Combine(AppContext.BaseDirectory, "TestData", "wrap-reference.f32");
        using var reader = new BinaryReader(File.OpenRead(path));
        float[] first = service.ProcessAll(input, chunkSize: 200);
        float[] afterReset = service.ProcessAll(input, chunkSize: 137);
        const float waveformTolerance = 1e-5f;
        int[] hops = [97, 98, 99, 100, 197, 198, 199, 200];
        foreach (int hop in hops)
        {
            for (int i = hop * service.FrameSize; i < (hop + 1) * service.FrameSize; i++)
            {
                float expected = reader.ReadSingle();
                Assert.InRange(MathF.Abs(expected - first[i]), 0f, waveformTolerance);
                Assert.InRange(MathF.Abs(expected - afterReset[i]), 0f, waveformTolerance);
            }
        }
    }

    [Fact]
    public void RejectsUnsupportedAudioFormat()
    {
        GRENetOptions options = new() { SampleRate = 8000 };
        Assert.Throws<NotSupportedException>(() => new GRENetDNRService(Options.Create(options)));
    }

    [Fact]
    public void RejectsUnsupportedExecutionProvider()
    {
        GRENetOptions options = new() { ExecutionProvider = VoiceBox.Core.Onnx.OnnxExecutionProvider.DirectML };
        Assert.Throws<NotSupportedException>(() => new GRENetDNRService(Options.Create(options)));
    }

    [Fact]
    public void CpuThreadsDefaultToTwo()
    {
        var options = new GRENetOptions();
        Assert.Empty(options.Model);
        Assert.Equal(2, options.ThreadsNum);

        options.Model = "custom.onnx";
        Assert.Equal(2, options.ThreadsNum);

        options.ThreadsNum = 3;
        options.Model = string.Empty;
        Assert.Equal(3, options.ThreadsNum);
    }

    [Fact]
    public void MissingCustomModelReportsTheConfiguredPath()
    {
        string path = Path.Combine(Path.GetTempPath(), $"{Guid.NewGuid():N}.onnx");
        var options = new GRENetOptions
        {
            Model = path,
        };

        var error = Assert.Throws<FileNotFoundException>(() => new GRENetDNRService(Options.Create(options)));
        Assert.Equal(path, error.FileName);
    }

    [Fact]
    public void OneSecondStreamCompletesWithinRealtimeSafetyBudget()
    {
        float[] input = CreateSignal(16000);
        using var service = CreateService();
        Stopwatch stopwatch = Stopwatch.StartNew();

        _ = service.ProcessAll(input, chunkSize: service.FrameSize);

        stopwatch.Stop();
        Assert.True(stopwatch.Elapsed < TimeSpan.FromSeconds(30), $"GRE-Net processing took {stopwatch.Elapsed}.");
    }

    [Fact]
    public void NativeCpuMatchesOnnxRuntimeFallbackAcrossRingWrapsAndReset()
    {
        float[] input = CreateNoisySignal(210 * 200);
        using var nativeService = new GRENetDNRService(Options.Create(new GRENetOptions
        {
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadsNum = 2,
        }));
        using var ortService = new GRENetDNRService(Options.Create(new GRENetOptions
        {
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadsNum = 2,
            SessionOptionsFactory = () => OnnxSessionFactory.CreateCpu(2),
        }));

        float[] nativeFirst = nativeService.ProcessAll(input, chunkSize: 200);
        float[] ortFirst = ortService.ProcessAll(input, chunkSize: 200);
        AssertWaveformClose(ortFirst, nativeFirst, tolerance: 1e-5f);

        nativeService.Reset();
        ortService.Reset();
        float[] nativeAfterReset = nativeService.ProcessAll(input, chunkSize: 137);
        float[] ortAfterReset = ortService.ProcessAll(input, chunkSize: 137);
        AssertWaveformClose(ortAfterReset, nativeAfterReset, tolerance: 1e-5f);
    }

    [Fact]
    public void NativeCpuIsDeterministicAcrossThreadCounts()
    {
        float[] input = CreateNoisySignal(110 * 200);
        float[] baseline;
        using (var single = new GRENetDNRService(Options.Create(new GRENetOptions
        {
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadsNum = 1,
        })))
        {
            baseline = single.ProcessAll(input, chunkSize: 200);
        }

        foreach (int threads in new[] { 2, 4, 6, 8 })
        {
            using var service = new GRENetDNRService(Options.Create(new GRENetOptions
            {
                ExecutionProvider = OnnxExecutionProvider.Cpu,
                ThreadsNum = threads,
            }));
            float[] output = service.ProcessAll(input, chunkSize: 200);
            AssertWaveformClose(baseline, output, tolerance: 1e-6f);
        }
    }

    [Fact]
    public void SteadyStateFastPathMatchesBufferedProcessingAndReset()
    {
        const int hopSize = 200;
        float[] input = CreateNoisySignal(40 * hopSize);
        using var fastService = CreateService();
        using var bufferedService = CreateService();

        float[] RunHopByHop(GRENetDNRService svc)
        {
            var output = new List<float>(input.Length);
            var hop = new float[hopSize];
            for (int offset = 0; offset < input.Length; offset += hopSize)
            {
                Array.Copy(input, offset, hop, 0, hopSize);
                int produced = svc.Process(hop);
                for (int i = 0; i < produced; i++)
                {
                    output.Add(hop[i]);
                }
            }

            return output.ToArray();
        }

        float[] fastOut = RunHopByHop(fastService);
        float[] bufferedOut = bufferedService.ProcessAll(input, chunkSize: hopSize * 2);
        AssertWaveformClose(bufferedOut.AsSpan(0, fastOut.Length), fastOut, tolerance: 1e-6f);

        fastService.Reset();
        float[] fastAfterReset = RunHopByHop(fastService);
        AssertWaveformClose(fastOut, fastAfterReset, tolerance: 1e-6f);
    }

    [Theory]
    [InlineData(200, false)]
    [InlineData(137, false)]
    [InlineData(200, true)]
    public void NonFiniteAndExtremeInputDoesNotPoisonStreamingState(int chunkSize, bool useOrtFallback)
    {
        var options = new GRENetOptions
        {
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadsNum = 2,
            SessionOptionsFactory = useOrtFallback ? () => OnnxSessionFactory.CreateCpu(2) : null,
        };
        using var service = new GRENetDNRService(Options.Create(options));

        // 130 hops: clean warmup, injected NaN / +/-Inf / extreme finite spikes, then >100 clean hops to prove full recovery.
        float[] input = CreateNoisySignal(130 * 200);
        input[5 * 200 + 17] = float.NaN;
        input[8 * 200 + 42] = float.PositiveInfinity;
        input[11 * 200 + 99] = float.NegativeInfinity;
        input[15 * 200 + 3] = 1e20f;
        input[19 * 200 + 111] = float.MaxValue;

        float[] output = service.ProcessAll(input, chunkSize: chunkSize);

        Assert.Equal(input.Length, output.Length);
        Assert.All(output, sample => Assert.True(float.IsFinite(sample)));
        float tailEnergy = 0f;
        for (int i = 100 * 200; i < output.Length; i++)
        {
            tailEnergy += output[i] * output[i];
        }

        Assert.True(tailEnergy > 1e-3f, $"Expected recovered speech energy after transient glitches, got {tailEnergy}.");
    }

    [Fact]
    public void LongRunningStreamingRemainsFiniteAndStableAcrossManyRingWraps()
    {
        using var service = CreateService();
        const int totalHops = 600;
        float[] input = CreateNoisySignal(totalHops * 200);
        int[] chunkSizes = [200, 256, 73, 400, 137, 200, 512, 199];

        int offset = 0;
        int chunkIndex = 0;
        long totalProduced = 0;
        float maxAbs = 0f;
        while (offset < input.Length)
        {
            int len = Math.Min(chunkSizes[chunkIndex++ % chunkSizes.Length], input.Length - offset);
            float[] work = input.AsSpan(offset, len).ToArray();
            int produced = service.Process(work);
            Assert.InRange(produced, 0, len);
            for (int i = 0; i < produced; i++)
            {
                Assert.True(float.IsFinite(work[i]));
                maxAbs = MathF.Max(maxAbs, MathF.Abs(work[i]));
            }

            totalProduced += produced;
            offset += len;
        }

        Assert.InRange(input.Length - totalProduced, service.DelaySamples, service.DelaySamples + service.FrameSize - 1);
        Assert.InRange(maxAbs, 1e-4f, 10f);
    }

    [Theory]
    [InlineData(false)]
    [InlineData(true)]
    public void DisposeIsIdempotentAndRejectsSubsequentCalls(bool useOrtFallback)
    {
        var service = new GRENetDNRService(Options.Create(new GRENetOptions
        {
            ExecutionProvider = OnnxExecutionProvider.Cpu,
            ThreadsNum = 2,
            SessionOptionsFactory = useOrtFallback ? () => OnnxSessionFactory.CreateCpu(2) : null,
        }));

        float[] hop = new float[200];
        _ = service.Process(hop);
        service.Dispose();
        service.Dispose();

        Assert.Throws<ObjectDisposedException>(() => service.Process(hop));
        Assert.Throws<ObjectDisposedException>(() => service.Reset());
    }

#if GRENET_CUDA_TESTS
    [Fact]
    public void CudaTuningPreservesReferenceAccuracy()
    {
        float[] input = CreateNoisySignal(40 * 200);
        using var defaultCuda = new GRENetDNRService(Options.Create(new GRENetOptions
        {
            ExecutionProvider = OnnxExecutionProvider.Cuda,
        }));
        using var tunedCuda = new GRENetDNRService(Options.Create(new GRENetOptions
        {
            ExecutionProvider = OnnxExecutionProvider.Cuda,
            CudaTuning = new CudaExecutionTuning
            {
                GpuMemLimitBytes = 2L * 1024 * 1024 * 1024,
            },
        }));

        float[] expected = defaultCuda.ProcessAll(input, chunkSize: 200);
        float[] actual = tunedCuda.ProcessAll(input, chunkSize: 200);
        AssertWaveformClose(expected, actual, tolerance: 1e-5f);
    }

    [Fact]
    public void CudaSessionOptionsFactoryFallbackMatchesDefaultCudaAndHandlesGlitchesAndDispose()
    {
        float[] input = CreateNoisySignal(60 * 200);
        using var defaultCuda = new GRENetDNRService(Options.Create(new GRENetOptions
        {
            ExecutionProvider = OnnxExecutionProvider.Cuda,
        }));
        var fallbackCuda = new GRENetDNRService(Options.Create(new GRENetOptions
        {
            ExecutionProvider = OnnxExecutionProvider.Cuda,
            SessionOptionsFactory = () => OnnxSessionFactory.CreateCuda(
                0,
                1,
                new CudaExecutionTuning
                {
                    AdditionalOptions = new()
                    {
                        ["enable_cuda_graph"] = "1",
                    },
                },
                SessionPurpose.StaticShapes),
        }));

        try
        {
            float[] expected = defaultCuda.ProcessAll(input, chunkSize: 200);
            float[] actual = fallbackCuda.ProcessAll(input, chunkSize: 200);
            AssertWaveformClose(expected, actual, tolerance: 1e-5f);

            float[] glitchy = CreateNoisySignal(40 * 200);
            glitchy[5 * 200 + 10] = float.NaN;
            glitchy[10 * 200 + 20] = float.PositiveInfinity;
            glitchy[15 * 200 + 30] = 1e20f;
            float[] recovered = fallbackCuda.ProcessAll(glitchy, chunkSize: 200);
            Assert.All(recovered, sample => Assert.True(float.IsFinite(sample)));
        }
        finally
        {
            fallbackCuda.Dispose();
            fallbackCuda.Dispose();
        }

        Assert.Throws<ObjectDisposedException>(() => fallbackCuda.Reset());
    }
#endif

    private static GRENetDNRService CreateService() => new(Options.Create(new GRENetOptions()));

    private static void AssertWaveformClose(ReadOnlySpan<float> expected, ReadOnlySpan<float> actual, float tolerance)
    {
        Assert.Equal(expected.Length, actual.Length);
        for (int i = 0; i < expected.Length; i++)
        {
            Assert.InRange(MathF.Abs(expected[i] - actual[i]), 0f, tolerance);
        }
    }

    private static float[] CreateNoisySignal(int length)
    {
        float[] signal = CreateSignal(length);
        var noise = new Random(42);
        for (int i = 0; i < signal.Length; i++)
        {
            signal[i] += 0.04f * (noise.NextSingle() - 0.5f);
        }

        return signal;
    }

    private static float[] CreateSignal(int length)
    {
        var signal = new float[length];
        for (int i = 0; i < signal.Length; i++)
        {
            float t = i / 16000f;
            signal[i] = 0.15f * MathF.Sin(2f * MathF.PI * 220f * t) + 0.03f * MathF.Sin(2f * MathF.PI * 1270f * t);
        }

        return signal;
    }
}
