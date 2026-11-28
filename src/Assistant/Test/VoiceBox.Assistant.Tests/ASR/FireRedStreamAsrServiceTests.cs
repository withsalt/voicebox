using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.Options;
using VoiceBox.ASR.FireRedASR2;
using VoiceBox.ASR.FireRedASR2.Internal;
using VoiceBox.ASR.FireRedASR2.Internal.Model;
using VoiceBox.Core;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.ASRService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests.ASR;

public sealed class FireRedStreamAsrServiceTests
{
    private static readonly TimeSpan Timeout = TimeSpan.FromSeconds(10);

    [Fact]
    public async Task FinalOnlyStream_EmitsSingleFinalResultOnFinish_AndIsolatesReturnedInstances()
    {
        using var fixture = CreateService(decodedTokens: [5, 6, 4]);
        IStreamASRService service = fixture.Service;

        SessionInfo session = await service.StartSessionAsync().WaitAsync(Timeout);
        IAsyncEnumerable<AsrResult> stream = service.GetStreamResultAsync(session.SessionId);

        var received = new List<AsrResult>();
        Task consumer = Task.Run(async () =>
        {
            await foreach (AsrResult item in stream)
                received.Add(item);
        });

        service.FeedAudio(session.SessionId, new float[1600]);
        await Task.Delay(50);
        Assert.Empty(received);

        AsrResult? final = await service.FinishSessionAsync(session.SessionId).WaitAsync(Timeout);
        await consumer.WaitAsync(Timeout);

        Assert.NotNull(final);
        Assert.Equal("你好", final.Text);
        Assert.Equal("你好", final.CommittedText);
        Assert.Equal(string.Empty, final.UncommittedText);

        AsrResult streamed = Assert.Single(received);
        Assert.Equal("你好", streamed.Text);
        Assert.Equal("你好", streamed.CommittedText);
        Assert.Equal(string.Empty, streamed.UncommittedText);
        Assert.NotSame(final, streamed);
    }

    [Fact]
    public async Task FinalOnlyStream_EmptyAudio_EmitsEmptyFinalResultAndCompletes()
    {
        using var fixture = CreateService(decodedTokens: [4]);
        IStreamASRService service = fixture.Service;

        SessionInfo session = await service.StartSessionAsync().WaitAsync(Timeout);
        IAsyncEnumerable<AsrResult> stream = service.GetStreamResultAsync(session.SessionId);

        AsrResult? final = await service.FinishSessionAsync(session.SessionId).WaitAsync(Timeout);

        var received = new List<AsrResult>();
        await foreach (AsrResult item in stream)
            received.Add(item);

        Assert.NotNull(final);
        Assert.Equal(string.Empty, final.Text);
        Assert.Equal(string.Empty, final.CommittedText);
        Assert.Equal(string.Empty, final.UncommittedText);

        AsrResult streamed = Assert.Single(received);
        Assert.Equal(string.Empty, streamed.Text);
        Assert.Equal(string.Empty, streamed.CommittedText);
        Assert.Equal(string.Empty, streamed.UncommittedText);
    }

    [Fact]
    public async Task OfflineUsageWithoutStreamConsumer_CompletesCleanly()
    {
        using var fixture = CreateService(decodedTokens: [5, 6, 4]);
        IASRService service = fixture.Service;

        SessionInfo session = await service.StartSessionAsync().WaitAsync(Timeout);
        service.FeedAudio(session.SessionId, new float[1600]);
        AsrResult? final = await service.FinishSessionAsync(session.SessionId).WaitAsync(Timeout);

        Assert.NotNull(final);
        Assert.Equal("你好", final.Text);
        Assert.Throws<InvalidOperationException>(() => fixture.Service.GetStreamResultAsync(session.SessionId));
    }

    [Fact]
    public async Task CancelSession_CompletesStreamCleanlyWithoutItems()
    {
        using var fixture = CreateService(decodedTokens: [5, 6, 4]);
        IStreamASRService service = fixture.Service;

        SessionInfo session = await service.StartSessionAsync().WaitAsync(Timeout);
        IAsyncEnumerable<AsrResult> stream = service.GetStreamResultAsync(session.SessionId);

        var received = new List<AsrResult>();
        Task consumer = Task.Run(async () =>
        {
            await foreach (AsrResult item in stream)
                received.Add(item);
        });

        service.FeedAudio(session.SessionId, new float[1600]);
        await service.CancelSessionAsync(session.SessionId).WaitAsync(Timeout);
        await consumer.WaitAsync(Timeout);

        Assert.Empty(received);
    }

    [Fact]
    public async Task InferenceFailure_PropagatesToActiveStreamAndLateSubscriber()
    {
        var rootCause = new IOException("encoder boom");
        using var fixture = CreateService(decodedTokens: [4], encoderError: rootCause);
        IStreamASRService service = fixture.Service;

        SessionInfo session = await service.StartSessionAsync().WaitAsync(Timeout);
        IAsyncEnumerable<AsrResult> stream = service.GetStreamResultAsync(session.SessionId);

        Task<InvalidOperationException> streamFailure = Assert.ThrowsAsync<InvalidOperationException>(async () =>
        {
            await foreach (AsrResult _ in stream) { }
        });

        service.FeedAudio(session.SessionId, new float[1600]);
        Task<InvalidOperationException> finishFailure = Assert.ThrowsAsync<InvalidOperationException>(() => service.FinishSessionAsync(session.SessionId));
        InvalidOperationException finishError = await finishFailure.WaitAsync(Timeout);
        InvalidOperationException streamError = await streamFailure.WaitAsync(Timeout);

        Assert.Same(rootCause, finishError.InnerException);
        Assert.Same(finishError, streamError);

        InvalidOperationException lateError = Assert.Throws<InvalidOperationException>(() => service.GetStreamResultAsync(session.SessionId));
        Assert.Same(finishError, lateError);
    }

    [Fact]
    public async Task GetStreamResultAsync_EnforcesValidationSingleConsumerAndDisposal()
    {
        using var fixture = CreateService(decodedTokens: [4]);
        IStreamASRService service = fixture.Service;

        Assert.ThrowsAny<ArgumentException>(() => service.GetStreamResultAsync(string.Empty));
        Assert.ThrowsAny<ArgumentException>(() => service.GetStreamResultAsync("   "));
        Assert.Throws<InvalidOperationException>(() => service.GetStreamResultAsync("missing-session"));

        SessionInfo session = await service.StartSessionAsync().WaitAsync(Timeout);
        _ = service.GetStreamResultAsync(session.SessionId);
        Assert.Throws<InvalidOperationException>(() => service.GetStreamResultAsync(session.SessionId));

        await fixture.Service.DisposeAsync();
        Assert.Throws<ObjectDisposedException>(() => service.GetStreamResultAsync(session.SessionId));
    }

    [Fact]
    public void ServiceCollectionExtension_RegistersSharedStreamAndOfflineContracts()
    {
        var services = new ServiceCollection();
        services.AddFireRed2ASRService(o => o.ModelPath = "unused");

        ServiceDescriptor streamDescriptor = Assert.Single(services, d => d.ServiceType == typeof(IStreamASRService));
        ServiceDescriptor offlineDescriptor = Assert.Single(services, d => d.ServiceType == typeof(IASRService));

        Assert.Equal(ServiceLifetime.Singleton, streamDescriptor.Lifetime);
        Assert.Equal(typeof(FireRed2ASRService), streamDescriptor.ImplementationType);
        Assert.Equal(ServiceLifetime.Singleton, offlineDescriptor.Lifetime);
        Assert.NotNull(offlineDescriptor.ImplementationFactory);
    }

    [Fact]
    public void AudioServiceManagerExtension_ValidatesArguments()
    {
        AudioServiceManager manager = new();
        Assert.Throws<ArgumentNullException>(() => ((AudioServiceManager)null!).AddFireRed2ASRService(_ => { }));
        Assert.Throws<ArgumentNullException>(() => manager.AddFireRed2ASRService(null!));
        Assert.Throws<ArgumentNullException>(() => ((IServiceCollection)null!).AddFireRed2ASRService(_ => { }));
        Assert.Throws<ArgumentNullException>(() => new ServiceCollection().AddFireRed2ASRService(null!));
    }

    internal static TestFixture CreateService(long[] decodedTokens, Exception? encoderError = null)
    {
        string cmvnPath = Path.GetTempFileName();
        string cmvn =
            $"<AddShift>\n<LearnRateCoef> [ {string.Join(' ', Enumerable.Repeat(0, 80))} 1 ]\n" +
            $"<Rescale>\n<LearnRateCoef> [ {string.Join(' ', Enumerable.Repeat(1, 80))} 1 ]\n";
        File.WriteAllText(cmvnPath, cmvn);

        var engine = new FakeFireRedEngine(decodedTokens, encoderError);
        var assembler = new FireRedTokenAssembler(["<blank>", "<unk>", "<pad>", "<sos>", "<eos>", "你", "好"]);
        var factory = new FakeRecognizerFactory(engine, assembler, cmvnPath);
        var service = new FireRed2ASRService(Options.Create(new FireRed2ASROptions { ModelPath = "test" }), factory);
        return new TestFixture(service, cmvnPath);
    }

    internal sealed class TestFixture(FireRed2ASRService service, string cmvnPath) : IDisposable
    {
        public FireRed2ASRService Service { get; } = service;

        public void Dispose()
        {
            Service.Dispose();
            if (File.Exists(cmvnPath))
                File.Delete(cmvnPath);
        }
    }

    private sealed class FakeRecognizerFactory(IAsrInferenceEngine engine, ITokenAssembler assembler, string cmvnPath) : IOfflineRecognizerFactory
    {
        public OfflineRecognizer Create(FireRed2ASROptions options) => new(engine, assembler, cmvnPath);
    }

    private sealed class FakeFireRedEngine(long[] decodedTokens, Exception? encoderError) : IAsrInferenceEngine
    {
        public AsrModelMetadata Metadata { get; } = new()
        {
            BlankId = 0,
            UnkId = 1,
            PadId = 2,
            SosId = 3,
            EosId = 4,
            FeatureDim = 80,
            SampleRate = 16000,
            ChunkLength = 16,
            ShiftLength = 16,
            RequiredCacheSize = 0,
            EncoderHiddenDim = 1,
            DecoderCacheLayers = 1,
            EncoderFrameShiftSeconds = 0.04,
        };

        public bool HasDecoder => true;
        public bool HasCtc => false;

        public EncoderOutputEntity RunEncoder(IReadOnlyList<AsrInputEntity> inputs)
        {
            if (encoderError is not null)
                throw encoderError;

            int steps = Math.Max(decodedTokens.Length, 1);
            return new EncoderOutputEntity
            {
                Output = new float[steps],
                OutputLengths = [steps],
                Mask = Enumerable.Repeat(true, steps).ToArray(),
            };
        }

        public DecoderOutputEntity RunDecoderStep(long[] tokens, int tokensLen, float[] encoderOutputs, bool[] srcMask, IReadOnlyList<float[]> cacheList)
        {
            int index = Math.Min(tokensLen - 1, decodedTokens.Length - 1);
            return new DecoderOutputEntity
            {
                TokensList = [[decodedTokens[index]]],
                CacheList = [Array.Empty<float>()],
            };
        }

        public CtcOutputEntity RunCtc(float[] encoderOutputs, int batchSize = 1) => new();

        public void Dispose() { }
    }
}
