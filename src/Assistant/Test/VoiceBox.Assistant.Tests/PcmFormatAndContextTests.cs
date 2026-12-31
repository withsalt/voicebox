using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Context;
using VoiceBox.Assistant.Tests.Fakes;
using VoiceBox.Core.Services.AudioService.Models;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class PcmFormatAndContextTests
{
    [Theory]
    [InlineData(0, 16000, 1, 0L)]
    [InlineData(-10, 16000, 1, 0L)]
    [InlineData(20, 16000, 1, 320L)]
    [InlineData(20, 48000, 2, 1920L)]
    [InlineData(1000, 16000, 1, 16000L)]
    public void PcmFormat_SamplesFromMilliseconds_ComputesExactCounts(int ms, int sampleRate, int channels, long expected)
    {
        // Arrange
        var format = new PcmFormat(sampleRate, channels);

        // Act
        long samples = format.SamplesFromMilliseconds(ms);
        double backMs = format.SamplesToMilliseconds(samples);

        // Assert
        Assert.Equal(expected, samples);
        Assert.Equal(expected > 0 ? ms : 0d, backMs, precision: 6);
    }

    [Fact]
    public void PcmFormat_SamplesFromMilliseconds_ExtremeProduct_SaturatesWithoutOverflow()
    {
        // Arrange
        var format = new PcmFormat(int.MaxValue, int.MaxValue);

        // Act
        long saturatedLong = format.SamplesFromMilliseconds(int.MaxValue);
        int saturatedInt = format.SamplesFromMillisecondsToInt32(int.MaxValue);

        // Assert
        Assert.Equal(long.MaxValue, saturatedLong);
        Assert.Equal(int.MaxValue, saturatedInt);
    }

    [Fact]
    public void IdentityCaptureDescriptor_Create_ProducesByteCompatibleV4FingerprintAndValidatesArgs()
    {
        // Arrange & Act
        IdentityCaptureDescriptor d = IdentityCaptureDescriptor.Create(
            sampleRate: 16000,
            channels: 1,
            SampleFormat.Float32,
            highPassFilterEnabled: true,
            captureProcessorEnabled: true,
            captureProcessorId: "webrtc-apm",
            captureProcessorDigest: "abc123",
            modelDigest: "m456");

        IdentityCaptureDescriptor disabled = IdentityCaptureDescriptor.Create(
            sampleRate: 48000,
            channels: 2,
            SampleFormat.Int16,
            highPassFilterEnabled: false,
            captureProcessorEnabled: false,
            captureProcessorId: "ignored");

        // Assert
        Assert.Equal(
            "post-capture-processor-pre-independent-dnr-v1|16000|mono|float32|hpf=on|aec=webrtc-apm|aecDigest=abc123|model=m456",
            d.FrontendFingerprint);
        Assert.Equal("post-capture-processor-pre-independent-dnr-v1|48000|2ch|int16|hpf=off|aec=none|aecDigest=none|model=none", disabled.FrontendFingerprint);
        Assert.Throws<ArgumentOutOfRangeException>(() => IdentityCaptureDescriptor.Create(0, 1, SampleFormat.Float32, false, false, null));
        Assert.Throws<ArgumentOutOfRangeException>(() => IdentityCaptureDescriptor.Create(16000, 0, SampleFormat.Float32, false, false, null));
    }

    [Fact]
    public void AssistantContext_AndStopSignal_PropagateCancellationSafelyEvenAfterDispose()
    {
        // Arrange
        using var signal = new AssistantStopSignal();
        var tracker = new NoOpRuntimeTaskTracker();
        var context = new AssistantContext(new PcmFormat(16000, 1), TimeProvider.System, NullLoggerFactory.Instance, tracker, signal);

        Assert.False(context.IsStopping);
        Assert.False(context.StoppingToken.IsCancellationRequested);

        // Act
        CancellationToken observedBeforeStop = context.StoppingToken;
        signal.SignalStop();

        // Assert
        Assert.True(context.IsStopping);
        Assert.True(observedBeforeStop.IsCancellationRequested);
        Assert.True(context.StoppingToken.IsCancellationRequested);

        signal.Dispose();
        signal.SignalStop();
        Assert.True(context.IsStopping);
        Assert.True(context.StoppingToken.IsCancellationRequested);
    }

    [Fact]
    public void AssistantStopSignal_ThrowingCallbackDuringSignalOrDispose_IsAbsorbedSafelyAndExposesCanceledToken()
    {
        // Arrange
        var signal = new AssistantStopSignal();
        bool secondCallbackInvoked = false;
        CancellationToken token = signal.Token;
        _ = token.Register(() => secondCallbackInvoked = true);
        _ = token.Register(() => throw new InvalidOperationException("callback-boom"));

        // Act: SignalStop & Dispose execute all cancel callbacks, absorb AggregateException cleanly, and free CTS.
        Exception? signalEx = Record.Exception(() => signal.SignalStop());
        Exception? disposeEx = Record.Exception(() => signal.Dispose());

        // Assert
        Assert.Null(signalEx);
        Assert.Null(disposeEx);
        Assert.True(secondCallbackInvoked);
        Assert.True(signal.IsStopping);
        Assert.True(signal.Token.IsCancellationRequested);

        // Repeat Dispose is idempotent and does not throw.
        Exception? secondDisposeEx = Record.Exception(() => signal.Dispose());
        Assert.Null(secondDisposeEx);
    }

    [Fact]
    public async Task AssistantStopSignal_ConcurrentSignalAndDoubleDispose_CompletesCleanlyWithoutErrors()
    {
        // Arrange
        var signal = new AssistantStopSignal();
        int callbackCount = 0;
        _ = signal.Token.Register(() => Interlocked.Increment(ref callbackCount));

        // Act
        Task[] tasks = Enumerable.Range(0, 12)
            .Select(i => Task.Run(() =>
            {
                if (i % 3 == 0)
                    signal.SignalStop();
                else if (i % 3 == 1)
                    signal.Dispose();
                else
                    _ = signal.Token.IsCancellationRequested;
            }))
            .ToArray();
        await Task.WhenAll(tasks);

        // Assert
        Assert.True(signal.IsStopping);
        Assert.True(signal.Token.IsCancellationRequested);
        Assert.Equal(1, Volatile.Read(ref callbackCount));
    }

    [Fact]
    public void AssistantContext_InvalidAudioFormat_ThrowsArgumentOutOfRangeException()
    {
        // Arrange
        using var signal = new AssistantStopSignal();

        // Act & Assert
        Assert.Throws<ArgumentOutOfRangeException>(() =>
            new AssistantContext(new PcmFormat(0, 1), TimeProvider.System, NullLoggerFactory.Instance, new NoOpRuntimeTaskTracker(), signal));
    }
}
