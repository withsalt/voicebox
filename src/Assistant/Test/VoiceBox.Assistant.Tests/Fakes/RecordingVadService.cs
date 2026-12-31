using System.Collections.Concurrent;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingVadService : IVoiceActivityDetectionService
{
    private int _activeCalls;
    private int _maxConcurrentCalls;
    private int _resetCount;
    private int _feedCount;
    private int _throwRemaining;

    public ManualResetEventSlim? PauseInsideResetNumberReached { get; set; }
    public ManualResetEventSlim? AllowResetContinue { get; set; }
    public int PauseOnResetIndex { get; set; }
    public ConcurrentQueue<(AudioSegment Segment, float FirstSample)> FedChunks { get; } = new();
    public int MaxConcurrentCalls => Volatile.Read(ref _maxConcurrentCalls);
    public int ResetCount => Volatile.Read(ref _resetCount);
    public int FeedCount => Volatile.Read(ref _feedCount);

    public event EventHandler<VadSpeechEventArgs>? SpeechStarted { add { } remove { } }
    public event EventHandler<VadSpeechEventArgs>? Speaking { add { } remove { } }
    public event EventHandler<VadSpeechEventArgs>? SpeechEnded { add { } remove { } }
    public event EventHandler<VadProbabilityEventArgs>? ProbabilityUpdated { add { } remove { } }

    public void ThrowOnNextFeeds(int count) => Volatile.Write(ref _throwRemaining, count);

    public void FeedAudio(ReadOnlySpan<float> samples, in AudioSegment segment)
    {
        EnterExclusiveCheck();
        try
        {
            if (Interlocked.Decrement(ref _throwRemaining) >= 0)
                throw new InvalidOperationException("Simulated VAD feed failure.");

            Interlocked.Increment(ref _feedCount);
            FedChunks.Enqueue((segment, samples.IsEmpty ? 0f : samples[0]));
        }
        finally
        {
            Interlocked.Decrement(ref _activeCalls);
        }
    }

    public void Reset()
    {
        EnterExclusiveCheck();
        try
        {
            int count = Interlocked.Increment(ref _resetCount);
            if (PauseOnResetIndex > 0 && count == PauseOnResetIndex)
            {
                PauseInsideResetNumberReached?.Set();
                AllowResetContinue?.Wait(TimeSpan.FromSeconds(5));
            }
        }
        finally
        {
            Interlocked.Decrement(ref _activeCalls);
        }
    }

    public void Dispose() { }

    private void EnterExclusiveCheck()
    {
        int current = Interlocked.Increment(ref _activeCalls);
        while (true)
        {
            int prev = Volatile.Read(ref _maxConcurrentCalls);
            if (current <= prev || Interlocked.CompareExchange(ref _maxConcurrentCalls, current, prev) == prev)
                break;
        }
    }
}
