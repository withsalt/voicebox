using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeVadService : IVoiceActivityDetectService
{
    private readonly object _sync = new();
    private AudioSegment _lastObservedSegment;
    private AudioSegment _activeSpeechSegment;
    private int _resetCount;
    private int _predictCount;

    public bool Disposed { get; private set; }
    public int ResetCount => Volatile.Read(ref _resetCount);
    public int PredictCount => Volatile.Read(ref _predictCount);

    /// <summary>
    /// Hook wired by <see cref="TestAssistantHarness"/> (or individual tests) so
    /// <see cref="EmitSpeaking(float[])"/> pushes real PCM into the assistant's
    /// <see cref="AudioTrack"/> and emits the exact written coordinates.
    /// </summary>
    internal Func<float[], AudioSegment>? WriteAudioToPipeline { get; set; }

    public event EventHandler<VadSpeechEventArgs>? OnSpeechEnded;
    public event EventHandler<VadSpeechEventArgs>? OnSpeechStarted;
    public event EventHandler<VadSpeechEventArgs>? OnSpeaking;
    public event EventHandler<VadProbabilityEventArgs>? OnProbability;

    public void Predict(ReadOnlySpan<float> audioData, in AudioSegment segment)
    {
        Interlocked.Increment(ref _predictCount);
        if (!segment.IsNonEmpty)
            return;

        lock (_sync)
            _lastObservedSegment = segment;
    }

    public void EmitProbability(VadProbabilityEventArgs args) => OnProbability?.Invoke(this, args);

    public void EmitSpeechStarted()
    {
        AudioSegment anchor;
        lock (_sync)
        {
            _activeSpeechSegment = AudioSegment.Empty;
            anchor = _lastObservedSegment.IsNonEmpty
                ? new AudioSegment(_lastObservedSegment.StreamEpoch, _lastObservedSegment.EndSampleExclusive, _lastObservedSegment.EndSampleExclusive + 1)
                : new AudioSegment(1, 0, 1);
        }

        OnSpeechStarted?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, anchor, anchor, TimeSpan.Zero));
    }

    public void EmitSpeechStarted(AudioSegment speechSegment)
    {
        lock (_sync)
        {
            _activeSpeechSegment = speechSegment;
            if (speechSegment.IsNonEmpty)
                _lastObservedSegment = speechSegment;
        }
        OnSpeechStarted?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, speechSegment, speechSegment, TimeSpan.Zero));
    }

    public void EmitSpeaking(float[] samples)
    {
        if (samples.Length == 0)
            return;
        if (WriteAudioToPipeline is not { } writer)
        {
            throw new InvalidOperationException(
                "FakeVadService.EmitSpeaking(float[]) requires WriteAudioToPipeline; " +
                "otherwise pass explicit AudioSegment coordinates via EmitSpeaking(speechSegment, chunkSegment).");
        }

        AudioSegment chunk = writer(samples);
        if (!chunk.IsNonEmpty)
            return;

        AudioSegment speech;
        lock (_sync)
        {
            _lastObservedSegment = chunk;
            if (!_activeSpeechSegment.IsNonEmpty ||
                _activeSpeechSegment.StreamEpoch != chunk.StreamEpoch ||
                chunk.StartSample < _activeSpeechSegment.StartSample)
            {
                _activeSpeechSegment = chunk;
            }
            else
            {
                _activeSpeechSegment = new AudioSegment(
                    chunk.StreamEpoch,
                    _activeSpeechSegment.StartSample,
                    Math.Max(_activeSpeechSegment.EndSampleExclusive, chunk.EndSampleExclusive));
            }

            speech = _activeSpeechSegment;
        }

        OnSpeaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, speech, chunk, TimeSpan.Zero));
    }

    public void EmitSpeaking(AudioSegment speechSegment, AudioSegment chunkSegment)
    {
        lock (_sync)
        {
            _activeSpeechSegment = speechSegment;
            if (chunkSegment.IsNonEmpty)
                _lastObservedSegment = chunkSegment;
        }
        OnSpeaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, speechSegment, chunkSegment, TimeSpan.Zero));
    }

    public void EmitSpeechEnded(TimeSpan duration)
    {
        AudioSegment speech;
        lock (_sync)
        {
            speech = _activeSpeechSegment.IsNonEmpty
                ? _activeSpeechSegment
                : _lastObservedSegment.IsNonEmpty ? _lastObservedSegment : new AudioSegment(1, 0, 1);
            _activeSpeechSegment = AudioSegment.Empty;
        }

        OnSpeechEnded?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, speech, AudioSegment.Empty, duration));
    }

    public void EmitSpeechEnded(AudioSegment speechSegment, TimeSpan duration)
    {
        lock (_sync)
            _activeSpeechSegment = AudioSegment.Empty;
        OnSpeechEnded?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, speechSegment, AudioSegment.Empty, duration));
    }

    public void Reset()
    {
        Interlocked.Increment(ref _resetCount);
        lock (_sync)
        {
            _activeSpeechSegment = AudioSegment.Empty;
            _lastObservedSegment = AudioSegment.Empty;
        }
    }

    public void Dispose() => Disposed = true;
}
