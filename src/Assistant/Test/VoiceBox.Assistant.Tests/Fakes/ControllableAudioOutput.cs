using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ControllableAudioOutput : IAssistantAudioOutput
{
    private readonly Lock _sync = new();
    private readonly List<float> _enqueuedSamples = [];
    private readonly List<float> _gainHistory = [];
    private int _queueSize;
    private bool _isPlaying;
    private int _clearCount;
    private int _enqueuedAfterLastClear;
    private bool _rejectedOnce;
    private float _currentGain = 1.0f;

    public uint SampleRate { get; set; } = 16000;

    public uint ChannelCount { get; set; } = 1;

    public SampleFormat SampleFormat => SampleFormat.Float32;

    public AudioServiceState State { get; set; } = AudioServiceState.Active;

    public bool AutoComplete { get; set; } = true;

    public bool RejectFirstEnqueue { get; set; }

    public bool ThrowOnTryEnqueue { get; set; }

    public bool PauseOnAcceptedAttempt { get; set; }

    public bool ThrowOnNextClear { get; set; }

    public ManualResetEventSlim PausedInEnqueue { get; } = new(false);

    public ManualResetEventSlim ResumeEnqueue { get; } = new(false);

    public bool IsPlaying
    {
        get { lock (_sync) return _isPlaying; }
    }

    public int QueueSize
    {
        get { lock (_sync) return _queueSize; }
    }

    public int ClearQueueCount
    {
        get { lock (_sync) return _clearCount; }
    }

    public int EnqueuedAfterLastClear
    {
        get { lock (_sync) return _enqueuedAfterLastClear; }
    }

    public float CurrentGain
    {
        get { lock (_sync) return _currentGain; }
    }

    public IReadOnlyList<float> GainHistory
    {
        get { lock (_sync) return [.. _gainHistory]; }
    }

    public float[] SnapshotEnqueuedSamples()
    {
        lock (_sync)
            return [.. _enqueuedSamples];
    }

    public event EventHandler? OnPlaybackCompleted;

    public bool TryEnqueue(ReadOnlySpan<float> samples, out int droppedSamples)
    {
        droppedSamples = 0;
        if (ThrowOnTryEnqueue)
            throw new InvalidOperationException("simulated TryEnqueue fault");

        if (RejectFirstEnqueue && !_rejectedOnce)
        {
            _rejectedOnce = true;
            droppedSamples = samples.Length;
            return false;
        }

        bool autoComplete = AutoComplete;
        if (PauseOnAcceptedAttempt)
        {
            PausedInEnqueue.Set();
            if (!ResumeEnqueue.Wait(TimeSpan.FromSeconds(5)))
                throw new TimeoutException("Test did not release TryEnqueue pause.");
        }

        lock (_sync)
        {
            for (int i = 0; i < samples.Length; i++)
                _enqueuedSamples.Add(samples[i]);
            _enqueuedAfterLastClear++;
            if (autoComplete)
            {
                _queueSize = 0;
                _isPlaying = false;
            }
            else
            {
                _queueSize++;
                _isPlaying = true;
            }
        }

        return true;
    }

    public void ClearQueue()
    {
        lock (_sync)
        {
            _clearCount++;
            if (ThrowOnNextClear)
                throw new InvalidOperationException("simulated ClearQueue failure");

            _queueSize = 0;
            _isPlaying = false;
            _enqueuedAfterLastClear = 0;
        }
    }

    public void CompletePlayback()
    {
        lock (_sync)
        {
            _queueSize = 0;
            _isPlaying = false;
        }

        OnPlaybackCompleted?.Invoke(this, EventArgs.Empty);
    }

    public void SetGain(float gain)
    {
        lock (_sync)
        {
            _currentGain = gain;
            _gainHistory.Add(gain);
        }
    }
}
