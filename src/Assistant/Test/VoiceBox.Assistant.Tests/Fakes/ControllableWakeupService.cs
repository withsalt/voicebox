using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class ControllableWakeupService : IWakeupService
{
    private readonly Lock _sync = new();
    private readonly List<float> _currentGenerationFirstSampleStarts = [];
    private int _listening;
    private int _startCount;
    private int _stopCount;
    private int _feedCount;
    private WakeupEventArgs? _armedOnNextFeed;
    private Action? _onNextFeed;

    public bool IsListening => Volatile.Read(ref _listening) != 0;

    public int StartCount => Volatile.Read(ref _startCount);

    public int StopCount => Volatile.Read(ref _stopCount);

    public int FeedCount => Volatile.Read(ref _feedCount);

    public IReadOnlyList<float> CurrentGenerationFirstSampleStarts
    {
        get { lock (_sync) return [.. _currentGenerationFirstSampleStarts]; }
    }

    public event EventHandler<WakeupEventArgs>? WakeupDetected;

    public void ArmWakeupOnNextFeed(string keyword, long startTimeMs, long durationMs, int score = 90, int threshold = 50)
    {
        lock (_sync)
            _armedOnNextFeed = new WakeupEventArgs(keyword, score, threshold, durationMs, startTimeMs);
    }

    public void ArmCallbackOnNextFeed(Action callback)
    {
        lock (_sync)
            _onNextFeed = callback;
    }

    public void Start()
    {
        lock (_sync)
            _currentGenerationFirstSampleStarts.Clear();
        Interlocked.Increment(ref _startCount);
        Volatile.Write(ref _listening, 1);
    }

    public void Stop()
    {
        Interlocked.Increment(ref _stopCount);
        Volatile.Write(ref _listening, 0);
    }

    public void FeedAudio(ReadOnlySpan<float> audioData)
    {
        Interlocked.Increment(ref _feedCount);
        WakeupEventArgs? armed;
        Action? callback;
        lock (_sync)
        {
            if (!audioData.IsEmpty)
                _currentGenerationFirstSampleStarts.Add(audioData[0]);
            armed = _armedOnNextFeed;
            _armedOnNextFeed = null;
            callback = _onNextFeed;
            _onNextFeed = null;
        }

        if (armed is not null)
            WakeupDetected?.Invoke(this, armed);
        callback?.Invoke();
    }

    public void RaiseWakeup(WakeupEventArgs args) => WakeupDetected?.Invoke(this, args);

    public void Dispose() { }
}
