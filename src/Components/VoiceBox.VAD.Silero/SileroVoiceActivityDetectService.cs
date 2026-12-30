using Microsoft.Extensions.Options;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;
using VoiceBox.VAD.Silero.Models;

namespace VoiceBox.VAD.Silero;

public sealed class SileroVoiceActivityDetectService : IVoiceActivityDetectService
{
    public event EventHandler<VadSpeechEventArgs>? OnSpeechStarted;
    public event EventHandler<VadSpeechEventArgs>? OnSpeaking;
    public event EventHandler<VadSpeechEventArgs>? OnSpeechEnded;
    public event EventHandler<VadProbabilityEventArgs>? OnProbability;

    private readonly SileroVadOptions _vadOptions;
    private readonly int _minSilenceFrames;
    private readonly int _windowSizeSample;
    private readonly long _preSpeechPaddingSamples;
    private readonly long _maxSpeechSamples;

    private readonly float[] _windowBuffer;
    private readonly float[][] _runnerInput;
    private int _windowFill;

    private bool _hasTimeline;
    private long _streamEpoch;
    private long _expectedNextSample;
    private long _nextWindowStartSample;
    private long _minAllowedSpeechStart;

    private bool _isSpeaking;
    private long _currentSpeechStartSample;
    private int _silenceFrameCount;
    private long _frameCount;
    private long _resetVersion;
    private bool _inPredict;

    private ISileroVadRunner? _vadOnnxRunner;
    private bool _disposed;
    private readonly object _lock = new();

    public SileroVoiceActivityDetectService(IOptions<SileroVadOptions> options) : this(options, null)
    {
    }

    internal SileroVoiceActivityDetectService(IOptions<SileroVadOptions> options, ISileroVadRunner? runner)
    {
        _vadOptions = options?.Value ?? throw new ArgumentNullException(nameof(options));

        if (_vadOptions.ChannelCount != 1)
            throw new NotSupportedException($"Silero VAD 仅支持单声道 (ChannelCount == 1，实际 {_vadOptions.ChannelCount})。");

        // 窗口尺寸 (_windowSizeSample) 与推理器期望只在 8k/16k 两个原生采样率下吻合: 16k 取 512, 8k 取 256。
        if (_vadOptions.SampleRate != 8000 && _vadOptions.SampleRate != 16000)
        {
            throw new NotSupportedException(
                $"Silero VAD 仅支持 SampleRate 8000 或 16000 (实际 {_vadOptions.SampleRate})。请在 upstream 将音频重采样到 16k。");
        }

        if (!float.IsFinite(_vadOptions.Threshold) || _vadOptions.Threshold < 0f || _vadOptions.Threshold > 1f)
            throw new ArgumentOutOfRangeException(nameof(_vadOptions.Threshold), _vadOptions.Threshold, "Threshold must be in [0, 1].");
        if (_vadOptions.MinSilenceDurationMs <= 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(_vadOptions.MinSilenceDurationMs),
                _vadOptions.MinSilenceDurationMs,
                "MinSilenceDurationMs must be > 0.");
        }
        if (_vadOptions.MaxSpeechDurationMs < 0)
        {
            throw new ArgumentOutOfRangeException(
                nameof(_vadOptions.MaxSpeechDurationMs),
                _vadOptions.MaxSpeechDurationMs,
                "MaxSpeechDurationMs must be >= 0.");
        }
        if (_vadOptions.PreSpeechPaddingMs < 0)
            throw new ArgumentOutOfRangeException(nameof(_vadOptions.PreSpeechPaddingMs), _vadOptions.PreSpeechPaddingMs, "PreSpeechPaddingMs must be >= 0.");

        _windowSizeSample = _vadOptions.SampleRate == 16000 ? 512 : 256;
        _windowBuffer = new float[_windowSizeSample];
        _runnerInput = [_windowBuffer];

        _preSpeechPaddingSamples = _vadOptions.PreSpeechPaddingMs > 0 ? (long)_vadOptions.SampleRate * _vadOptions.PreSpeechPaddingMs / 1000 : 0;

        double windowDurationMs = (_windowSizeSample / (double)_vadOptions.SampleRate) * 1000.0;
        _minSilenceFrames = (int)Math.Ceiling(_vadOptions.MinSilenceDurationMs / windowDurationMs);
        _maxSpeechSamples = _vadOptions.MaxSpeechDurationMs > 0 ? (long)_vadOptions.SampleRate * _vadOptions.MaxSpeechDurationMs / 1000 : 0;

        if (runner is null)
        {
            if (string.IsNullOrWhiteSpace(_vadOptions.VADModelPath))
                throw new ArgumentNullException(nameof(_vadOptions.VADModelPath), "VADModelPath cannot be null or empty.");
            if (!File.Exists(_vadOptions.VADModelPath))
                throw new FileNotFoundException($"VAD Model file not found: {_vadOptions.VADModelPath}");
            _vadOnnxRunner = new SileroVadOnnxRunner(_vadOptions.VADModelPath, _vadOptions);
        }
        else
        {
            _vadOnnxRunner = runner;
        }
    }

    public void Predict(ReadOnlySpan<float> audioData, in AudioSegment segment)
    {
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, nameof(SileroVoiceActivityDetectService));
            if (_inPredict)
                throw new InvalidOperationException("Reentrant Predict() from inside a Silero VAD callback is not supported.");

            if (audioData.IsEmpty)
            {
                if (segment != default && (!segment.IsValid || segment.Length != 0))
                    throw new ArgumentException($"Segment ({segment}) must be empty when audioData is empty.", nameof(segment));
                return;
            }

            if (!segment.IsNonEmpty || segment.Length != audioData.Length)
                throw new ArgumentException($"Segment ({segment}) must be valid and match audioData length ({audioData.Length}).", nameof(segment));

            bool hasSpeechSubscribers = OnSpeaking is not null || OnSpeechStarted is not null || OnSpeechEnded is not null;
            bool hasProbabilitySubscribers = OnProbability is not null;
            if (!hasSpeechSubscribers && !hasProbabilitySubscribers)
            {
                if (_hasTimeline)
                    ResetLocked();
                return;
            }

            if (_hasTimeline && (segment.StreamEpoch != _streamEpoch || segment.StartSample != _expectedNextSample))
            {
                throw new InvalidOperationException(
                    $"Silero VAD requires contiguous audio without Reset(). Expected epoch={_streamEpoch}, start={_expectedNextSample}; got {segment}.");
            }

            if (!_hasTimeline)
            {
                _hasTimeline = true;
                _streamEpoch = segment.StreamEpoch;
                _nextWindowStartSample = segment.StartSample;
                _minAllowedSpeechStart = segment.StartSample;
            }

            _expectedNextSample = segment.EndSampleExclusive;
            long resetVersion = _resetVersion;
            _inPredict = true;
            try
            {
                int offset = 0;
                while (offset < audioData.Length)
                {
                    if (_disposed || _resetVersion != resetVersion)
                        return;

                    int toCopy = Math.Min(_windowSizeSample - _windowFill, audioData.Length - offset);
                    audioData.Slice(offset, toCopy).CopyTo(_windowBuffer.AsSpan(_windowFill, toCopy));
                    _windowFill += toCopy;
                    offset += toCopy;

                    if (_windowFill == _windowSizeSample)
                    {
                        var windowSegment = new AudioSegment(_streamEpoch, _nextWindowStartSample, checked(_nextWindowStartSample + _windowSizeSample));
                        _nextWindowStartSample = windowSegment.EndSampleExclusive;
                        _windowFill = 0;
                        ProcessWindow(in windowSegment, resetVersion);
                    }
                }
            }
            finally
            {
                _inPredict = false;
            }
        }
    }

    public void Reset()
    {
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, nameof(SileroVoiceActivityDetectService));
            ResetLocked();
        }
    }

    public void Dispose()
    {
        lock (_lock)
        {
            if (_disposed)
                return;

            _resetVersion++;
            _vadOnnxRunner?.Dispose();
            _vadOnnxRunner = null;
            _disposed = true;
        }
    }

    private void ProcessWindow(in AudioSegment windowSegment, long resetVersion)
    {
        if (_vadOnnxRunner is null)
            throw new InvalidOperationException("VAD runner is not initialized.");

        float speechProbability = _vadOnnxRunner.Call(_runnerInput, (int)_vadOptions.SampleRate)[0];
        if (!float.IsFinite(speechProbability))
            speechProbability = 0f;
        speechProbability = Math.Clamp(speechProbability, 0f, 1f);

        _frameCount++;
        bool isSpeech = speechProbability >= _vadOptions.Threshold;
        RaiseProbability(speechProbability, isSpeech, in windowSegment);
        if (_disposed || _resetVersion != resetVersion)
            return;

        bool hasSpeechSubscribers = OnSpeaking is not null || OnSpeechStarted is not null || OnSpeechEnded is not null;
        if (!hasSpeechSubscribers)
        {
            if (_isSpeaking)
            {
                _isSpeaking = false;
                _silenceFrameCount = 0;
                _currentSpeechStartSample = 0;
                _minAllowedSpeechStart = windowSegment.EndSampleExclusive;
            }
            return;
        }

        if (isSpeech)
        {
            _silenceFrameCount = 0;

            if (!_isSpeaking)
            {
                _isSpeaking = true;
                long preStart = Math.Max(0L, windowSegment.StartSample - _preSpeechPaddingSamples);
                _currentSpeechStartSample = Math.Max(_minAllowedSpeechStart, preStart);

                var speechSeg = new AudioSegment(_streamEpoch, _currentSpeechStartSample, windowSegment.EndSampleExclusive);
                TimeSpan duration = SamplesToDuration(speechSeg.Length);
                OnSpeechStarted?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, speechSeg, speechSeg, duration));
                if (_disposed || _resetVersion != resetVersion)
                    return;

                OnSpeaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, speechSeg, speechSeg, duration));
                if (_disposed || _resetVersion != resetVersion)
                    return;
            }
            else
            {
                var speechSeg = new AudioSegment(_streamEpoch, _currentSpeechStartSample, windowSegment.EndSampleExclusive);
                TimeSpan duration = SamplesToDuration(speechSeg.Length);
                OnSpeaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, speechSeg, windowSegment, duration));
                if (_disposed || _resetVersion != resetVersion)
                    return;
            }

            long speechLength = windowSegment.EndSampleExclusive - _currentSpeechStartSample;
            if (_maxSpeechSamples > 0 && _isSpeaking && speechLength >= _maxSpeechSamples)
            {
                var endedSeg = new AudioSegment(_streamEpoch, _currentSpeechStartSample, windowSegment.EndSampleExclusive);
                _isSpeaking = false;
                _silenceFrameCount = 0;
                _minAllowedSpeechStart = windowSegment.EndSampleExclusive;
                var endedArgs = new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, endedSeg, AudioSegment.Empty, SamplesToDuration(endedSeg.Length));
                OnSpeechEnded?.Invoke(this, endedArgs);
            }
        }
        else if (_isSpeaking)
        {
            _silenceFrameCount++;
            var speechSeg = new AudioSegment(_streamEpoch, _currentSpeechStartSample, windowSegment.EndSampleExclusive);
            TimeSpan duration = SamplesToDuration(speechSeg.Length);
            OnSpeaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, speechSeg, windowSegment, duration));
            if (_disposed || _resetVersion != resetVersion)
                return;

            if (_silenceFrameCount >= _minSilenceFrames)
            {
                _isSpeaking = false;
                _silenceFrameCount = 0;
                _minAllowedSpeechStart = windowSegment.EndSampleExclusive;
                OnSpeechEnded?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, speechSeg, AudioSegment.Empty, duration));
            }
        }
    }

    private void RaiseProbability(float probability, bool isSpeech, in AudioSegment windowSegment)
    {
        EventHandler<VadProbabilityEventArgs>? handler = OnProbability;
        if (handler is null)
            return;

        double secondsPerFrame = _windowSizeSample / (double)_vadOptions.SampleRate;
        var timestamp = TimeSpan.FromSeconds((_frameCount - 1) * secondsPerFrame);
        var frameDuration = TimeSpan.FromSeconds(secondsPerFrame);
        handler.Invoke(this, new VadProbabilityEventArgs(probability, probability, isSpeech, _frameCount, timestamp, frameDuration, windowSegment));
    }

    private void ResetLocked()
    {
        _resetVersion++;
        _hasTimeline = false;
        _streamEpoch = 0;
        _expectedNextSample = 0;
        _nextWindowStartSample = 0;
        _minAllowedSpeechStart = 0;
        _windowFill = 0;
        _isSpeaking = false;
        _currentSpeechStartSample = 0;
        _silenceFrameCount = 0;
        _frameCount = 0;
        _vadOnnxRunner?.ResetStates();
    }

    private TimeSpan SamplesToDuration(long sampleCount) => TimeSpan.FromSeconds(sampleCount / (double)_vadOptions.SampleRate);
}
