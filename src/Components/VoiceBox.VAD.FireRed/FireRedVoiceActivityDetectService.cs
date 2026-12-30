using System.Buffers;
using Microsoft.Extensions.Options;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.VadService.Models;
using VoiceBox.VAD.FireRed.Models;

namespace VoiceBox.VAD.FireRed;

public sealed class FireRedVoiceActivityDetectService : IVoiceActivityDetectService
{
    public event EventHandler<VadSpeechEventArgs>? OnSpeechStarted;
    public event EventHandler<VadSpeechEventArgs>? OnSpeaking;
    public event EventHandler<VadSpeechEventArgs>? OnSpeechEnded;
    public event EventHandler<VadProbabilityEventArgs>? OnProbability;

    private readonly FireRedVadOptions _options;
    private readonly int _padStartFrame;
    private readonly KaldiFbankExtractor _fbank;
    private readonly float[] _cmvnMeans;
    private readonly float[] _cmvnInvStd;
    private readonly long _preSpeechPaddingSamples;
    private IFireRedVadRunner? _onnx;

    private readonly object _lock = new();
    private bool _disposed;
    private long _resetVersion;
    private bool _inPredict;

    // Timeline coordinates anchored at the first frame after construction or Reset().
    private bool _hasTimeline;
    private long _streamEpoch;
    private long _originSample;
    private long _expectedNextSample;
    private long _minAllowedSpeechStart;

    // Unified smoothing + speech state machine.
    private enum VadState { Silence, PossibleSpeech, Speech, PossibleSilence }
    private VadState _state = VadState.Silence;
    private long _extractedFrameCount;
    private readonly Queue<float> _smoothWindow = new();
    private float _smoothSum;
    private int _speechCnt;
    private long _silenceCnt;
    private bool _hitMaxSpeech;
    private long _lastSpeechStartFrame = -1;
    private long _lastSpeechEndFrame;

    // FBank cross-call remainder (always < FrameLength = 400, int16-scaled floats).
    private readonly float[] _fbankRemainder = new float[KaldiFbankExtractor.FrameLength];
    private int _fbankRemainderLen;

    // Currently active speech utterance coordinates.
    private bool _isEmittingSpeech;
    private long _currentSpeechStartSample;
    private long _lastEmittedFrame;
    private long _lastEmittedEndSample;

    private enum VadEventType { SpeechStart, SpeechEnd }

    private readonly record struct VadEvent(VadEventType Type, long StartFrame, long EndFrame);

    private readonly record struct VadProbabilityObservation(
        float Probability,
        float SmoothedProbability,
        bool IsSpeech,
        long FrameIndex,
        AudioSegment Segment);

    public FireRedVoiceActivityDetectService(IOptions<FireRedVadOptions> options) : this(options, runner: null)
    {
    }

    internal FireRedVoiceActivityDetectService(IOptions<FireRedVadOptions> options, IFireRedVadRunner? runner)
        : this(options, runner, cmvnMeans: null, cmvnInvStd: null)
    {
    }

    internal FireRedVoiceActivityDetectService(IOptions<FireRedVadOptions> options, IFireRedVadRunner? runner, float[]? cmvnMeans, float[]? cmvnInvStd)
    {
        _options = options?.Value ?? throw new ArgumentNullException(nameof(options));

        if (_options.ChannelCount != 1)
            throw new NotSupportedException($"FireRedVAD only supports mono (ChannelCount == 1), got {_options.ChannelCount}.");
        if (_options.SampleRate != KaldiFbankExtractor.SampleRate)
            throw new ArgumentException($"FireRedVAD only supports {KaldiFbankExtractor.SampleRate}Hz, got {_options.SampleRate}.");
        if (_options.SmoothWindowSize <= 0)
            throw new ArgumentOutOfRangeException(nameof(_options.SmoothWindowSize), _options.SmoothWindowSize, "SmoothWindowSize must be > 0.");
        if (!float.IsFinite(_options.SpeechThreshold) || _options.SpeechThreshold < 0f || _options.SpeechThreshold > 1f)
            throw new ArgumentOutOfRangeException(nameof(_options.SpeechThreshold), _options.SpeechThreshold, "SpeechThreshold must be in [0, 1].");
        if (_options.PadStartFrame < 0)
            throw new ArgumentOutOfRangeException(nameof(_options.PadStartFrame), _options.PadStartFrame, "PadStartFrame must be >= 0.");
        if (_options.MinSpeechFrame <= 0)
            throw new ArgumentOutOfRangeException(nameof(_options.MinSpeechFrame), _options.MinSpeechFrame, "MinSpeechFrame must be > 0.");
        if (_options.MinSilenceFrame <= 0)
            throw new ArgumentOutOfRangeException(nameof(_options.MinSilenceFrame), _options.MinSilenceFrame, "MinSilenceFrame must be > 0.");
        if (_options.MaxSpeechFrame < 0)
            throw new ArgumentOutOfRangeException(nameof(_options.MaxSpeechFrame), _options.MaxSpeechFrame, "MaxSpeechFrame must be >= 0.");
        if (_options.PreSpeechPaddingMs < 0)
            throw new ArgumentOutOfRangeException(nameof(_options.PreSpeechPaddingMs), _options.PreSpeechPaddingMs, "PreSpeechPaddingMs must be >= 0.");

        // pad_start_frame 至少为 smooth_window_size，与 python 行为一致；不改写调用方 options。
        _padStartFrame = Math.Max(_options.PadStartFrame, _options.SmoothWindowSize);

        _fbank = new KaldiFbankExtractor();

        if (cmvnMeans is not null && cmvnInvStd is not null)
        {
            _cmvnMeans = cmvnMeans;
            _cmvnInvStd = cmvnInvStd;
        }
        else
        {
            if (string.IsNullOrWhiteSpace(_options.CMVNPath))
                throw new ArgumentNullException(nameof(_options.CMVNPath), "CMVNPath cannot be null or empty.");
            if (!File.Exists(_options.CMVNPath))
                throw new FileNotFoundException($"CMVN file not found: {_options.CMVNPath}");
            (_cmvnMeans, _cmvnInvStd) = KaldiCmvnReader.Load(_options.CMVNPath);
        }

        if (_cmvnMeans.Length != KaldiFbankExtractor.NumBins || _cmvnInvStd.Length != KaldiFbankExtractor.NumBins)
            throw new InvalidDataException($"CMVN dim {_cmvnMeans.Length}/{_cmvnInvStd.Length} does not match fbank dim {KaldiFbankExtractor.NumBins}.");

        if (runner is null)
        {
            if (string.IsNullOrWhiteSpace(_options.VADModelPath))
                throw new ArgumentNullException(nameof(_options.VADModelPath), "VADModelPath cannot be null or empty.");
            if (!File.Exists(_options.VADModelPath))
                throw new FileNotFoundException($"VAD Model file not found: {_options.VADModelPath}");
            _onnx = new FireRedVadOnnxRunner(_options.VADModelPath, _options);
        }
        else
        {
            _onnx = runner;
        }

        _preSpeechPaddingSamples = _options.PreSpeechPaddingMs > 0 ? (long)_options.SampleRate * _options.PreSpeechPaddingMs / 1000 : 0;
    }

    public void Predict(ReadOnlySpan<float> audioData, in AudioSegment segment)
    {
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, nameof(FireRedVoiceActivityDetectService));
            if (_inPredict)
                throw new InvalidOperationException("Reentrant Predict() from inside a FireRed VAD callback is not supported.");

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
                    $"FireRed VAD requires contiguous audio without Reset(). Expected epoch={_streamEpoch}, start={_expectedNextSample}; got {segment}.");
            }

            // 1) Extract FBank features into temporary scratch without mutating remainder/timeline before inference succeeds.
            int totalLen = _fbankRemainderLen + audioData.Length;
            float[] rented = ArrayPool<float>.Shared.Rent(totalLen);
            float[][] fbankFrames;
            int consumedSamples;
            int remainderLen;
            try
            {
                Span<float> combined = rented.AsSpan(0, totalLen);
                _fbankRemainder.AsSpan(0, _fbankRemainderLen).CopyTo(combined);
                for (int i = 0; i < audioData.Length; i++)
                    combined[_fbankRemainderLen + i] = audioData[i] * 32768f;

                fbankFrames = _fbank.Extract(combined, out consumedSamples);
                remainderLen = totalLen - consumedSamples;

                int numFrames = fbankFrames.Length;
                if (numFrames == 0)
                {
                    AnchorIfNeeded(in segment);
                    _expectedNextSample = segment.EndSampleExclusive;
                    combined.Slice(0, remainderLen).CopyTo(_fbankRemainder);
                    _fbankRemainderLen = remainderLen;
                    return;
                }

                // 2) Apply CMVN: (fbank - means) * inv_std.
                for (int i = 0; i < numFrames; i++)
                {
                    float[] row = fbankFrames[i];
                    for (int j = 0; j < row.Length; j++)
                        row[j] = (row[j] - _cmvnMeans[j]) * _cmvnInvStd[j];
                }

                // 3) Batch ONNX inference before committing timeline/remainder state so runner failures never desync coordinates.
                if (_onnx is null)
                    throw new InvalidOperationException("VAD ONNX runner is not initialized.");

                float[] probs = _onnx.Run(fbankFrames);
                if (probs.Length != numFrames)
                {
                    var aligned = new float[numFrames];
                    int copyLen = Math.Min(numFrames, probs.Length);
                    Array.Copy(probs, probs.Length - copyLen, aligned, numFrames - copyLen, copyLen);
                    probs = aligned;
                }

                // Commit remainder and timeline only after inference succeeded.
                AnchorIfNeeded(in segment);
                _expectedNextSample = segment.EndSampleExclusive;
                if (remainderLen > 0)
                    combined.Slice(consumedSamples, remainderLen).CopyTo(_fbankRemainder);
                _fbankRemainderLen = remainderLen;

                // 4) Drive unified smoother and speech state machine frame by frame.
                long resetVersion = _resetVersion;
                _inPredict = true;
                try
                {
                    for (int i = 0; i < numFrames; i++)
                    {
                        if (_disposed || _resetVersion != resetVersion)
                            return;

                        long globalFrameIdx = ++_extractedFrameCount;
                        AudioSegment frameSegment = FrameToSegment(globalFrameIdx);
                        VadProbabilityObservation observation = ObserveProbability(probs[i], globalFrameIdx, in frameSegment);

                        bool speechSubscribedNow = OnSpeaking is not null || OnSpeechStarted is not null || OnSpeechEnded is not null;
                        if (speechSubscribedNow)
                        {
                            VadEvent? evt = ProcessFrame(globalFrameIdx, observation.IsSpeech);
                            RaiseProbability(in observation);
                            if (_disposed || _resetVersion != resetVersion)
                                return;

                            if (evt.HasValue)
                            {
                                HandleEvent(evt.Value, resetVersion);
                                if (_disposed || _resetVersion != resetVersion)
                                    return;
                            }
                        }
                        else
                        {
                            ResetSpeechStateLocked(frameSegment.EndSampleExclusive);
                            RaiseProbability(in observation);
                        }
                    }

                    // 5) Flush any remaining active speech frames produced in this Predict call.
                    bool speechStillSubscribed = OnSpeaking is not null || OnSpeechStarted is not null || OnSpeechEnded is not null;
                    if (!_disposed && _resetVersion == resetVersion && speechStillSubscribed && _isEmittingSpeech && _lastEmittedFrame < _extractedFrameCount)
                    {
                        long endSample = checked(_originSample + _extractedFrameCount * KaldiFbankExtractor.FrameShift);
                        var midChunk = new AudioSegment(_streamEpoch, _lastEmittedEndSample, endSample);
                        var fullSpeech = new AudioSegment(_streamEpoch, _currentSpeechStartSample, endSample);
                        _lastEmittedFrame = _extractedFrameCount;
                        _lastEmittedEndSample = endSample;
                        var args = new VadSpeechEventArgs(VadSpeechEventKind.Speaking, fullSpeech, midChunk, SamplesToDuration(fullSpeech.Length));
                        OnSpeaking?.Invoke(this, args);
                    }
                }
                finally
                {
                    _inPredict = false;
                }
            }
            finally
            {
                ArrayPool<float>.Shared.Return(rented);
            }
        }
    }

    public void Reset()
    {
        lock (_lock)
        {
            ObjectDisposedException.ThrowIf(_disposed, nameof(FireRedVoiceActivityDetectService));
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
            _onnx?.Dispose();
            _onnx = null;
            _disposed = true;
        }
    }

    private void AnchorIfNeeded(in AudioSegment segment)
    {
        if (_hasTimeline)
            return;

        _hasTimeline = true;
        _streamEpoch = segment.StreamEpoch;
        _originSample = segment.StartSample;
        _minAllowedSpeechStart = segment.StartSample;
    }

    private VadEvent? ProcessFrame(long globalFrameIdx, bool isSpeech)
    {
        if (_hitMaxSpeech)
        {
            _hitMaxSpeech = false;
            if (isSpeech)
            {
                _lastSpeechStartFrame = globalFrameIdx;
                _state = VadState.Speech;
                _speechCnt = 1;
                _silenceCnt = 0;
                return new VadEvent(VadEventType.SpeechStart, globalFrameIdx, globalFrameIdx);
            }

            _state = VadState.Silence;
            _speechCnt = 0;
            _silenceCnt = 1;
            return null;
        }

        VadEvent? evt = null;
        switch (_state)
        {
            case VadState.Silence:
                if (isSpeech)
                {
                    _speechCnt = 1;
                    if (_speechCnt >= _options.MinSpeechFrame)
                    {
                        _state = VadState.Speech;
                        long start = Math.Max(1L, globalFrameIdx - _speechCnt + 1 - _padStartFrame);
                        if (_lastSpeechEndFrame + 1 > start)
                            start = _lastSpeechEndFrame + 1;
                        _lastSpeechStartFrame = start;
                        _silenceCnt = 0;
                        evt = new VadEvent(VadEventType.SpeechStart, start, globalFrameIdx);
                    }
                    else
                    {
                        _state = VadState.PossibleSpeech;
                    }
                }
                else
                {
                    _silenceCnt++;
                    _speechCnt = 0;
                }
                break;

            case VadState.PossibleSpeech:
                if (isSpeech)
                {
                    _speechCnt++;
                    if (_speechCnt >= _options.MinSpeechFrame)
                    {
                        _state = VadState.Speech;
                        long start = Math.Max(1L, globalFrameIdx - _speechCnt + 1 - _padStartFrame);
                        if (_lastSpeechEndFrame + 1 > start)
                            start = _lastSpeechEndFrame + 1;
                        _lastSpeechStartFrame = start;
                        _silenceCnt = 0;
                        evt = new VadEvent(VadEventType.SpeechStart, start, globalFrameIdx);
                    }
                }
                else
                {
                    _state = VadState.Silence;
                    _silenceCnt = 1;
                    _speechCnt = 0;
                }
                break;

            case VadState.Speech:
                _speechCnt++;
                if (isSpeech)
                {
                    _silenceCnt = 0;
                    if (_options.MaxSpeechFrame > 0 && _speechCnt >= _options.MaxSpeechFrame)
                        evt = ForceEndAtFrame(globalFrameIdx);
                }
                else
                {
                    _state = VadState.PossibleSilence;
                    _silenceCnt = 1;
                }
                break;

            case VadState.PossibleSilence:
                _speechCnt++;
                if (isSpeech)
                {
                    _state = VadState.Speech;
                    _silenceCnt = 0;
                    if (_options.MaxSpeechFrame > 0 && _speechCnt >= _options.MaxSpeechFrame)
                        evt = ForceEndAtFrame(globalFrameIdx);
                }
                else
                {
                    _silenceCnt++;
                    if (_silenceCnt >= _options.MinSilenceFrame)
                    {
                        _state = VadState.Silence;
                        evt = new VadEvent(VadEventType.SpeechEnd, _lastSpeechStartFrame, globalFrameIdx);
                        _lastSpeechEndFrame = globalFrameIdx;
                        _lastSpeechStartFrame = -1;
                        _speechCnt = 0;
                    }
                }
                break;
        }

        return evt;
    }

    private VadEvent ForceEndAtFrame(long globalFrameIdx)
    {
        _hitMaxSpeech = true;
        _state = VadState.Silence;
        _speechCnt = 0;
        var evt = new VadEvent(VadEventType.SpeechEnd, _lastSpeechStartFrame, globalFrameIdx);
        _lastSpeechEndFrame = globalFrameIdx;
        _lastSpeechStartFrame = -1;
        return evt;
    }

    private VadProbabilityObservation ObserveProbability(float rawProb, long frameIndex, in AudioSegment frameSegment)
    {
        if (!float.IsFinite(rawProb))
            rawProb = 0f;
        rawProb = Math.Clamp(rawProb, 0f, 1f);

        _smoothWindow.Enqueue(rawProb);
        _smoothSum += rawProb;
        if (_smoothWindow.Count > _options.SmoothWindowSize)
            _smoothSum -= _smoothWindow.Dequeue();

        float smoothed = _smoothSum / _smoothWindow.Count;
        bool isSpeech = smoothed >= _options.SpeechThreshold;
        return new VadProbabilityObservation(rawProb, smoothed, isSpeech, frameIndex, frameSegment);
    }

    private void RaiseProbability(in VadProbabilityObservation observation)
    {
        EventHandler<VadProbabilityEventArgs>? handler = OnProbability;
        if (handler is null)
            return;

        var timestamp = TimeSpan.FromMilliseconds((observation.FrameIndex - 1) * KaldiFbankExtractor.FrameShiftMs);
        var frameDuration = TimeSpan.FromMilliseconds(KaldiFbankExtractor.FrameShiftMs);
        handler.Invoke(this, new VadProbabilityEventArgs(
            observation.Probability,
            observation.SmoothedProbability,
            observation.IsSpeech,
            observation.FrameIndex,
            timestamp,
            frameDuration,
            observation.Segment));
    }

    private void HandleEvent(VadEvent evt, long resetVersion)
    {
        switch (evt.Type)
        {
            case VadEventType.SpeechStart:
            {
                long startF = Math.Max(1L, evt.StartFrame);
                long endF = evt.EndFrame;
                long rawStart = checked(_originSample + (startF - 1) * KaldiFbankExtractor.FrameShift);
                long detectionEnd = checked(_originSample + endF * KaldiFbankExtractor.FrameShift);
                long prePadStart = Math.Max(_originSample, detectionEnd - _preSpeechPaddingSamples);
                long speechStart = Math.Max(_minAllowedSpeechStart, Math.Min(rawStart, prePadStart));

                _currentSpeechStartSample = speechStart;
                _isEmittingSpeech = true;
                _lastEmittedFrame = endF;
                _lastEmittedEndSample = detectionEnd;

                var speechSeg = new AudioSegment(_streamEpoch, speechStart, detectionEnd);
                TimeSpan duration = SamplesToDuration(speechSeg.Length);
                OnSpeechStarted?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.SpeechStarted, speechSeg, speechSeg, duration));
                if (_disposed || _resetVersion != resetVersion)
                    return;

                OnSpeaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, speechSeg, speechSeg, duration));
                break;
            }
            case VadEventType.SpeechEnd:
            {
                if (!_isEmittingSpeech)
                    break;

                long endF = evt.EndFrame;
                long endSample = checked(_originSample + endF * KaldiFbankExtractor.FrameShift);
                if (_lastEmittedFrame < endF)
                {
                    var tailChunk = new AudioSegment(_streamEpoch, _lastEmittedEndSample, endSample);
                    var fullSpeech = new AudioSegment(_streamEpoch, _currentSpeechStartSample, endSample);
                    _lastEmittedFrame = endF;
                    _lastEmittedEndSample = endSample;
                    OnSpeaking?.Invoke(this, new VadSpeechEventArgs(VadSpeechEventKind.Speaking, fullSpeech, tailChunk, SamplesToDuration(fullSpeech.Length)));
                    if (_disposed || _resetVersion != resetVersion)
                        return;
                }

                var endedSpeech = new AudioSegment(_streamEpoch, _currentSpeechStartSample, endSample);
                _isEmittingSpeech = false;
                _lastEmittedFrame = 0;
                _lastEmittedEndSample = 0;
                _minAllowedSpeechStart = endSample;
                var endedArgs = new VadSpeechEventArgs(VadSpeechEventKind.SpeechEnded, endedSpeech, AudioSegment.Empty, SamplesToDuration(endedSpeech.Length));
                OnSpeechEnded?.Invoke(this, endedArgs);
                break;
            }
        }
    }

    private AudioSegment FrameToSegment(long globalFrameIdx)
    {
        long start = checked(_originSample + (globalFrameIdx - 1) * KaldiFbankExtractor.FrameShift);
        return new AudioSegment(_streamEpoch, start, checked(start + KaldiFbankExtractor.FrameShift));
    }

    private TimeSpan SamplesToDuration(long sampleCount) => TimeSpan.FromSeconds(sampleCount / (double)_options.SampleRate);

    private void ResetSpeechStateLocked(long nextAllowedSpeechStart)
    {
        if (_state == VadState.Silence && !_isEmittingSpeech && !_hitMaxSpeech && _speechCnt == 0)
            return;

        _state = VadState.Silence;
        _speechCnt = 0;
        _silenceCnt = 0;
        _hitMaxSpeech = false;
        _lastSpeechStartFrame = -1;
        _lastSpeechEndFrame = _extractedFrameCount;
        _isEmittingSpeech = false;
        _currentSpeechStartSample = 0;
        _lastEmittedFrame = 0;
        _lastEmittedEndSample = 0;
        _minAllowedSpeechStart = Math.Max(_minAllowedSpeechStart, nextAllowedSpeechStart);
    }

    private void ResetLocked()
    {
        _resetVersion++;
        _hasTimeline = false;
        _streamEpoch = 0;
        _originSample = 0;
        _expectedNextSample = 0;
        _minAllowedSpeechStart = 0;

        _state = VadState.Silence;
        _extractedFrameCount = 0;
        _smoothWindow.Clear();
        _smoothSum = 0f;
        _speechCnt = 0;
        _silenceCnt = 0;
        _hitMaxSpeech = false;
        _lastSpeechStartFrame = -1;
        _lastSpeechEndFrame = 0;

        _fbankRemainderLen = 0;
        _isEmittingSpeech = false;
        _currentSpeechStartSample = 0;
        _lastEmittedFrame = 0;
        _lastEmittedEndSample = 0;

        _onnx?.ResetCaches();
    }
}
