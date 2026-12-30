using VoiceBox.AEC.DFSMN.Models;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.VadService.Models;

namespace VoiceBox.AEC.DFSMN.Internal;

internal sealed class NearendVadStateMachine
{
    private enum VadState { Silence, PossibleSpeech, Speech, PossibleSilence }
    private enum VadEventType { SpeechStart, SpeechEnd }

    private readonly record struct VadEvent(VadEventType Type, long StartHop, long EndHop);

    private readonly DfsmnVadOptions _options;
    private readonly int _hopSamples;
    private readonly int _sampleRate;
    private readonly int _preSpeechPaddingHops;
    private readonly float[] _smoothRing;
    private int _smoothWrite;
    private int _smoothCount;
    private float _smoothSum;

    private readonly long[] _hopStartRing;
    private long _hopRingWriteHop = 1;
    private long _hopCount;
    private VadState _state = VadState.Silence;
    private int _speechHopCount;
    private int _silenceHopCount;
    private bool _hitMaxSpeech;
    private long _lastSpeechStartHop = -1;
    private long _lastSpeechEndHop;

    private bool _hasTimeline;
    private long _streamEpoch;
    private long _expectedNextSample;
    private bool _hasMinAllowedStart;
    private long _minAllowedSpeechStart;

    private bool _isEmitting;
    private long _currentSpeechStartSample;
    private long _lastEmittedHop;
    private long _lastEmittedEndSample;

    public NearendVadStateMachine(DfsmnVadOptions options, int hopSamples, int sampleRate)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(hopSamples);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(sampleRate);

        _options = options;
        _hopSamples = hopSamples;
        _sampleRate = sampleRate;
        _smoothRing = new float[_options.SmoothWindowHops];

        _preSpeechPaddingHops = (int)Math.Ceiling(_options.PreSpeechPaddingMs / (1000.0 * hopSamples / sampleRate));
        int hopRingCapacity = Math.Max(8, _options.MinSpeechHops + _options.PadStartHops + _preSpeechPaddingHops + 8);
        _hopStartRing = new long[hopRingCapacity];
    }

    public NearendVadProbabilityObservation ObserveProbabilityOnly(float vadProbability, in AudioSegment hopSegment)
    {
        ValidateAndAlignHop(in hopSegment);
        NearendVadProbabilityObservation observation = AdvanceSmoother(vadProbability, in hopSegment);
        RecordHopStart(observation.HopIndex, hopSegment.StartSample);

        // Keep smoothing and hop history continuous, but ensure any previously open speech utterance is cleanly reset.
        ResetSpeechStateOnly(hopSegment.EndSampleExclusive);
        return observation;
    }

    public NearendVadProbabilityObservation ProcessHop(float vadProbability, in AudioSegment hopSegment, List<NearendVadNotification> notifications)
    {
        ArgumentNullException.ThrowIfNull(notifications);
        ValidateAndAlignHop(in hopSegment);

        NearendVadProbabilityObservation observation = AdvanceSmoother(vadProbability, in hopSegment);
        RecordHopStart(observation.HopIndex, hopSegment.StartSample);

        VadEvent? evt = AdvanceSpeechState(observation.IsSpeech);
        if (evt.HasValue)
            HandleEvent(evt.Value, hopSegment.EndSampleExclusive, notifications);

        if (_isEmitting && _lastEmittedHop < _hopCount)
        {
            long speechEnd = hopSegment.EndSampleExclusive;
            var chunk = new AudioSegment(_streamEpoch, _lastEmittedEndSample, speechEnd);
            var fullSpeech = new AudioSegment(_streamEpoch, _currentSpeechStartSample, speechEnd);
            _lastEmittedHop = _hopCount;
            _lastEmittedEndSample = speechEnd;
            notifications.Add(new NearendVadNotification(VadSpeechEventKind.Speaking, fullSpeech, chunk, SamplesToDuration(fullSpeech.Length)));
        }

        return observation;
    }

    public void Reset()
    {
        Array.Clear(_smoothRing);
        _smoothWrite = 0;
        _smoothCount = 0;
        _smoothSum = 0f;

        Array.Clear(_hopStartRing);
        _hopRingWriteHop = 1;
        _hopCount = 0;
        _state = VadState.Silence;
        _speechHopCount = 0;
        _silenceHopCount = 0;
        _hitMaxSpeech = false;
        _lastSpeechStartHop = -1;
        _lastSpeechEndHop = 0;

        _hasTimeline = false;
        _streamEpoch = 0;
        _expectedNextSample = 0;
        _hasMinAllowedStart = false;
        _minAllowedSpeechStart = 0;

        _isEmitting = false;
        _currentSpeechStartSample = 0;
        _lastEmittedHop = 0;
        _lastEmittedEndSample = 0;
    }

    private void ValidateAndAlignHop(in AudioSegment hopSegment)
    {
        if (!hopSegment.IsNonEmpty || hopSegment.Length != _hopSamples)
            throw new ArgumentException($"hopSegment ({hopSegment}) must be valid and have length {_hopSamples}.", nameof(hopSegment));

        if (_hasTimeline && (hopSegment.StreamEpoch != _streamEpoch || hopSegment.StartSample != _expectedNextSample))
            Reset();

        if (!_hasTimeline)
        {
            _hasTimeline = true;
            _streamEpoch = hopSegment.StreamEpoch;
        }
        if (!_hasMinAllowedStart)
        {
            _hasMinAllowedStart = true;
            _minAllowedSpeechStart = hopSegment.StartSample;
        }

        _expectedNextSample = hopSegment.EndSampleExclusive;
    }

    private NearendVadProbabilityObservation AdvanceSmoother(float probability, in AudioSegment hopSegment)
    {
        if (!float.IsFinite(probability))
            probability = 0f;
        probability = Math.Clamp(probability, 0f, 1f);

        _hopCount++;

        if (_smoothCount == _smoothRing.Length)
            _smoothSum -= _smoothRing[_smoothWrite];
        else
            _smoothCount++;

        _smoothRing[_smoothWrite] = probability;
        _smoothSum += probability;
        _smoothWrite = (_smoothWrite + 1) % _smoothRing.Length;

        float smoothed = _smoothSum / _smoothCount;
        bool isSpeech = smoothed >= _options.SpeechThreshold;
        return new NearendVadProbabilityObservation(probability, smoothed, isSpeech, _hopCount, hopSegment);
    }

    private VadEvent? AdvanceSpeechState(bool isSpeech)
    {
        if (_hitMaxSpeech)
        {
            _hitMaxSpeech = false;
            if (isSpeech)
            {
                _lastSpeechStartHop = _hopCount;
                _state = VadState.Speech;
                _speechHopCount = 1;
                _silenceHopCount = 0;
                return new VadEvent(VadEventType.SpeechStart, _hopCount, _hopCount);
            }

            _state = VadState.Silence;
            _speechHopCount = 0;
            _silenceHopCount = 1;
            return null;
        }

        VadEvent? evt = null;
        switch (_state)
        {
            case VadState.Silence:
                if (isSpeech)
                {
                    _speechHopCount = 1;
                    if (_speechHopCount >= _options.MinSpeechHops)
                    {
                        _state = VadState.Speech;
                        int startPaddingHops = _options.PadStartHops + _preSpeechPaddingHops;
                        long start = Math.Max(1L, _hopCount - _speechHopCount + 1 - startPaddingHops);
                        if (_lastSpeechEndHop + 1 > start)
                            start = _lastSpeechEndHop + 1;
                        _lastSpeechStartHop = start;
                        _silenceHopCount = 0;
                        evt = new VadEvent(VadEventType.SpeechStart, start, _hopCount);
                    }
                    else
                    {
                        _state = VadState.PossibleSpeech;
                    }
                }
                else
                {
                    _silenceHopCount++;
                    _speechHopCount = 0;
                }
                break;

            case VadState.PossibleSpeech:
                if (isSpeech)
                {
                    _speechHopCount++;
                    if (_speechHopCount >= _options.MinSpeechHops)
                    {
                        _state = VadState.Speech;
                        int startPaddingHops = _options.PadStartHops + _preSpeechPaddingHops;
                        long start = Math.Max(1L, _hopCount - _speechHopCount + 1 - startPaddingHops);
                        if (_lastSpeechEndHop + 1 > start)
                            start = _lastSpeechEndHop + 1;
                        _lastSpeechStartHop = start;
                        _silenceHopCount = 0;
                        evt = new VadEvent(VadEventType.SpeechStart, start, _hopCount);
                    }
                }
                else
                {
                    _state = VadState.Silence;
                    _silenceHopCount = 1;
                    _speechHopCount = 0;
                }
                break;

            case VadState.Speech:
                _speechHopCount++;
                if (isSpeech)
                {
                    _silenceHopCount = 0;
                    if (_options.MaxSpeechHops > 0 && _speechHopCount >= _options.MaxSpeechHops)
                        evt = ForceEndAtCurrentHop();
                }
                else
                {
                    _state = VadState.PossibleSilence;
                    _silenceHopCount = 1;
                }
                break;

            case VadState.PossibleSilence:
                _speechHopCount++;
                if (isSpeech)
                {
                    _state = VadState.Speech;
                    _silenceHopCount = 0;
                    if (_options.MaxSpeechHops > 0 && _speechHopCount >= _options.MaxSpeechHops)
                        evt = ForceEndAtCurrentHop();
                }
                else
                {
                    _silenceHopCount++;
                    if (_silenceHopCount >= _options.MinSilenceHops)
                    {
                        _state = VadState.Silence;
                        evt = new VadEvent(VadEventType.SpeechEnd, _lastSpeechStartHop, _hopCount);
                        _lastSpeechEndHop = _hopCount;
                        _lastSpeechStartHop = -1;
                        _speechHopCount = 0;
                    }
                }
                break;
        }

        return evt;
    }

    private VadEvent ForceEndAtCurrentHop()
    {
        _hitMaxSpeech = true;
        _state = VadState.Silence;
        _speechHopCount = 0;
        var evt = new VadEvent(VadEventType.SpeechEnd, _lastSpeechStartHop, _hopCount);
        _lastSpeechEndHop = _hopCount;
        _lastSpeechStartHop = -1;
        return evt;
    }

    private void HandleEvent(VadEvent evt, long currentHopEndSample, List<NearendVadNotification> notifications)
    {
        switch (evt.Type)
        {
            case VadEventType.SpeechStart:
            {
                long speechStart = Math.Max(_minAllowedSpeechStart, ResolveHopStartSample(evt.StartHop));
                if (speechStart >= currentHopEndSample)
                    speechStart = currentHopEndSample - _hopSamples;

                _currentSpeechStartSample = speechStart;
                _isEmitting = true;
                _lastEmittedHop = evt.EndHop;
                _lastEmittedEndSample = currentHopEndSample;

                var speechSeg = new AudioSegment(_streamEpoch, speechStart, currentHopEndSample);
                TimeSpan duration = SamplesToDuration(speechSeg.Length);
                notifications.Add(new NearendVadNotification(VadSpeechEventKind.SpeechStarted, speechSeg, speechSeg, duration));
                notifications.Add(new NearendVadNotification(VadSpeechEventKind.Speaking, speechSeg, speechSeg, duration));
                break;
            }
            case VadEventType.SpeechEnd:
            {
                if (!_isEmitting)
                    return;

                if (_lastEmittedHop < evt.EndHop)
                {
                    var tailChunk = new AudioSegment(_streamEpoch, _lastEmittedEndSample, currentHopEndSample);
                    var fullSpeech = new AudioSegment(_streamEpoch, _currentSpeechStartSample, currentHopEndSample);
                    _lastEmittedHop = evt.EndHop;
                    _lastEmittedEndSample = currentHopEndSample;
                    notifications.Add(new NearendVadNotification(VadSpeechEventKind.Speaking, fullSpeech, tailChunk, SamplesToDuration(fullSpeech.Length)));
                }

                var endedSpeech = new AudioSegment(_streamEpoch, _currentSpeechStartSample, currentHopEndSample);
                _isEmitting = false;
                _lastEmittedHop = 0;
                _lastEmittedEndSample = 0;
                _minAllowedSpeechStart = currentHopEndSample;
                TimeSpan endedDuration = SamplesToDuration(endedSpeech.Length);
                notifications.Add(new NearendVadNotification(VadSpeechEventKind.SpeechEnded, endedSpeech, AudioSegment.Empty, endedDuration));
                break;
            }
        }
    }

    private void ResetSpeechStateOnly(long nextAllowedSpeechStart)
    {
        if (_state == VadState.Silence && !_isEmitting && !_hitMaxSpeech && _speechHopCount == 0)
            return;

        _state = VadState.Silence;
        _speechHopCount = 0;
        _silenceHopCount = 0;
        _hitMaxSpeech = false;
        _lastSpeechStartHop = -1;
        _lastSpeechEndHop = _hopCount;
        _isEmitting = false;
        _currentSpeechStartSample = 0;
        _lastEmittedHop = 0;
        _lastEmittedEndSample = 0;
        _minAllowedSpeechStart = Math.Max(_minAllowedSpeechStart, nextAllowedSpeechStart);
    }

    private void RecordHopStart(long hopIndex, long startSample)
    {
        int slot = (int)((hopIndex - 1) % _hopStartRing.Length);
        _hopStartRing[slot] = startSample;
        _hopRingWriteHop = hopIndex + 1;
    }

    private long ResolveHopStartSample(long startHop)
    {
        int writtenCount = (int)Math.Min(_hopRingWriteHop - 1, _hopStartRing.Length);
        long oldestAvailable = Math.Max(1L, _hopRingWriteHop - writtenCount);
        long newestAvailable = _hopRingWriteHop - 1;
        long clamped = Math.Clamp(startHop, oldestAvailable, newestAvailable);
        return _hopStartRing[(int)((clamped - 1) % _hopStartRing.Length)];
    }

    private TimeSpan SamplesToDuration(long sampleCount) => TimeSpan.FromSeconds(sampleCount / (double)_sampleRate);
}
