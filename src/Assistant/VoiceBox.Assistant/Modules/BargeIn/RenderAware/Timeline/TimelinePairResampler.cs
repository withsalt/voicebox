namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Timeline;

/// <summary>
/// Stateful mono pair resampler for microphone/render evidence. Stream-local; reset on format,
/// epoch, or discontinuity changes.
/// </summary>
internal sealed class TimelinePairResampler
{
    internal delegate void ResampledPairHandler(float microphone, float render);

    private uint _sampleRate;
    private uint _channels;
    private long _inputPosition;
    private double _nextOutputPosition;
    private float _previousMicrophone;
    private float _previousRender;
    private bool _hasPrevious;

    public void Append(ReadOnlySpan<float> microphone, ReadOnlySpan<float> render, uint channels, uint sampleRate, ResampledPairHandler handler)
    {
        if (channels == 0 || sampleRate == 0 || microphone.Length != render.Length || microphone.Length % channels != 0)
            throw new ArgumentException("Duplex signals must have matching interleaved frames.");
        if (_sampleRate != 0 && (_sampleRate != sampleRate || _channels != channels))
            throw new InvalidOperationException("The resampler must be reset before changing input format.");
        if (_sampleRate == 0)
        {
            _sampleRate = sampleRate;
            _channels = channels;
        }

        int frameCount = microphone.Length / (int)channels;
        long inputEnd = checked(_inputPosition + frameCount);
        if (sampleRate == 16000 && channels == 1)
        {
            if (frameCount > 0)
            {
                long nextPos = (long)_nextOutputPosition;
                if (nextPos == _inputPosition - 1 && _hasPrevious)
                {
                    handler(_previousMicrophone, _previousRender);
                    nextPos = _inputPosition;
                }

                int emitCount = frameCount - 1;
                int startIdx = checked((int)(nextPos - _inputPosition));
                for (int i = startIdx; i < emitCount; i++)
                {
                    float mic = microphone[i];
                    float ren = render[i];
                    handler(float.IsFinite(mic) ? mic : 0f, float.IsFinite(ren) ? ren : 0f);
                }

                if (startIdx < emitCount)
                    nextPos = checked(_inputPosition + emitCount);
                _nextOutputPosition = nextPos;

                float lastMic = microphone[frameCount - 1];
                float lastRen = render[frameCount - 1];
                _previousMicrophone = float.IsFinite(lastMic) ? lastMic : 0f;
                _previousRender = float.IsFinite(lastRen) ? lastRen : 0f;
                _hasPrevious = true;
            }

            _inputPosition = inputEnd;
            return;
        }

        double sourceStep = (double)sampleRate / 16000.0;
        while (_nextOutputPosition + 1.0 < (double)inputEnd)
        {
            long baseFrame = (long)Math.Floor(_nextOutputPosition);
            double fraction = _nextOutputPosition - (double)baseFrame;
            float mic0 = Read(microphone, baseFrame, _inputPosition, channels, _previousMicrophone, _hasPrevious);
            float ren0 = Read(render, baseFrame, _inputPosition, channels, _previousRender, _hasPrevious);
            float mic1 = Read(microphone, baseFrame + 1, _inputPosition, channels, 0f, hasPrevious: false);
            float ren1 = Read(render, baseFrame + 1, _inputPosition, channels, 0f, hasPrevious: false);
            handler(mic0 + (mic1 - mic0) * (float)fraction, ren0 + (ren1 - ren0) * (float)fraction);
            _nextOutputPosition += sourceStep;
        }

        if (frameCount > 0)
        {
            _previousMicrophone = Mix(microphone, frameCount - 1, channels);
            _previousRender = Mix(render, frameCount - 1, channels);
            _hasPrevious = true;
        }

        _inputPosition = inputEnd;
    }

    public void Reset()
    {
        _sampleRate = 0u;
        _channels = 0u;
        _inputPosition = 0L;
        _nextOutputPosition = 0.0;
        _previousMicrophone = 0f;
        _previousRender = 0f;
        _hasPrevious = false;
    }

    private static float Read(ReadOnlySpan<float> samples, long position, long inputStart, uint channels, float previous, bool hasPrevious)
    {
        if (position == inputStart - 1 && hasPrevious)
            return previous;

        int frameIndex = checked((int)(position - inputStart));
        return Mix(samples, frameIndex, channels);
    }

    private static float Mix(ReadOnlySpan<float> samples, int frameIndex, uint channels)
    {
        if (channels == 1)
        {
            float mono = samples[frameIndex];
            return float.IsFinite(mono) ? mono : 0f;
        }

        int baseOffset = checked(frameIndex * (int)channels);
        double sum = 0.0;
        for (int i = 0; i < channels; i++)
        {
            float sample = samples[baseOffset + i];
            sum += (double)(float.IsFinite(sample) ? sample : 0f);
        }

        return (float)(sum / (double)channels);
    }
}
