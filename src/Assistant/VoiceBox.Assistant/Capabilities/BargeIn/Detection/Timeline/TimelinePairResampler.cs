using System.Numerics;
using System.Runtime.InteropServices;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Timeline;

/// <summary>
/// 有状态 16 kHz 单声道双路（mic/render）重采样器。
/// 16 kHz 单声道有限值快路径直接通过 <see cref="ITimelinePairChunkSink"/> 零拷贝批量递送，
/// 非 16 kHz/多声道或含非有限值时通过调用方预分配 Span 分批刷新，保持零堆分配与比特级一致。
/// </summary>
internal sealed class TimelinePairResampler
{
    private uint _sampleRate;
    private uint _channels;
    private long _inputPosition;
    private long _nextOutputSample;
    private float _previousMicrophone;
    private float _previousRender;
    private bool _hasPrevious;

    public void AppendPairs(
        ReadOnlySpan<float> microphone,
        ReadOnlySpan<float> render,
        uint channels,
        uint sampleRate,
        Span<float> micScratch,
        Span<float> renderScratch,
        ITimelinePairChunkSink sink)
    {
        ArgumentNullException.ThrowIfNull(sink);
        if (channels == 0 || sampleRate == 0 || microphone.Length != render.Length || microphone.Length % channels != 0)
            throw new ArgumentException("Duplex signals must have matching interleaved frames.");
        if (micScratch.IsEmpty || renderScratch.IsEmpty)
            throw new ArgumentException("Scratch spans must be non-empty.");
        if (_sampleRate != 0 && (_sampleRate != sampleRate || _channels != channels))
            throw new InvalidOperationException("The resampler must be reset before changing input format.");
        if (_sampleRate == 0)
        {
            _sampleRate = sampleRate;
            _channels = channels;
        }

        int frameCount = microphone.Length / (int)channels;
        long inputEnd = checked(_inputPosition + frameCount);
        int batchCap = Math.Min(micScratch.Length, renderScratch.Length);

        if (sampleRate == 16000 && channels == 1)
        {
            if (frameCount > 0)
            {
                if (AllFinite(microphone) && AllFinite(render))
                {
                    sink.OnResampledPairChunk(microphone, render);
                }
                else
                {
                    int offset = 0;
                    while (offset < frameCount)
                    {
                        int chunk = Math.Min(batchCap, frameCount - offset);
                        for (int i = 0; i < chunk; i++)
                        {
                            float mic = microphone[offset + i];
                            float ren = render[offset + i];
                            micScratch[i] = float.IsFinite(mic) ? mic : 0f;
                            renderScratch[i] = float.IsFinite(ren) ? ren : 0f;
                        }
                        sink.OnResampledPairChunk(micScratch.Slice(0, chunk), renderScratch.Slice(0, chunk));
                        offset += chunk;
                    }
                }
            }

            _nextOutputSample = inputEnd;
            _inputPosition = inputEnd;
            return;
        }

        double sourceStep = (double)sampleRate / 16000.0;
        int filled = 0;
        while (true)
        {
            double outputPosition = _nextOutputSample * sourceStep;
            if (outputPosition + 1.0 >= (double)inputEnd)
                break;

            long baseFrame = (long)Math.Floor(outputPosition);
            double fraction = outputPosition - (double)baseFrame;
            float mic0 = Read(microphone, baseFrame, _inputPosition, channels, _previousMicrophone, _hasPrevious);
            float ren0 = Read(render, baseFrame, _inputPosition, channels, _previousRender, _hasPrevious);
            float mic1 = Read(microphone, baseFrame + 1, _inputPosition, channels, 0f, hasPrevious: false);
            float ren1 = Read(render, baseFrame + 1, _inputPosition, channels, 0f, hasPrevious: false);
            micScratch[filled] = mic0 + (mic1 - mic0) * (float)fraction;
            renderScratch[filled] = ren0 + (ren1 - ren0) * (float)fraction;
            filled++;
            _nextOutputSample = checked(_nextOutputSample + 1);

            if (filled == batchCap)
            {
                sink.OnResampledPairChunk(micScratch.Slice(0, filled), renderScratch.Slice(0, filled));
                filled = 0;
            }
        }

        if (filled > 0)
            sink.OnResampledPairChunk(micScratch.Slice(0, filled), renderScratch.Slice(0, filled));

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
        _nextOutputSample = 0L;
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

    private static bool AllFinite(ReadOnlySpan<float> samples)
    {
        ReadOnlySpan<int> bits = MemoryMarshal.Cast<float, int>(samples);
        int i = 0;
        if (Vector.IsHardwareAccelerated && bits.Length >= Vector<int>.Count)
        {
            int step = Vector<int>.Count;
            Vector<int> expMask = new(0x7F800000);
            int limit = bits.Length - step;
            for (; i <= limit; i += step)
            {
                Vector<int> v = new(bits.Slice(i, step));
                if (Vector.EqualsAny(v & expMask, expMask))
                    return false;
            }
        }
        for (; i < bits.Length; i++)
        {
            if ((bits[i] & 0x7F800000) == 0x7F800000)
                return false;
        }
        return true;
    }
}
