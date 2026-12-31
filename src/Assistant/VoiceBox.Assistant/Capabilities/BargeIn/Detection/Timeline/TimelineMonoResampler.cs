using System.Numerics;
using System.Runtime.InteropServices;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Timeline;

/// <summary>
/// 将带源时间轴的缓冲处理器输出重采样为 16 kHz 单声道并保留其精确源位置。
/// 提供非异常 <see cref="TryAppend"/> 路径以供检测器在 post-AEC 单独时间轴跳变时局部自愈（BUG-07）。
/// </summary>
internal sealed class TimelineMonoResampler
{
    private uint _sampleRate;
    private uint _channels;
    private long _streamEpoch;
    private long _originSample;
    private long _expectedSourceFrame;
    private long _nextTargetSample;
    private float _previous;
    private bool _configured;
    private bool _hasPrevious;

    public TimelineAppendStatus TryAppend(
        in CaptureSignalTimeline timeline,
        ReadOnlyMemory<float> buffer,
        uint sampleRate,
        uint channels,
        long originSample,
        long streamEpoch,
        BoundedFractionalRenderBuffer destination)
    {
        ArgumentNullException.ThrowIfNull(destination);
        if (!timeline.IsValid || timeline.SampleCount <= 0)
            return TimelineAppendStatus.Empty;
        if (sampleRate == 0 || channels == 0 || originSample < 0 || streamEpoch <= 0)
            throw new ArgumentOutOfRangeException(nameof(timeline), "Audio timeline format is invalid.");
        if (timeline.SourceRange.StreamEpoch != streamEpoch
            || timeline.SourceRange.StartSample % channels != 0
            || timeline.SourceRange.EndSampleExclusive % channels != 0
            || timeline.SampleCount % channels != 0
            || originSample % channels != 0)
        {
            return TimelineAppendStatus.Discontinuous;
        }

        ReadOnlyMemory<float> valid = timeline.Slice(buffer);
        if (valid.IsEmpty)
            return TimelineAppendStatus.Empty;

        long sourceStartFrame = timeline.SourceRange.StartSample / channels;
        long sourceEndFrame = timeline.SourceRange.EndSampleExclusive / channels;
        long originFrame = originSample / channels;
        if (sourceEndFrame <= sourceStartFrame)
            return TimelineAppendStatus.Discontinuous;

        if (!_configured)
        {
            _sampleRate = sampleRate;
            _channels = channels;
            _streamEpoch = streamEpoch;
            _originSample = originSample;
            _expectedSourceFrame = sourceStartFrame;
            long nextTargetSample = Math.Max(0, checked((long)Math.Ceiling((sourceStartFrame - originFrame) * 16000.0 / sampleRate)));
            if (sampleRate != 16000 || channels != 1)
            {
                double initSourceStep = sampleRate / 16000.0;
                while ((long)Math.Floor(originFrame + nextTargetSample * initSourceStep) < sourceStartFrame)
                    nextTargetSample = checked(nextTargetSample + 1);
            }
            _nextTargetSample = nextTargetSample;
            _configured = true;
        }
        else if (_sampleRate != sampleRate
            || _channels != channels
            || _streamEpoch != streamEpoch
            || _originSample != originSample
            || sourceStartFrame != _expectedSourceFrame)
        {
            return TimelineAppendStatus.Discontinuous;
        }

        ReadOnlySpan<float> validSpan = valid.Span;
        if (sampleRate == 16000 && channels == 1)
        {
            long targetSourceFrame = checked(originFrame + _nextTargetSample);
            if (targetSourceFrame < sourceEndFrame)
            {
                int startIdx = checked((int)(targetSourceFrame - sourceStartFrame));
                int take = checked((int)(sourceEndFrame - targetSourceFrame));
                ReadOnlySpan<float> slice = validSpan.Slice(startIdx, take);
                if (AllFinite(slice))
                {
                    destination.Append(slice, _nextTargetSample);
                }
                else
                {
                    for (int i = 0; i < take; i++)
                    {
                        float s = slice[i];
                        destination.Append(float.IsFinite(s) ? s : 0f, checked(_nextTargetSample + i));
                    }
                }
                _nextTargetSample = checked(_nextTargetSample + take);
            }

            _expectedSourceFrame = sourceEndFrame;
            return TimelineAppendStatus.Appended;
        }

        double sourceStep = sampleRate / 16000.0;
        while (true)
        {
            double sourcePosition = originFrame + _nextTargetSample * sourceStep;
            if (sourcePosition + 1.0 >= sourceEndFrame)
                break;

            long firstFrame = (long)Math.Floor(sourcePosition);
            double fraction = sourcePosition - firstFrame;
            float first = ReadMono(validSpan, firstFrame, sourceStartFrame, channels);
            float second = ReadMono(validSpan, checked(firstFrame + 1), sourceStartFrame, channels);
            destination.Append(first + (second - first) * (float)fraction, _nextTargetSample);
            _nextTargetSample = checked(_nextTargetSample + 1);
        }

        _previous = ReadMono(validSpan, sourceEndFrame - 1, sourceStartFrame, channels);
        _hasPrevious = true;
        _expectedSourceFrame = sourceEndFrame;
        return TimelineAppendStatus.Appended;
    }

    public void Append(
        in CaptureSignalTimeline timeline,
        ReadOnlyMemory<float> buffer,
        uint sampleRate,
        uint channels,
        long originSample,
        long streamEpoch,
        BoundedFractionalRenderBuffer destination)
    {
        TimelineAppendStatus status = TryAppend(in timeline, buffer, sampleRate, channels, originSample, streamEpoch, destination);
        if (status == TimelineAppendStatus.Discontinuous)
            throw new InvalidOperationException("Buffered audio timeline is discontinuous or misaligned.");
    }

    public void Reset()
    {
        _sampleRate = 0;
        _channels = 0;
        _streamEpoch = 0;
        _originSample = 0;
        _expectedSourceFrame = 0;
        _nextTargetSample = 0;
        _previous = 0;
        _configured = false;
        _hasPrevious = false;
    }

    private float ReadMono(ReadOnlySpan<float> samples, long frame, long sourceStartFrame, uint channels)
    {
        if (frame == sourceStartFrame - 1 && _hasPrevious)
            return _previous;
        long relativeFrame = frame - sourceStartFrame;
        if (relativeFrame < 0 || relativeFrame >= samples.Length / channels)
            throw new InvalidOperationException("Render-aware resampler requested a sample outside the timeline.");

        int offset = checked((int)(relativeFrame * channels));
        if (channels == 1)
        {
            float mono = samples[offset];
            return float.IsFinite(mono) ? mono : 0f;
        }

        double sum = 0;
        for (int channel = 0; channel < channels; channel++)
        {
            float sample = samples[offset + channel];
            if (float.IsFinite(sample))
                sum += sample;
        }

        return (float)(sum / channels);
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
