using System.Numerics;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;

/// <summary>
/// 在双工回调热路径上零分配构建 <see cref="IdentityCaptureFrame"/>。
/// 描述符在组合期冻结，所有帧共享同一指纹字符串引用。
/// </summary>
internal sealed class IdentityCaptureFrameFactory(IdentityCaptureDescriptor descriptor)
{
    private readonly IdentityCaptureDescriptor _descriptor = descriptor ?? throw new ArgumentNullException(nameof(descriptor));

    /// <summary>提取双工帧的 post-AEC 有效样本及其独立源时间轴；无有效时间轴时返回 false。</summary>
    public bool TryCreate(in DuplexAudioFrame frame, out IdentityCaptureFrame identity)
    {
        CaptureSignalTimeline timeline = frame.CaptureAfterAecTimeline;
        ReadOnlyMemory<float> audio = frame.CaptureAfterAecValid;
        if (!timeline.IsValid || audio.IsEmpty || timeline.SourceRange.Length != audio.Length)
        {
            identity = default;
            return false;
        }

        ReadOnlyMemory<float> render = frame.RenderReference;
        float renderRms = ComputeRms(render.Span);
        identity = new IdentityCaptureFrame(
            timeline.SourceRange,
            frame.SampleRate,
            frame.Channels,
            audio,
            frame.HasDiscontinuity,
            _descriptor.FrontendFingerprint,
            render,
            renderRms);
        return true;
    }

    private static float ComputeRms(ReadOnlySpan<float> samples)
    {
        if (samples.IsEmpty)
            return 0f;

        double energy = 0;
        int i = 0;
        if (Vector.IsHardwareAccelerated && samples.Length >= Vector<float>.Count)
        {
            Vector<double> accLo = Vector<double>.Zero;
            Vector<double> accHi = Vector<double>.Zero;
            int step = Vector<float>.Count;
            int limit = samples.Length - step;
            for (; i <= limit; i += step)
            {
                Vector<float> v = new(samples.Slice(i, step));
                Vector.Widen(v, out Vector<double> lo, out Vector<double> hi);
                accLo += lo * lo;
                accHi += hi * hi;
            }
            energy = Vector.Sum(accLo + accHi);
        }

        for (; i < samples.Length; i++)
        {
            double value = samples[i];
            energy += value * value;
        }

        if (double.IsFinite(energy))
            return (float)Math.Sqrt(energy / samples.Length);

        return ComputeRmsSkippingNonFinite(samples);
    }

    private static float ComputeRmsSkippingNonFinite(ReadOnlySpan<float> samples)
    {
        double energy = 0;
        int count = 0;
        for (int i = 0; i < samples.Length; i++)
        {
            float value = samples[i];
            if (float.IsFinite(value))
            {
                energy += (double)value * value;
                count++;
            }
        }
        return count > 0 ? (float)Math.Sqrt(energy / count) : 0f;
    }
}
