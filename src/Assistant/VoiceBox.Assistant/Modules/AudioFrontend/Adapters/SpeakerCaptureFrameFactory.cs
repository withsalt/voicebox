using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Modules.AudioFrontend.Adapters;

/// <summary>
/// Builds identity frames from the duplex callback without allocating per frame. The descriptor is
/// frozen at Build time so the fingerprint string is shared by every frame.
/// </summary>
internal sealed class SpeakerCaptureFrameFactory
{
    private readonly SpeakerCaptureDescriptor _descriptor;

    public SpeakerCaptureFrameFactory(SpeakerCaptureDescriptor descriptor)
        => _descriptor = descriptor ?? throw new ArgumentNullException(nameof(descriptor));

    /// <summary>
    /// Slices the after-processor signal of a duplex frame onto its own source timeline. Returns
    /// false when the provider exposed no valid after-AEC timeline for this callback.
    /// </summary>
    public bool TryCreate(in DuplexAudioFrame frame, out SpeakerCaptureFrame identity)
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
        identity = new SpeakerCaptureFrame(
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
