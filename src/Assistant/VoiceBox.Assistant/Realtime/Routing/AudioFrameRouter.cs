using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Realtime.Buffering;
using VoiceBox.Assistant.Runtime.Pipelines;
using VoiceBox.Core.Services.AudioService.Buffering;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Realtime.Routing;

/// <summary>
/// Static, typed data-plane fan-out and sole writer of <see cref="AudioBuffer.Processed"/>.
/// Frames never enter the control ingress or Kernel; processed capture audio lands once in
/// <see cref="AudioBuffer.Processed"/> before forwarding its <see cref="AudioWriteResult"/>
/// downstream, while duplex frames continue directly to speaker identity and render-aware DTD sinks.
/// </summary>
internal sealed class AudioFrameRouter
{
    private readonly AudioBuffer _audioBuffer;
    private readonly CaptureConversationPipeline _capturePipeline;
    private readonly RenderReferencePipeline[] _renderReference;
    private readonly ISpeakerCaptureFrameSink[] _speakerCapture;
    private readonly SpeakerCaptureFrameFactory? _speakerFrames;

    public AudioFrameRouter(
        AudioBuffer audioBuffer,
        CaptureConversationPipeline capturePipeline,
        IReadOnlyList<RenderReferencePipeline>? renderReference = null,
        IReadOnlyList<ISpeakerCaptureFrameSink>? speakerCapture = null,
        SpeakerCaptureFrameFactory? speakerFrames = null)
    {
        _audioBuffer = audioBuffer ?? throw new ArgumentNullException(nameof(audioBuffer));
        _capturePipeline = capturePipeline ?? throw new ArgumentNullException(nameof(capturePipeline));
        _renderReference = renderReference is null ? [] : renderReference.ToArray();
        _speakerCapture = speakerCapture is null ? [] : speakerCapture.ToArray();
        if (_speakerCapture.Length > 0 && speakerFrames is null)
            throw new ArgumentException("Speaker capture sinks require the identity tap frame factory.", nameof(speakerFrames));
        _speakerFrames = speakerFrames;
    }

    public bool HasDuplexSinks => _renderReference.Length > 0 || _speakerCapture.Length > 0;

    public void RouteProcessedCapture(in ProcessedCaptureFrame frame)
    {
        ReadOnlySpan<float> audio = frame.Audio.Span;
        if (audio.IsEmpty)
        {
            if (frame.HasDiscontinuity)
                _ = _audioBuffer.Processed.Write(audio, AudioSegment.Empty, hasDiscontinuity: true);
            return;
        }

        CaptureRange sourceRange = frame.SourceRange;
        AudioSegment segment = AudioSegment.From(in sourceRange);
        AudioWriteResult written = _audioBuffer.Processed.Write(audio, in segment, frame.HasDiscontinuity);
        _capturePipeline.OnProcessedCapture(in frame, in written);
    }

    public void RouteDuplexFrame(in DuplexAudioFrame frame)
    {
        ISpeakerCaptureFrameSink[] speakerSinks = _speakerCapture;
        if (speakerSinks.Length > 0 && _speakerFrames!.TryCreate(in frame, out SpeakerCaptureFrame identity))
        {
            for (int i = 0; i < speakerSinks.Length; i++)
                speakerSinks[i].OnSpeakerCapture(in identity);
        }

        RenderReferencePipeline[] sinks = _renderReference;
        for (int i = 0; i < sinks.Length; i++)
            sinks[i].OnRenderReference(in frame);
    }
}
