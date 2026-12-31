using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.CoreDomain.Audio;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.AudioService.Models;

namespace VoiceBox.Assistant.Runtime.AudioPipeline;

/// <summary>
/// 静态强类型数据面扇出器与 <see cref="AudioBuffer.Processed"/> 唯一写者。
/// 双工回调为每个下游汇提供独立异常隔离（修复 BUG-18(①)），避免单个辅助汇异常阻断其余汇（例如 DTD 渲染参考路径）。
/// </summary>
internal sealed class AudioFrameRouter
{
    private readonly AudioBuffer _audioBuffer;
    private readonly CaptureConversationRouter _captureRouter;
    private readonly RenderReferenceRouter[] _renderReference;
    private readonly IIdentityCaptureSink[] _identitySinks;
    private readonly IdentityCaptureFrameFactory? _identityFrames;
    private readonly ILogger _logger;

    public AudioFrameRouter(
        AudioBuffer audioBuffer,
        CaptureConversationRouter captureRouter,
        ILogger logger,
        IReadOnlyList<RenderReferenceRouter>? renderReference = null,
        IReadOnlyList<IIdentityCaptureSink>? identitySinks = null,
        IdentityCaptureFrameFactory? identityFrames = null)
    {
        _audioBuffer = audioBuffer ?? throw new ArgumentNullException(nameof(audioBuffer));
        _captureRouter = captureRouter ?? throw new ArgumentNullException(nameof(captureRouter));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
        _renderReference = renderReference is null ? [] : renderReference.ToArray();
        _identitySinks = identitySinks is null ? [] : identitySinks.ToArray();
        if (_identitySinks.Length > 0 && identityFrames is null)
            throw new ArgumentException("Identity capture sinks require the identity tap frame factory.", nameof(identityFrames));
        _identityFrames = identityFrames;
    }

    public bool HasDuplexSinks => _renderReference.Length > 0 || _identitySinks.Length > 0;

    public void RouteProcessedCapture(in ProcessedCaptureHeader header, ReadOnlySpan<float> audio)
    {
        if (audio.IsEmpty)
        {
            if (header.HasDiscontinuity)
                _ = _audioBuffer.Processed.Write(audio, AudioSegment.Empty, hasDiscontinuity: true);
            return;
        }

        CaptureRange sourceRange = header.SourceRange;
        AudioSegment segment = AudioSegment.From(in sourceRange);
        AudioWriteResult written = _audioBuffer.Processed.Write(audio, in segment, header.HasDiscontinuity);
        _captureRouter.OnProcessedCapture(in header, audio, in written);
    }

    public void RouteDuplexFrame(in DuplexAudioFrame frame)
    {
        IIdentityCaptureSink[] identitySinks = _identitySinks;
        if (identitySinks.Length > 0)
        {
            bool hasIdentity = false;
            IdentityCaptureFrame identity = default;
            try
            {
                hasIdentity = _identityFrames!.TryCreate(in frame, out identity);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "双工身份抽头帧构造异常，已隔离继续执行渲染参考汇。");
            }

            if (hasIdentity)
            {
                for (int i = 0; i < identitySinks.Length; i++)
                {
                    try
                    {
                        identitySinks[i].OnIdentityCapture(in identity);
                    }
                    catch (Exception ex)
                    {
                        _logger.LogWarning(ex, "双工身份抽头汇 #{SinkIndex} 执行异常，已隔离继续执行其余汇。", i);
                    }
                }
            }
        }

        RenderReferenceRouter[] renderSinks = _renderReference;
        for (int i = 0; i < renderSinks.Length; i++)
        {
            try
            {
                renderSinks[i].OnRenderReference(in frame);
            }
            catch (Exception ex)
            {
                _logger.LogWarning(ex, "双工渲染参考汇 #{SinkIndex} 执行异常，已隔离继续执行其余汇。", i);
            }
        }
    }
}
