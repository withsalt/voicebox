using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Configuration;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Estimation;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.DTD.RenderAware;

namespace VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;

internal sealed class RenderAwarePlaybackBargeInDetectorFactory : IPlaybackBargeInDetectorFactory
{
    private readonly VoiceAssistantBargeInOptions _options;
    private readonly BargeInInternalOptions _internalOptions;
    private readonly IAcousticPathDelayEstimatorFactory _delayEstimatorFactory;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly bool _enableSpeakerConditioning;
    private readonly bool _enableLinearAecForSpeaker;

    public RenderAwarePlaybackBargeInDetectorFactory(
        VoiceAssistantBargeInOptions options,
        IAcousticPathDelayEstimatorFactory delayEstimatorFactory,
        ILogger? logger = null,
        TimeProvider? timeProvider = null,
        bool enableSpeakerConditioning = false,
        bool enableLinearAecForSpeaker = false,
        BargeInInternalOptions? internalOptions = null)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _internalOptions = internalOptions ?? new BargeInInternalOptions();
        _delayEstimatorFactory = delayEstimatorFactory ?? throw new ArgumentNullException(nameof(delayEstimatorFactory));
        _logger = logger ?? NullLogger.Instance;
        _timeProvider = timeProvider ?? TimeProvider.System;
        _enableSpeakerConditioning = enableSpeakerConditioning;
        _enableLinearAecForSpeaker = enableLinearAecForSpeaker;
    }

    public IPlaybackBargeInDetector Create()
    {
        IRenderAwareDtdService renderAwareDtdService = CreateDtd();
        IRenderDelayEstimator? renderDelayEstimator = null;
        try
        {
            renderDelayEstimator = CreateDelayEstimator();
            return new RenderAwarePlaybackBargeInDetector(
                _options,
                renderAwareDtdService,
                renderDelayEstimator,
                _logger,
                _timeProvider,
                _enableLinearAecForSpeaker,
                _internalOptions);
        }
        catch
        {
            try { renderDelayEstimator?.Dispose(); } catch { }
            try { renderAwareDtdService.Dispose(); } catch { }
            throw;
        }
    }

    private IRenderAwareDtdService CreateDtd()
    {
        VoiceBox.DTD.RenderAware.Models.RenderAwareDtdOptions modelOptions = BargeInInternalOptions.CloneModel(_options.DtdModel);
        modelOptions.EnableSpeakerConditioning = _enableSpeakerConditioning;
        return new RenderAwareDtdService(modelOptions);
    }

    private IRenderDelayEstimator CreateDelayEstimator()
        => new CompositeRenderDelayEstimator(
            _delayEstimatorFactory.Create(sampleRate: 16000, channelCount: 1)
                ?? throw new InvalidOperationException("The acoustic-path delay estimator factory returned null."),
            _internalOptions.RenderAlignment.MaxTrackedDelayMs,
            minimumCorrelationConfidence: _internalOptions.RenderAlignment.MinimumAlignmentConfidence);
}
