using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Estimation;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Core.Onnx;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Dtd.RenderAware;
using VoiceBox.Dtd.RenderAware.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;

internal sealed class RenderAwarePlaybackBargeInDetectorFactory : IPlaybackBargeInDetectorFactory
{
    private readonly VoiceAssistantBargeInOptions _options;
    private readonly BargeInTuning _tuning;
    private readonly IAcousticPathDelayEstimatorFactory _delayEstimatorFactory;
    private readonly ILogger _logger;
    private readonly TimeProvider _timeProvider;
    private readonly bool _enableSpeakerConditioning;
    private readonly bool _enableLinearAecForSpeaker;

    public RenderAwarePlaybackBargeInDetectorFactory(
        VoiceAssistantBargeInOptions options,
        IAcousticPathDelayEstimatorFactory delayEstimatorFactory,
        TimeProvider timeProvider,
        ILogger? logger = null,
        bool enableSpeakerConditioning = false,
        bool enableLinearAecForSpeaker = false,
        BargeInTuning? tuning = null)
    {
        _options = options ?? throw new ArgumentNullException(nameof(options));
        _tuning = tuning ?? BargeInTuning.Default;
        _delayEstimatorFactory = delayEstimatorFactory ?? throw new ArgumentNullException(nameof(delayEstimatorFactory));
        _timeProvider = timeProvider ?? throw new ArgumentNullException(nameof(timeProvider));
        _logger = logger ?? NullLogger.Instance;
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
                _timeProvider,
                renderDelayEstimator,
                _logger,
                _enableLinearAecForSpeaker,
                _tuning);
        }
        catch
        {
            try { renderDelayEstimator?.Dispose(); } catch { }
            try { renderAwareDtdService.Dispose(); } catch { }
            throw;
        }
    }

    public static RenderAwareDtdOptions CloneModelOptions(RenderAwareDtdOptions source) => new()
    {
        ModelPath = source.ModelPath,
        EnableSpeakerConditioning = source.EnableSpeakerConditioning,
        Threshold = source.Threshold,
        TargetThreshold = source.TargetThreshold,
        ThreadCount = source.ThreadCount,
        ExecutionProvider = source.ExecutionProvider,
        GpuDeviceId = source.GpuDeviceId,
        CudaTuning = source.CudaTuning is { } tuning ? CloneCudaTuning(tuning) : null,
        SessionOptionsFactory = source.SessionOptionsFactory,
    };

    private IRenderAwareDtdService CreateDtd()
    {
        RenderAwareDtdOptions modelOptions = CloneModelOptions(_options.DtdModel);
        modelOptions.EnableSpeakerConditioning = _enableSpeakerConditioning;
        return new RenderAwareDtdService(modelOptions);
    }

    private static CudaExecutionTuning CloneCudaTuning(CudaExecutionTuning source) => new()
    {
        CudnnConvAlgoSearch = source.CudnnConvAlgoSearch,
        ArenaExtendStrategy = source.ArenaExtendStrategy,
        CudnnConvUseMaxWorkspace = source.CudnnConvUseMaxWorkspace,
        DoCopyInDefaultStream = source.DoCopyInDefaultStream,
        GpuMemLimitBytes = source.GpuMemLimitBytes,
        AdditionalOptions = source.AdditionalOptions is { } extra ? new Dictionary<string, string>(extra, extra.Comparer) : null,
    };

    private IRenderDelayEstimator CreateDelayEstimator()
    {
        IAcousticPathDelayEstimator primary = _delayEstimatorFactory.Create(sampleRate: 16000, channelCount: 1)
            ?? throw new InvalidOperationException("The acoustic-path delay estimator factory returned null.");
        try
        {
            return new CompositeRenderDelayEstimator(
                primary,
                _tuning.RenderAlignment.MaxTrackedDelayMs,
                minimumCorrelationConfidence: RenderAlignmentTuning.MinimumAlignmentConfidence);
        }
        catch
        {
            try { primary.Dispose(); }
            catch { }
            throw;
        }
    }
}
