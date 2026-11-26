using VoiceBox.Core.Onnx;
using VoiceBox.DTD.RenderAware.Models;

namespace VoiceBox.Assistant.Api.Configuration;

/// <summary>
/// Render-aware DTD integration settings. Model execution settings live in
/// <c>RenderAwareDtdOptions</c>, alongside the model implementation.
/// </summary>
public sealed class VoiceAssistantRenderAwareDtdOptions
{
    /// <summary>ONNX model and inference settings for each playback detector instance.</summary>
    public RenderAwareDtdOptions Model { get; set; } = new();

    /// <summary>Recent decision history retained by the adapter.</summary>
    public int DecisionHistoryMs { get; set; } = 2000;

    /// <summary>
    /// Blocks playback interruption for this long after a significant playback-gain or
    /// coherent acoustic-path change. AEC/DTD processing and echo-profile adaptation continue
    /// during the guard. Set to 0 to disable. Default 500ms.
    /// </summary>
    public int AcousticPathChangeGuardMs { get; set; } = 500;

    internal VoiceAssistantRenderAwareDtdOptions Clone() => new()
    {
        Model = Model is null ? null! : CloneModel(Model),
        DecisionHistoryMs = DecisionHistoryMs,
        AcousticPathChangeGuardMs = AcousticPathChangeGuardMs,
    };

    private static RenderAwareDtdOptions CloneModel(RenderAwareDtdOptions source) => new()
    {
        ModelPath = source.ModelPath,
        Threshold = source.Threshold,
        ThreadsNum = source.ThreadsNum,
        ExecutionProvider = source.ExecutionProvider,
        GpuDeviceId = source.GpuDeviceId,
        CudaTuning = source.CudaTuning is { } tuning ? CloneCudaTuning(tuning) : null,
        SessionOptionsFactory = source.SessionOptionsFactory,
    };

    private static CudaExecutionTuning CloneCudaTuning(CudaExecutionTuning source) => new()
    {
        CudnnConvAlgoSearch = source.CudnnConvAlgoSearch,
        ArenaExtendStrategy = source.ArenaExtendStrategy,
        CudnnConvUseMaxWorkspace = source.CudnnConvUseMaxWorkspace,
        DoCopyInDefaultStream = source.DoCopyInDefaultStream,
        GpuMemLimitBytes = source.GpuMemLimitBytes,
        AdditionalOptions = source.AdditionalOptions is { } extra ? new Dictionary<string, string>(extra, extra.Comparer) : null,
    };
}
