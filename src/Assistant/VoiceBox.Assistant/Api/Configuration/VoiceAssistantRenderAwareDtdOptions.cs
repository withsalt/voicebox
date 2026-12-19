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

    /// <summary>
    /// Enables the pure C# Two-Path Pure Linear PBFDAF frontend (zero NLP/NS voiceprint distortion)
    /// to feed <c>microphone_after_aec</c> into Contract v2.1 speaker-conditioned DTD and Tier 2 speaker verification.
    /// </summary>
    public bool EnableLinearAecFrontend { get; set; } = true;

    /// <summary>
    /// When true and <see cref="EnableLinearAecFrontend"/> is enabled, feeds converged pure-linear PBFDAF
    /// residuals into Tier 2 playback double-talk speaker verification (preserving near-end formants).
    /// </summary>
    public bool EnableLinearAecForSpeakerVerification { get; set; } = true;

    /// <summary>
    /// Green-tier fast-confirm threshold applied to 3-hop smoothed target-speaker probability.
    /// Default is the validation-frozen operating point (0.775).
    /// </summary>
    public float SpeakerFastConfirmThreshold { get; set; } = RenderAwareDtdOptions.DefaultTargetDecisionThreshold;

    /// <summary>Minimum accepted 20ms hops meeting <see cref="SpeakerFastConfirmThreshold"/> for Green fast confirm. Default 3 (60ms).</summary>
    public int SpeakerFastConfirmMinHops { get; set; } = 3;

    /// <summary>
    /// Yellow-tier threshold on target-speaker probability to trigger immediate speculative playback soft-ducking
    /// and Tier 2 WeSpeaker confirmation. Default 0.35.
    /// </summary>
    public float SpeakerSpeculativeDuckThreshold { get; set; } = 0.35f;

    /// <summary>
    /// Red-tier ceiling on peak smoothed target-speaker probability below which sustained near-end speech
    /// is treated as an impostor and suppressed without ducking playback. Default 0.25.
    /// </summary>
    public float SpeakerImpostorRejectThreshold { get; set; } = 0.25f;

    /// <summary>Minimum accepted 20ms near-end hops with low target probability required before Red impostor rejection. Default 3 (60ms).</summary>
    public int SpeakerImpostorRejectMinHops { get; set; } = 3;

    internal VoiceAssistantRenderAwareDtdOptions Clone() => new()
    {
        Model = Model is null ? null! : CloneModel(Model),
        DecisionHistoryMs = DecisionHistoryMs,
        AcousticPathChangeGuardMs = AcousticPathChangeGuardMs,
        EnableLinearAecFrontend = EnableLinearAecFrontend,
        EnableLinearAecForSpeakerVerification = EnableLinearAecForSpeakerVerification,
        SpeakerFastConfirmThreshold = SpeakerFastConfirmThreshold,
        SpeakerFastConfirmMinHops = SpeakerFastConfirmMinHops,
        SpeakerSpeculativeDuckThreshold = SpeakerSpeculativeDuckThreshold,
        SpeakerImpostorRejectThreshold = SpeakerImpostorRejectThreshold,
        SpeakerImpostorRejectMinHops = SpeakerImpostorRejectMinHops,
    };

    private static RenderAwareDtdOptions CloneModel(RenderAwareDtdOptions source) => new()
    {
        ModelPath = source.ModelPath,
        EnableSpeakerConditioning = source.EnableSpeakerConditioning,
        Threshold = source.Threshold,
        TargetThreshold = source.TargetThreshold,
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
