using VoiceBox.Core.Onnx;

namespace VoiceBox.Dtd.RenderAware.Models;

/// <summary>Configuration for the render-aware streaming double-talk detector.</summary>
public sealed class RenderAwareDtdOptions : OnnxExecutionOptions
{
    public const uint RequiredSampleRate = 16000;
    public const uint RequiredChannelCount = 1;
    public const float ModelValidationThreshold = 0.55f;
    public const float DefaultTargetDecisionThreshold = 0.86f;
    public const int ExpectedSpeakerEmbeddingDimension = 256;
    public const string DefaultSpeakerEncoderSha256 = "8a84a0fa58d4dfc801ffbfaa8cf8d93f251c490fa43f34f1c1d492d8ca005842";

    private string? _modelPath;

    /// <summary>
    /// ONNX model path. When null or blank, resolves the packaged Contract v2.1 model under
    /// <c>runtimes/models/dtd/speaker-conditioned</c> when <see cref="EnableSpeakerConditioning"/> is true,
    /// or the legacy Contract v1 model under <c>runtimes/models/dtd/render-aware</c> otherwise.
    /// </summary>
    public string? ModelPath
    {
        get => _modelPath;
        set => _modelPath = string.IsNullOrWhiteSpace(value) ? null : value;
    }

    /// <summary>
    /// Selects the packaged speaker-conditioned ONNX Contract v2.1 model when <see cref="ModelPath"/> is not explicitly set.
    /// </summary>
    public bool EnableSpeakerConditioning { get; set; }

    /// <summary>
    /// Threshold applied to the smoothed general near-end probability. The default is the model validation-set
    /// F1 operating point and must be calibrated for the deployment environment.
    /// </summary>
    public float Threshold { get; set; } = ModelValidationThreshold;

    /// <summary>
    /// Threshold applied to the smoothed target-speaker near-end probability (Contract v2.1).
    /// Default is the validation-frozen operating point (0.86).
    /// </summary>
    public float TargetThreshold { get; set; } = DefaultTargetDecisionThreshold;

    /// <summary>
    /// ONNX intra-op thread count. This small 20 ms streaming model is fastest and most predictable
    /// with one thread by default.
    /// </summary>
    public override int ThreadCount { get; set; } = 1;

    internal string ResolveModelPath()
    {
        if (ModelPath is not null)
            return Path.GetFullPath(ModelPath);

        return EnableSpeakerConditioning
            ? Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "runtimes", "models", "dtd", "speaker-conditioned", "speaker_conditioned_dtd.onnx"))
            : Path.GetFullPath(Path.Combine(AppContext.BaseDirectory, "runtimes", "models", "dtd", "render-aware", "render_aware_dtd.onnx"));
    }

    internal void Validate()
    {
        if (!float.IsFinite(Threshold) || Threshold < 0f || Threshold > 1f)
            throw new ArgumentOutOfRangeException(nameof(Threshold), Threshold, "Threshold must be finite and in [0, 1].");

        if (!float.IsFinite(TargetThreshold) || TargetThreshold < 0f || TargetThreshold > 1f)
            throw new ArgumentOutOfRangeException(nameof(TargetThreshold), TargetThreshold, "TargetThreshold must be finite and in [0, 1].");

        if (ThreadCount < 0)
            throw new ArgumentOutOfRangeException(nameof(ThreadCount), ThreadCount, "ThreadCount must be non-negative.");
    }
}
