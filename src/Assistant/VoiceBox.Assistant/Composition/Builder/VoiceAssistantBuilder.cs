using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Wiring.Models;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.TTSService;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;

namespace VoiceBox.Assistant.Composition.Builder;

/// <summary>
/// Typed, one-shot composition root for a VoiceAssistant instance. Registrations are immutable
/// after <see cref="Build"/>; it deliberately accepts no service provider or manager container.
/// </summary>
public sealed class VoiceAssistantBuilder
{
    private IAudioDuplexService? _duplexAudio;
    private SplitAudioRegistration? _splitAudio;
    private IVoiceActivityDetectService? _turnBoundary;
    private IStreamASRService? _recognition;
    private IConversationSession? _conversation;
    private IStreamTTSService? _speechSynthesis;
    private IWakeupService? _wakeup;
    private ISpeakerService? _speaker;
    private IAcousticProcessingMetricsSource? _acousticMetricsSource;
    private IAcousticPathDelayEstimatorFactory? _acousticPathDelayEstimatorFactory;
    private ILoggerFactory? _loggerFactory;
    private VoiceAssistantOptions _options = new();
    private bool _optionsSpecified;
    private bool _bargeInSpecified;
    private bool _configuring;

    internal VoiceAssistantBuilder()
    {
    }

    /// <summary>
    /// 指定助手运行期及内部打断检测器使用的日志工厂。未配置时不输出日志。
    /// 工厂由调用方管理生命周期, 不会随助手释放; 外部注册的服务与会话需自行配置日志。
    /// </summary>
    public VoiceAssistantBuilder UseLoggerFactory(ILoggerFactory loggerFactory)
    {
        _loggerFactory = SetOnce(_loggerFactory, loggerFactory, "LoggerFactory");
        return this;
    }

    public VoiceAssistantBuilder UseAudio(IAudioDuplexService audio)
    {
        ArgumentNullException.ThrowIfNull(audio);
        EnsureAudioUnset();
        _duplexAudio = audio;
        return this;
    }

    public VoiceAssistantBuilder UseAudio(IAudioRecordService record, IAudioPlayService playback)
    {
        ArgumentNullException.ThrowIfNull(record);
        ArgumentNullException.ThrowIfNull(playback);
        EnsureAudioUnset();

        if (ReferenceEquals(record, playback) && record is IAudioDuplexService duplex)
        {
            _duplexAudio = duplex;
        }
        else
        {
            _splitAudio = new SplitAudioRegistration(record, playback);
        }

        return this;
    }

    public VoiceAssistantBuilder UseVad(IVoiceActivityDetectService turnBoundary)
    {
        _turnBoundary = SetOnce(_turnBoundary, turnBoundary, "TurnBoundary");
        return this;
    }

    /// <summary>
    /// Registers the streaming ASR provider. Once attached, <see cref="VoiceAssistant"/> claims
    /// exclusive single-consumer ownership of <see cref="IStreamASRService.GetStreamResultAsync"/>
    /// for every session it opens.
    /// </summary>
    public VoiceAssistantBuilder UseAsr(IStreamASRService recognition)
    {
        _recognition = SetOnce(_recognition, recognition, "SpeechRecognition");
        return this;
    }

    /// <summary>
    /// 挂载调用方的业务会话。Assistant 借用该实例, 不转移所有权, 也不会调用它的 DisposeAsync;
    /// 如果它实现 <see cref="IConversationLifecycle"/>, 运行期会调用 StartAsync/StopAsync。
    /// </summary>
    public VoiceAssistantBuilder UseConversation(IConversationSession conversation)
    {
        _conversation = SetOnce(_conversation, conversation, "Conversation");
        return this;
    }

    public VoiceAssistantBuilder UseTts(IStreamTTSService speechSynthesis)
    {
        _speechSynthesis = SetOnce(_speechSynthesis, speechSynthesis, "SpeechSynthesis");
        return this;
    }

    public VoiceAssistantBuilder AddWakeup(IWakeupService wakeup)
    {
        _wakeup = SetOnce(_wakeup, wakeup, "WakeupGate");
        return this;
    }

    /// <summary>
    /// Installs the owner-speaker provider. Online verification is enabled by
    /// <see cref="SpeakerConfirmationOptions.Enable"/> across installed wakeup, barge-in, and
    /// continuous-listening scenes; when confirmation is off, the provider is not consulted at
    /// runtime (standalone enrollment may still use it).
    /// </summary>
    public VoiceAssistantBuilder AddSpeakerVerification(ISpeakerService speaker)
    {
        _speaker = SetOnce(_speaker, speaker, "SpeakerEvidence");
        return this;
    }

    /// <summary>
    /// Registers an optional acoustic-processing metrics source. Runtime reads its metrics,
    /// including delay hints used for playback barge-in alignment. The audio frontend remains
    /// responsible for running the processor; the caller retains ownership of the source.
    /// </summary>
    public VoiceAssistantBuilder AddAcousticMetricsSource(IAcousticProcessingMetricsSource metricsSource)
    {
        _acousticMetricsSource = SetOnce(_acousticMetricsSource, metricsSource, "AcousticMetricsSource");
        return this;
    }

    /// <summary>
    /// Installs playback barge-in with the builder's current settings and applies any overrides before taking a snapshot.
    /// </summary>
    public VoiceAssistantBuilder AddBargeIn(IAcousticPathDelayEstimatorFactory delayEstimatorFactory, Action<VoiceAssistantBargeInOptions>? configure = null)
    {
        ArgumentNullException.ThrowIfNull(delayEstimatorFactory);
        EnsureNotConfiguring();
        EnsureBargeInUnset();

        if (_options.BargeIn is null)
            throw new ArgumentException("VoiceAssistantOptions.BargeIn cannot be null.", nameof(_options));

        VoiceAssistantBargeInOptions options = _options.BargeIn.Clone();
        if (configure is not null)
        {
            _configuring = true;
            try
            {
                configure(options);
            }
            finally
            {
                _configuring = false;
            }
            EnsureBargeInUnset();
            options = options.Clone();
        }

        options.Enable = true;
        _options.BargeIn = options;
        _acousticPathDelayEstimatorFactory = delayEstimatorFactory;
        _bargeInSpecified = true;
        return this;
    }

    /// <summary>
    /// Configures the assistant options regardless of optional-module registration order and takes an immutable snapshot when the callback returns.
    /// </summary>
    public VoiceAssistantBuilder UseOptions(Action<VoiceAssistantOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(configure);
        EnsureNotConfiguring();
        EnsureOptionsUnset();

        VoiceAssistantOptions options = _options.Clone();
        _configuring = true;
        try
        {
            configure(options);
        }
        finally
        {
            _configuring = false;
        }
        EnsureOptionsUnset();
        _options = options.Clone();
        _optionsSpecified = true;
        return this;
    }

    public VoiceAssistant Build()
        => new(BuildContext());

    /// <summary>
    /// Builds an assistant with deterministic clock and benchmark hooks while retaining the same
    /// typed composition path as <see cref="Build"/>. This is intentionally internal: production
    /// callers should use <see cref="Build"/> and the normal system clock.
    /// </summary>
    internal VoiceAssistant BuildForBenchmark(
        TimeProvider timeProvider,
        VoiceAssistantBenchmarkProbe benchmarkProbe,
        ILogger<VoiceAssistant>? logger = null,
        IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory = null,
        Modules.Speaker.Models.SpeakerPurposeSet? speakerPurposesOverride = null)
    {
        ArgumentNullException.ThrowIfNull(timeProvider);
        ArgumentNullException.ThrowIfNull(benchmarkProbe);
        return new VoiceAssistant(BuildContext(timeProvider, benchmarkProbe, logger, playbackBargeInDetectorFactory, speakerPurposesOverride));
    }

    /// <summary>Validates an options object with the same oracle used by every composition path.</summary>
    public static void ValidateOptions(VoiceAssistantOptions options)
        => VoiceAssistantOptionsValidator.Validate(options, nameof(options));

    private VoiceAssistantBuildContext BuildContext(
        TimeProvider? timeProvider = null,
        VoiceAssistantBenchmarkProbe? benchmarkProbe = null,
        ILogger<VoiceAssistant>? logger = null,
        IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory = null,
        Modules.Speaker.Models.SpeakerPurposeSet? speakerPurposesOverride = null)
    {
        EnsureNotConfiguring();
        IAssistantAudioFrontend audio = CreateAudioFrontend();
        try
        {
            IVoiceActivityDetectService turnBoundary = Require(_turnBoundary, "VBX-COMP-001", "TurnBoundary");
            IStreamASRService recognition = Require(_recognition, "VBX-COMP-001", "SpeechRecognition");
            IConversationSession conversation = Require(_conversation, "VBX-COMP-001", "Conversation");
            IStreamTTSService synthesis = Require(_speechSynthesis, "VBX-COMP-001", "SpeechSynthesis");
            VoiceAssistantOptions options = CloneOptions(_options);
            if (options.Wakeup is not null)
                options.Wakeup.Enable = _wakeup is not null;
            if (options.BargeIn is not null)
                options.BargeIn.Enable = _bargeInSpecified;
            return new VoiceAssistantBuildContext
            {
                Audio = audio,
                TurnBoundary = turnBoundary,
                Recognition = recognition,
                Conversation = conversation,
                SpeechSynthesis = synthesis,
                Wakeup = _wakeup,
                Speaker = _speaker,
                AcousticDiagnostics = _acousticMetricsSource,
                Options = options,
                Logger = logger ?? _loggerFactory?.CreateLogger<VoiceAssistant>() ?? NullLogger<VoiceAssistant>.Instance,
                DetectorLogger = _bargeInSpecified ? _loggerFactory?.CreateLogger<RenderAwarePlaybackBargeInDetector>() : null,
                TimeProvider = timeProvider ?? TimeProvider.System,
                AcousticPathDelayEstimatorFactory = _acousticPathDelayEstimatorFactory,
                PlaybackBargeInDetectorFactory = playbackBargeInDetectorFactory,
                SpeakerPurposesOverride = speakerPurposesOverride,
                BenchmarkProbe = benchmarkProbe,
            };
        }
        catch
        {
            (audio as SplitAssistantAudioFrontend)?.Dispose();
            throw;
        }
    }

    private IAssistantAudioFrontend CreateAudioFrontend()
    {
        if (_duplexAudio is not null)
            return new DuplexAssistantAudioFrontend(_duplexAudio, _acousticMetricsSource);
        if (_splitAudio is { } split)
            return new SplitAssistantAudioFrontend(split.Record, split.Playback);

        throw new AssistantCompositionException(
            "VBX-COMP-001",
            "AudioCapture and AudioPlayback must be registered exactly once before Build.");
    }

    private void EnsureAudioUnset()
    {
        if (_duplexAudio is not null || _splitAudio is not null)
        {
            throw new AssistantCompositionException("VBX-COMP-002", "Audio endpoint has already been registered for this builder.");
        }
    }

    private void EnsureNotConfiguring()
    {
        if (_configuring)
            throw new AssistantCompositionException("VBX-COMP-002", "VoiceAssistantBuilder cannot be re-entered while an options callback is executing.");
    }

    private void EnsureOptionsUnset()
    {
        if (_optionsSpecified)
            throw new AssistantCompositionException("VBX-COMP-002", "VoiceAssistantOptions has already been registered for this builder.");
    }

    private void EnsureBargeInUnset()
    {
        if (_bargeInSpecified)
        {
            throw new AssistantCompositionException("VBX-COMP-002", "BargeIn has already been registered for this builder.");
        }
    }

    private static T SetOnce<T>(T? existing, T value, string role)
        where T : class
    {
        ArgumentNullException.ThrowIfNull(value);
        if (existing is not null)
        {
            throw new AssistantCompositionException("VBX-COMP-002", $"{role} has already been registered for this builder.");
        }

        return value;
    }

    private static T Require<T>(T? value, string code, string role)
        where T : class
        => value ?? throw new AssistantCompositionException(code, $"Required role '{role}' is missing before Build.");

    private static VoiceAssistantOptions CloneOptions(VoiceAssistantOptions options) => options.Clone();

    private readonly record struct SplitAudioRegistration(IAudioRecordService Record, IAudioPlayService Playback);
}
