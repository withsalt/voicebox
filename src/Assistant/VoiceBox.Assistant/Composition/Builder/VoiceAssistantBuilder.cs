using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Composition.Wiring.Models;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Diagnostics.Benchmarking;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.TTSService;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.WakeupService;

namespace VoiceBox.Assistant.Composition.Builder;

/// <summary>
/// Typed, one-shot composition root for a VoiceAssistant instance. Registrations are immutable
/// after <see cref="Build"/>; it deliberately accepts no service provider or manager container.
/// </summary>
public sealed class VoiceAssistantBuilder
{
    private IAudioDuplexService? _duplexAudio;
    private SplitAudioRegistration? _splitAudio;
    private IVoiceActivityDetectionService? _turnBoundary;
    private IStreamingAsrService? _recognition;
    private IConversationSession? _conversation;
    private IConversationSessionFactory? _conversationFactory;
    private IStreamingTtsService? _speechSynthesis;
    private IWakeupService? _wakeup;
    private ISpeakerService? _speaker;
    private IAcousticProcessingMetricsSource? _acousticMetricsSource;
    private IAcousticPathDelayEstimatorFactory? _acousticPathDelayEstimatorFactory;
    private ILoggerFactory? _loggerFactory;
    private VoiceAssistantOptions _options = new();
    private AssistantTuning _tuning = AssistantTuning.Default;
    private bool _optionsSpecified;
    private bool _bargeInSpecified;
    private bool _configuring;

    internal VoiceAssistantBuilder()
    {
    }

    /// <summary>指定助手运行期及内部打断检测器使用的日志工厂。未配置时不输出日志。</summary>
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
            _duplexAudio = duplex;
        else
            _splitAudio = new SplitAudioRegistration(record, playback);

        return this;
    }

    public VoiceAssistantBuilder UseVad(IVoiceActivityDetectionService vad)
    {
        _turnBoundary = SetOnce(_turnBoundary, vad, "TurnBoundary");
        return this;
    }

    public VoiceAssistantBuilder UseAsr(IStreamingAsrService asr)
    {
        _recognition = SetOnce(_recognition, asr, "SpeechRecognition");
        return this;
    }

    /// <summary>
    /// 注册未开启声纹认证时默认用户槽使用的单会话实例（借用模式，不转移释放所有权）。
    /// 开启声纹认证后禁止使用单会话实例，必须改用 <see cref="IConversationSessionFactory"/> 以保证多用户上下文隔离。
    /// </summary>
    public VoiceAssistantBuilder UseConversation(IConversationSession conversation)
    {
        ArgumentNullException.ThrowIfNull(conversation);
        EnsureConversationUnset();
        _conversation = conversation;
        return this;
    }

    /// <summary>
    /// 注册按用户槽创建独占 <see cref="IConversationSession"/> 的会话工厂。
    /// 开启声纹认证时为必需；未开启声纹认证时亦可使用该工厂创建默认用户槽会话。
    /// </summary>
    public VoiceAssistantBuilder UseConversation(IConversationSessionFactory factory)
    {
        ArgumentNullException.ThrowIfNull(factory);
        EnsureConversationUnset();
        _conversationFactory = factory;
        return this;
    }

    public VoiceAssistantBuilder UseTts(IStreamingTtsService tts)
    {
        _speechSynthesis = SetOnce(_speechSynthesis, tts, "SpeechSynthesis");
        return this;
    }

    public VoiceAssistantBuilder AddWakeup(IWakeupService wakeup, Action<VoiceAssistantWakeupOptions>? configure = null)
    {
        ArgumentNullException.ThrowIfNull(wakeup);
        EnsureNotConfiguring();
        if (_wakeup is not null)
            throw new AssistantCompositionException("VBX-COMP-002", "WakeupGate has already been registered for this builder.");

        if (_options.Wakeup is null)
            throw new InvalidOperationException("VoiceAssistantOptions.Wakeup cannot be null.");

        VoiceAssistantWakeupOptions options = VoiceAssistantOptionsCloner.Clone(_options.Wakeup);
        if (configure is not null)
        {
            _configuring = true;
            try { configure(options); }
            finally { _configuring = false; }
            options = VoiceAssistantOptionsCloner.Clone(options);
        }

        _options.Wakeup = options;
        _wakeup = wakeup;
        return this;
    }

    /// <summary>注册并启用在线本人说话人验证（覆盖已安装的唤醒、播放期打断与连续对话单讲）。</summary>
    public VoiceAssistantBuilder AddSpeakerVerification(ISpeakerService speaker, Action<VoiceAssistantSpeakerOptions>? configure = null)
    {
        ArgumentNullException.ThrowIfNull(speaker);
        EnsureNotConfiguring();
        if (_speaker is not null)
            throw new AssistantCompositionException("VBX-COMP-002", "SpeakerEvidence has already been registered for this builder.");

        if (_options.Speaker is null)
            throw new InvalidOperationException("VoiceAssistantOptions.Speaker cannot be null.");

        VoiceAssistantSpeakerOptions options = VoiceAssistantOptionsCloner.Clone(_options.Speaker);
        if (configure is not null)
        {
            _configuring = true;
            try { configure(options); }
            finally { _configuring = false; }
            options = VoiceAssistantOptionsCloner.Clone(options);
        }

        _options.Speaker = options;
        _speaker = speaker;
        return this;
    }

    public VoiceAssistantBuilder AddAcousticMetrics(IAcousticProcessingMetricsSource metricsSource)
    {
        _acousticMetricsSource = SetOnce(_acousticMetricsSource, metricsSource, "AcousticMetricsSource");
        return this;
    }

    public VoiceAssistantBuilder AddBargeIn(IAcousticPathDelayEstimatorFactory delayEstimatorFactory, Action<VoiceAssistantBargeInOptions>? configure = null)
    {
        ArgumentNullException.ThrowIfNull(delayEstimatorFactory);
        EnsureNotConfiguring();
        EnsureBargeInUnset();

        if (_options.BargeIn is null)
            throw new InvalidOperationException("VoiceAssistantOptions.BargeIn cannot be null.");

        VoiceAssistantBargeInOptions options = VoiceAssistantOptionsCloner.Clone(_options.BargeIn);
        if (configure is not null)
        {
            _configuring = true;
            try { configure(options); }
            finally { _configuring = false; }
            options = VoiceAssistantOptionsCloner.Clone(options);
        }

        _options.BargeIn = options;
        _acousticPathDelayEstimatorFactory = delayEstimatorFactory;
        _bargeInSpecified = true;
        return this;
    }

    public VoiceAssistantBuilder UseOptions(Action<VoiceAssistantOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(configure);
        EnsureNotConfiguring();
        EnsureOptionsUnset();

        VoiceAssistantOptions options = VoiceAssistantOptionsCloner.Clone(_options);
        _configuring = true;
        try { configure(options); }
        finally { _configuring = false; }
        EnsureOptionsUnset();
        _options = VoiceAssistantOptionsCloner.Clone(options);
        _optionsSpecified = true;
        return this;
    }

    internal VoiceAssistantBuilder UseTuning(AssistantTuning tuning)
    {
        ArgumentNullException.ThrowIfNull(tuning);
        EnsureNotConfiguring();
        _tuning = tuning;
        return this;
    }

    public VoiceAssistant Build() => new(BuildContext());

    internal VoiceAssistant BuildForBenchmark(
        TimeProvider timeProvider,
        VoiceAssistantBenchmarkProbe benchmarkProbe,
        ILogger<VoiceAssistant>? logger = null,
        IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory = null,
        SpeakerPurposeSet? speakerPurposesOverride = null)
    {
        ArgumentNullException.ThrowIfNull(timeProvider);
        ArgumentNullException.ThrowIfNull(benchmarkProbe);
        return new VoiceAssistant(BuildContext(timeProvider, benchmarkProbe, logger, playbackBargeInDetectorFactory, speakerPurposesOverride));
    }

    public static void ValidateOptions(VoiceAssistantOptions options)
    {
        VoiceAssistantValidator.ValidateOptions(options, nameof(options));
        VoiceAssistantValidator.ValidateTuning(AssistantTuning.Default, options, nameof(options));
    }

    private VoiceAssistantBuildContext BuildContext(
        TimeProvider? timeProvider = null,
        VoiceAssistantBenchmarkProbe? benchmarkProbe = null,
        ILogger<VoiceAssistant>? logger = null,
        IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory = null,
        SpeakerPurposeSet? speakerPurposesOverride = null)
    {
        EnsureNotConfiguring();
        TimeProvider effectiveTimeProvider = timeProvider ?? TimeProvider.System;
        IAssistantAudioFrontend audio = CreateAudioFrontend(effectiveTimeProvider);
        try
        {
            IVoiceActivityDetectionService turnBoundary = Require(_turnBoundary, "VBX-COMP-001", "TurnBoundary");
            IStreamingAsrService recognition = Require(_recognition, "VBX-COMP-001", "SpeechRecognition");
            if (_conversation is null && _conversationFactory is null)
                throw new AssistantCompositionException("VBX-COMP-001", "Required role 'Conversation' is missing before Build.");
            IStreamingTtsService synthesis = Require(_speechSynthesis, "VBX-COMP-001", "SpeechSynthesis");
            VoiceAssistantOptions options = VoiceAssistantOptionsCloner.Clone(_options);
            return new VoiceAssistantBuildContext
            {
                Audio = audio,
                TurnBoundary = turnBoundary,
                Recognition = recognition,
                Conversation = _conversation,
                ConversationFactory = _conversationFactory,
                SpeechSynthesis = synthesis,
                Wakeup = _wakeup,
                Speaker = _speaker,
                AcousticMetrics = _acousticMetricsSource,
                Options = options,
                Tuning = _tuning,
                BargeInEnabled = _bargeInSpecified,
                Logger = logger ?? _loggerFactory?.CreateLogger<VoiceAssistant>() ?? NullLogger<VoiceAssistant>.Instance,
                DetectorLogger = _bargeInSpecified ? _loggerFactory?.CreateLogger<RenderAwarePlaybackBargeInDetector>() : null,
                TimeProvider = effectiveTimeProvider,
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

    private IAssistantAudioFrontend CreateAudioFrontend(TimeProvider timeProvider)
    {
        if (_duplexAudio is not null)
            return new DuplexAssistantAudioFrontend(_duplexAudio, _acousticMetricsSource);
        if (_splitAudio is { } split)
            return new SplitAssistantAudioFrontend(split.Record, split.Playback, timeProvider);

        throw new AssistantCompositionException("VBX-COMP-001", "AudioCapture and AudioPlayback must be registered exactly once before Build.");
    }

    private void EnsureAudioUnset()
    {
        if (_duplexAudio is not null || _splitAudio is not null)
            throw new AssistantCompositionException("VBX-COMP-002", "Audio endpoint has already been registered for this builder.");
    }

    private void EnsureConversationUnset()
    {
        if (_conversation is not null || _conversationFactory is not null)
            throw new AssistantCompositionException("VBX-COMP-002", "Conversation has already been registered for this builder.");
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
            throw new AssistantCompositionException("VBX-COMP-002", "BargeIn has already been registered for this builder.");
    }

    private static T SetOnce<T>(T? existing, T value, string role) where T : class
    {
        ArgumentNullException.ThrowIfNull(value);
        if (existing is not null)
            throw new AssistantCompositionException("VBX-COMP-002", $"{role} has already been registered for this builder.");
        return value;
    }

    private static T Require<T>(T? value, string code, string role) where T : class
        => value ?? throw new AssistantCompositionException(code, $"Required role '{role}' is missing before Build.");

    private readonly record struct SplitAudioRegistration(IAudioRecordService Record, IAudioPlayService Playback);
}
