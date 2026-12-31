using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Adapters;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Controllers;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Composition.Wiring;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.AudioService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.WakeupService;

namespace VoiceBox.Assistant;

/// <summary>
/// 强类型一次性 <see cref="VoiceAssistant"/> 组合构建器。
/// 构建完成后永久锁定，禁止二次 <see cref="Build"/> 或构建后修改配置（修复 BUG-12，API #1/#3/#5/#7）。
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
    private IStreamingSpeakerService? _speaker;
    private IAcousticProcessingMetricsSource? _acousticMetricsSource;
    private IAcousticPathDelayEstimatorFactory? _acousticPathDelayEstimatorFactory;
    private ILoggerFactory? _loggerFactory;
    private VoiceAssistantOptions _options = new();
    private AssistantTuning _tuning = AssistantTuning.Default;
    private bool _optionsSpecified;
    private bool _bargeInSpecified;
    private bool _configuring;
    private int _buildClaimed;

    internal VoiceAssistantBuilder()
    {
    }

    /// <summary>指定助手运行期及内部打断检测器使用的日志工厂。未配置时不输出日志。</summary>
    public VoiceAssistantBuilder UseLoggerFactory(ILoggerFactory loggerFactory)
    {
        EnsureMutable();
        _loggerFactory = SetOnce(_loggerFactory, loggerFactory, "LoggerFactory");
        return this;
    }

    public VoiceAssistantBuilder UseAudio(IAudioDuplexService audio)
    {
        EnsureMutable();
        ArgumentNullException.ThrowIfNull(audio);
        EnsureAudioUnset();
        _duplexAudio = audio;
        return this;
    }

    public VoiceAssistantBuilder UseAudio(IAudioRecordService record, IAudioPlayService playback)
    {
        EnsureMutable();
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
        EnsureMutable();
        _turnBoundary = SetOnce(_turnBoundary, vad, "TurnBoundary");
        return this;
    }

    public VoiceAssistantBuilder UseAsr(IStreamingAsrService asr)
    {
        EnsureMutable();
        _recognition = SetOnce(_recognition, asr, "SpeechRecognition");
        return this;
    }

    /// <summary>
    /// 注册未开启声纹认证时默认用户槽使用的单会话实例（借用模式，不转移释放所有权）。
    /// 开启声纹认证后禁止使用单会话实例，必须改用 <see cref="IConversationSessionFactory"/> 以保证多用户上下文隔离。
    /// </summary>
    public VoiceAssistantBuilder UseConversation(IConversationSession conversation)
    {
        EnsureMutable();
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
        EnsureMutable();
        ArgumentNullException.ThrowIfNull(factory);
        EnsureConversationUnset();
        _conversationFactory = factory;
        return this;
    }

    public VoiceAssistantBuilder UseTts(IStreamingTtsService tts)
    {
        EnsureMutable();
        _speechSynthesis = SetOnce(_speechSynthesis, tts, "SpeechSynthesis");
        return this;
    }

    public VoiceAssistantBuilder AddWakeup(IWakeupService wakeup, Action<VoiceAssistantWakeupOptions>? configure = null)
    {
        EnsureMutable();
        ArgumentNullException.ThrowIfNull(wakeup);
        if (_wakeup is not null)
            throw new AssistantCompositionException("VBX-COMP-002", "WakeupGate has already been registered for this builder.");

        VoiceAssistantWakeupOptions options = VoiceAssistantOptionsCloner.CloneWakeup(_options.Wakeup);
        if (configure is not null)
        {
            _configuring = true;
            try { configure(options); }
            finally { _configuring = false; }
            options = VoiceAssistantOptionsCloner.CloneWakeup(options);
        }

        VoiceAssistantOptionsCloner.CopyWakeup(options, _options.Wakeup);
        _wakeup = wakeup;
        return this;
    }

    /// <summary>注册并启用在线流式多说话人声纹验证（覆盖已安装的唤醒、播放期打断与连续对话单讲）。</summary>
    public VoiceAssistantBuilder AddSpeakerVerification(IStreamingSpeakerService speaker, Action<VoiceAssistantSpeakerOptions>? configure = null)
    {
        EnsureMutable();
        ArgumentNullException.ThrowIfNull(speaker);
        if (_speaker is not null)
            throw new AssistantCompositionException("VBX-COMP-002", "SpeakerEvidence has already been registered for this builder.");

        VoiceAssistantSpeakerOptions options = VoiceAssistantOptionsCloner.CloneSpeaker(_options.Speaker);
        if (configure is not null)
        {
            _configuring = true;
            try { configure(options); }
            finally { _configuring = false; }
            options = VoiceAssistantOptionsCloner.CloneSpeaker(options);
        }

        VoiceAssistantOptionsCloner.CopySpeaker(options, _options.Speaker);
        _speaker = speaker;
        return this;
    }

    public VoiceAssistantBuilder AddAcousticMetrics(IAcousticProcessingMetricsSource metricsSource)
    {
        EnsureMutable();
        _acousticMetricsSource = SetOnce(_acousticMetricsSource, metricsSource, "AcousticMetricsSource");
        return this;
    }

    public VoiceAssistantBuilder AddBargeIn(IAcousticPathDelayEstimatorFactory delayEstimatorFactory, Action<VoiceAssistantBargeInOptions>? configure = null)
    {
        EnsureMutable();
        ArgumentNullException.ThrowIfNull(delayEstimatorFactory);
        EnsureBargeInUnset();

        VoiceAssistantBargeInOptions options = VoiceAssistantOptionsCloner.CloneBargeIn(_options.BargeIn);
        if (configure is not null)
        {
            _configuring = true;
            try { configure(options); }
            finally { _configuring = false; }
            options = VoiceAssistantOptionsCloner.CloneBargeIn(options);
        }

        VoiceAssistantOptionsCloner.CopyBargeIn(options, _options.BargeIn);
        _acousticPathDelayEstimatorFactory = delayEstimatorFactory;
        _bargeInSpecified = true;
        return this;
    }

    public VoiceAssistantBuilder UseOptions(Action<VoiceAssistantOptions> configure)
    {
        EnsureMutable();
        ArgumentNullException.ThrowIfNull(configure);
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
        EnsureMutable();
        ArgumentNullException.ThrowIfNull(tuning);
        _tuning = tuning;
        return this;
    }

    public VoiceAssistant Build()
    {
        ClaimBuildOnce();
        VoiceAssistantBuildContext context = BuildContext(ResolveDefaultTimeProvider());
        return new VoiceAssistant(context);
    }

    internal VoiceAssistant BuildForBenchmark(
        TimeProvider timeProvider,
        VoiceAssistantBenchmarkProbe benchmarkProbe,
        ILogger<VoiceAssistant>? logger = null,
        IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory = null,
        SpeakerPurposeSet? speakerPurposesOverride = null)
    {
        ClaimBuildOnce();
        ArgumentNullException.ThrowIfNull(timeProvider);
        ArgumentNullException.ThrowIfNull(benchmarkProbe);
        VoiceAssistantBuildContext context = BuildContext(timeProvider, benchmarkProbe, logger, playbackBargeInDetectorFactory, speakerPurposesOverride);
        return new VoiceAssistant(context);
    }

    public static void ValidateOptions(VoiceAssistantOptions options)
    {
        VoiceAssistantValidator.ValidateAllOptions(options, nameof(options));
        VoiceAssistantValidator.ValidateAllTuning(AssistantTuning.Default, options, nameof(options));
    }

    // Composition root's sole sanctioned TimeProvider.System resolution point (whitelisted in IL boundary tests).
    private static TimeProvider ResolveDefaultTimeProvider() => TimeProvider.System;

    private VoiceAssistantBuildContext BuildContext(
        TimeProvider effectiveTimeProvider,
        VoiceAssistantBenchmarkProbe? benchmarkProbe = null,
        ILogger<VoiceAssistant>? logger = null,
        IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory = null,
        SpeakerPurposeSet? speakerPurposesOverride = null)
    {
        IAssistantAudioFrontend audio = CreateAudioFrontend(effectiveTimeProvider);
        try
        {
            IVoiceActivityDetectionService turnBoundary = Require(_turnBoundary, "VBX-COMP-001", "TurnBoundary");
            IStreamingAsrService recognition = Require(_recognition, "VBX-COMP-001", "SpeechRecognition");
            if (_conversation is null && _conversationFactory is null)
                throw new AssistantCompositionException("VBX-COMP-001", "Required role 'Conversation' is missing before Build.");
            IStreamingTtsService synthesis = Require(_speechSynthesis, "VBX-COMP-001", "SpeechSynthesis");
            VoiceAssistantOptions options = VoiceAssistantOptionsCloner.Clone(_options);
            ILoggerFactory loggerFactory = _loggerFactory ?? NullLoggerFactory.Instance;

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
                LoggerFactory = loggerFactory,
                Logger = logger ?? loggerFactory.CreateLogger<VoiceAssistant>(),
                DetectorLogger = _bargeInSpecified ? loggerFactory.CreateLogger<RenderAwarePlaybackBargeInDetector>() : null,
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

    private void ClaimBuildOnce()
    {
        if (_configuring)
            throw new AssistantCompositionException("VBX-COMP-002", "VoiceAssistantBuilder cannot be re-entered while an options callback is executing.");
        if (Interlocked.Exchange(ref _buildClaimed, 1) != 0)
            throw new AssistantCompositionException("VBX-COMP-002", "VoiceAssistantBuilder has already been built and cannot be reused or modified.");
    }

    private void EnsureMutable()
    {
        if (Volatile.Read(ref _buildClaimed) != 0)
            throw new AssistantCompositionException("VBX-COMP-002", "VoiceAssistantBuilder has already been built and cannot be reused or modified.");
        if (_configuring)
            throw new AssistantCompositionException("VBX-COMP-002", "VoiceAssistantBuilder cannot be re-entered while an options callback is executing.");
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
