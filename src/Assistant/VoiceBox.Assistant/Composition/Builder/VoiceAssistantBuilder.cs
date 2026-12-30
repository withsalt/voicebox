using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Composition.Wiring.Models;
using VoiceBox.Assistant.Configuration;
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
    private AssistantInternalOptions _internalOptions = new();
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

    public VoiceAssistantBuilder UseVad(IVoiceActivityDetectService turnBoundary)
    {
        _turnBoundary = SetOnce(_turnBoundary, turnBoundary, "TurnBoundary");
        return this;
    }

    public VoiceAssistantBuilder UseAsr(IStreamASRService recognition)
    {
        _recognition = SetOnce(_recognition, recognition, "SpeechRecognition");
        return this;
    }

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

    public VoiceAssistantBuilder AddWakeup(IWakeupService wakeup, int? preRollMs = null)
    {
        EnsureNotConfiguring();
        _wakeup = SetOnce(_wakeup, wakeup, "WakeupGate");
        if (preRollMs is { } value)
            _options.WakeupPreRollMs = value;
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

        VoiceAssistantSpeakerOptions options = SpeakerInternalOptions.ClonePublic(_options.Speaker);
        if (configure is not null)
        {
            _configuring = true;
            try { configure(options); }
            finally { _configuring = false; }
            options = SpeakerInternalOptions.ClonePublic(options);
        }

        _options.Speaker = options;
        _speaker = speaker;
        return this;
    }

    public VoiceAssistantBuilder AddAcousticMetricsSource(IAcousticProcessingMetricsSource metricsSource)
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

        VoiceAssistantBargeInOptions options = BargeInInternalOptions.ClonePublic(_options.BargeIn);
        if (configure is not null)
        {
            _configuring = true;
            try { configure(options); }
            finally { _configuring = false; }
            options = BargeInInternalOptions.ClonePublic(options);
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

        VoiceAssistantOptions options = AssistantInternalOptions.ClonePublic(_options);
        _configuring = true;
        try { configure(options); }
        finally { _configuring = false; }
        EnsureOptionsUnset();
        _options = AssistantInternalOptions.ClonePublic(options);
        _optionsSpecified = true;
        return this;
    }

    internal VoiceAssistantBuilder UseInternalOptions(Action<AssistantInternalOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(configure);
        EnsureNotConfiguring();

        AssistantInternalOptions internalOptions = _internalOptions.Clone();
        _configuring = true;
        try { configure(internalOptions); }
        finally { _configuring = false; }
        _internalOptions = internalOptions.Clone();
        return this;
    }

    public VoiceAssistant Build() => new(BuildContext());

    internal VoiceAssistant BuildForBenchmark(
        TimeProvider timeProvider,
        VoiceAssistantBenchmarkProbe benchmarkProbe,
        ILogger<VoiceAssistant>? logger = null,
        IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory = null,
        SpeakerPurposeSet? speakerPurposesOverride = null,
        VoiceAssistantBenchmarkProbe.BenchmarkTuningOverrides? tuningOverrides = null)
    {
        ArgumentNullException.ThrowIfNull(timeProvider);
        ArgumentNullException.ThrowIfNull(benchmarkProbe);
        return new VoiceAssistant(BuildContext(timeProvider, benchmarkProbe, logger, playbackBargeInDetectorFactory, speakerPurposesOverride, tuningOverrides));
    }

    public static void ValidateOptions(VoiceAssistantOptions options)
    {
        VoiceAssistantValidator.ValidateOptions(options, nameof(options));
        VoiceAssistantValidator.ValidateInternalOptions(new AssistantInternalOptions(), options, nameof(options));
    }

    private VoiceAssistantBuildContext BuildContext(
        TimeProvider? timeProvider = null,
        VoiceAssistantBenchmarkProbe? benchmarkProbe = null,
        ILogger<VoiceAssistant>? logger = null,
        IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory = null,
        SpeakerPurposeSet? speakerPurposesOverride = null,
        VoiceAssistantBenchmarkProbe.BenchmarkTuningOverrides? tuningOverrides = null)
    {
        EnsureNotConfiguring();
        TimeProvider effectiveTimeProvider = timeProvider ?? TimeProvider.System;
        IAssistantAudioFrontend audio = CreateAudioFrontend(effectiveTimeProvider);
        try
        {
            IVoiceActivityDetectService turnBoundary = Require(_turnBoundary, "VBX-COMP-001", "TurnBoundary");
            IStreamASRService recognition = Require(_recognition, "VBX-COMP-001", "SpeechRecognition");
            IConversationSession conversation = Require(_conversation, "VBX-COMP-001", "Conversation");
            IStreamTTSService synthesis = Require(_speechSynthesis, "VBX-COMP-001", "SpeechSynthesis");
            VoiceAssistantOptions options = AssistantInternalOptions.ClonePublic(_options);
            AssistantInternalOptions internalOptions = _internalOptions.Clone();
            internalOptions.WakeupEnabled = _wakeup is not null;
            internalOptions.BargeInEnabled = _bargeInSpecified;
            internalOptions.SpeakerVerificationEnabled = _speaker is not null;
            tuningOverrides?.ApplyTo(internalOptions);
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
                InternalOptions = internalOptions,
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
