using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Capabilities.AudioFrontend.Contracts;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Contracts;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.CoreDomain.Configuration;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Assistant.Runtime.Diagnostics;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.AsrService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.TtsService;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.WakeupService;

namespace VoiceBox.Assistant.Composition.Wiring;

internal sealed class VoiceAssistantBuildContext
{
    public required IAssistantAudioFrontend Audio { get; init; }

    public required IVoiceActivityDetectionService TurnBoundary { get; init; }

    public required IStreamingAsrService Recognition { get; init; }

    public IConversationSession? Conversation { get; init; }

    public IConversationSessionFactory? ConversationFactory { get; init; }

    public required IStreamingTtsService SpeechSynthesis { get; init; }

    public IWakeupService? Wakeup { get; init; }

    public IStreamingSpeakerService? Speaker { get; init; }

    public IAcousticProcessingMetricsSource? AcousticMetrics { get; init; }

    public required VoiceAssistantOptions Options { get; init; }

    public AssistantTuning Tuning { get; init; } = AssistantTuning.Default;

    public bool BargeInEnabled { get; init; }

    public bool WakeupEnabled => Wakeup is not null;

    public bool SpeakerVerificationEnabled => Speaker is not null;

    public required ILoggerFactory LoggerFactory { get; init; }

    public required ILogger Logger { get; init; }

    public ILogger? DetectorLogger { get; init; }

    public required TimeProvider TimeProvider { get; init; }

    public IAcousticPathDelayEstimatorFactory? AcousticPathDelayEstimatorFactory { get; init; }

    public IPlaybackBargeInDetectorFactory? PlaybackBargeInDetectorFactory { get; init; }

    public SpeakerPurposeSet? SpeakerPurposesOverride { get; init; }

    public VoiceAssistantBenchmarkProbe? BenchmarkProbe { get; init; }
}
