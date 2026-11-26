using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Diagnostics.Metrics;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Contracts;
using VoiceBox.Assistant.Modules.Playback.Contracts;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Modules.Speaker.Contracts;
using VoiceBox.Assistant.Modules.TurnBoundary.Contracts;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;

namespace VoiceBox.Assistant.Composition.Plans;

internal sealed class AssistantRuntimePlan
{
    public AssistantRuntimePlan(
        IAssistantAudioFrontend audio,
        ITurnBoundarySource turnBoundary,
        IRecognitionProviderAdapter recognition,
        IConversationSession responseGeneration,
        ISpeechSynthesisStreamPort speechSynthesis,
        WakeupModuleFactory? wakeup,
        ISpeakerModuleFactory? speaker,
        AcousticProcessingDiagnosticsAdapter? acousticDiagnostics,
        IPlaybackBargeInDetectorFactory? playbackBargeInDetectorFactory)
    {
        Audio = audio ?? throw new ArgumentNullException(nameof(audio));
        TurnBoundary = turnBoundary ?? throw new ArgumentNullException(nameof(turnBoundary));
        Recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));
        ResponseGeneration = responseGeneration ?? throw new ArgumentNullException(nameof(responseGeneration));
        SpeechSynthesis = speechSynthesis ?? throw new ArgumentNullException(nameof(speechSynthesis));
        Wakeup = wakeup;
        Speaker = speaker;
        AcousticDiagnostics = acousticDiagnostics;
        PlaybackBargeInDetectorFactory = playbackBargeInDetectorFactory;
    }

    public IAssistantAudioFrontend Audio { get; }

    public ITurnBoundarySource TurnBoundary { get; }

    public IRecognitionProviderAdapter Recognition { get; }

    public IConversationSession ResponseGeneration { get; }

    public ISpeechSynthesisStreamPort SpeechSynthesis { get; }

    public WakeupModuleFactory? Wakeup { get; }

    public ISpeakerModuleFactory? Speaker { get; }

    public AcousticProcessingDiagnosticsAdapter? AcousticDiagnostics { get; }

    /// <summary>
    /// Concrete render-aware detector selection is a composition decision; the Runtime consumes
    /// only the typed factory port.
    /// </summary>
    public IPlaybackBargeInDetectorFactory? PlaybackBargeInDetectorFactory { get; }

    public IReadOnlyList<ModuleOwnership> Ownership { get; internal set; } = Array.AsReadOnly(Array.Empty<ModuleOwnership>());
}
