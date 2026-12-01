using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using System.Security.Cryptography;
using System.Text;
using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Assistant.Composition.Exceptions;
using VoiceBox.Assistant.Composition.Plans;
using VoiceBox.Assistant.Composition.Wiring;
using VoiceBox.Assistant.Diagnostics.Metrics;
using VoiceBox.Assistant.Modules.AudioFrontend.Adapters;
using VoiceBox.Assistant.Modules.AudioFrontend.Contracts;
using VoiceBox.Assistant.Modules.AudioFrontend.Models;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware;
using VoiceBox.Assistant.Modules.Playback;
using VoiceBox.Assistant.Modules.Recognition.Adapters;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Assistant.Modules.Speaker;
using VoiceBox.Assistant.Modules.Speaker.Models;
using VoiceBox.Assistant.Modules.TurnBoundary;
using VoiceBox.Assistant.Modules.Wakeup;
using VoiceBox.Core.Services.AcousticProcessing;
using VoiceBox.Core.Services.ASRService;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Core.Services.TTSService;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Core.Services.WakeupService;
using VoiceBox.Assistant.Composition.Configuration;
using VoiceBox.Assistant.Modules.TurnBoundary.Adapters;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;
using VoiceBox.Assistant.Modules.Speaker.Controllers;
using VoiceBox.Assistant.Modules.BargeIn.RenderAware.Controllers;
using VoiceBox.Assistant.Modules.Playback.Adapters;

namespace VoiceBox.Assistant.Composition.Graph;

/// <summary>
/// Build-time graph only. The validator turns this into immutable plans; this type is never held
/// by the Runtime and exposes no capability lookup API.
/// </summary>
internal sealed class AssistantCapabilityGraph
{
    private readonly AssistantCompositionProfile _profile;
    private readonly IAssistantAudioFrontend _audio;
    private readonly IVoiceActivityDetectService _turnBoundary;
    private readonly IStreamASRService _recognition;
    private readonly IConversationSession _responseGeneration;
    private readonly IStreamTTSService _speechSynthesis;
    private readonly IWakeupService? _wakeup;
    private readonly ISpeakerService? _speaker;
    private readonly IAcousticProcessingMetricsSource? _acousticDiagnostics;
    private readonly IAcousticPathDelayEstimatorFactory? _acousticPathDelayEstimatorFactory;
    private readonly VoiceAssistantOptions _options;
    private readonly ILogger _detectorLogger;
    private readonly TimeProvider? _timeProvider;

    public AssistantCapabilityGraph(
        AssistantCompositionProfile profile,
        IAssistantAudioFrontend audio,
        IVoiceActivityDetectService turnBoundary,
        IStreamASRService recognition,
        IConversationSession responseGeneration,
        IStreamTTSService speechSynthesis,
        IWakeupService? wakeup,
        ISpeakerService? speaker,
        IAcousticProcessingMetricsSource? acousticDiagnostics,
        VoiceAssistantOptions options,
        ILogger? detectorLogger = null,
        TimeProvider? timeProvider = null,
        IAcousticPathDelayEstimatorFactory? acousticPathDelayEstimatorFactory = null)
    {
        _detectorLogger = detectorLogger ?? NullLogger.Instance;
        _timeProvider = timeProvider;
        _profile = profile;
        _audio = audio ?? throw new ArgumentNullException(nameof(audio));
        _turnBoundary = turnBoundary ?? throw new ArgumentNullException(nameof(turnBoundary));
        _recognition = recognition ?? throw new ArgumentNullException(nameof(recognition));
        _responseGeneration = responseGeneration ?? throw new ArgumentNullException(nameof(responseGeneration));
        _speechSynthesis = speechSynthesis ?? throw new ArgumentNullException(nameof(speechSynthesis));
        _wakeup = wakeup;
        _speaker = speaker;
        _acousticDiagnostics = acousticDiagnostics;
        _acousticPathDelayEstimatorFactory = acousticPathDelayEstimatorFactory;
        _options = options ?? throw new ArgumentNullException(nameof(options));
    }

    /// <summary>
    /// Online identity is gated by <see cref="SpeakerConfirmationOptions.Enable"/>. When it is off,
    /// no purpose is effective. When it is on, each installed scene (KWS, barge-in, continuous
    /// listening) uses the shared confirmation policy.
    /// </summary>
    internal SpeakerPurposeSet EffectiveSpeakerPurposes
        => _options.Speaker.Confirmation?.Enable == true
            ? new SpeakerPurposeSet(Wakeup: _options.Wakeup.Enable, BargeInCommand: _options.BargeIn.Enable, SingleTalk: true)
            : SpeakerPurposeSet.None;

    private bool OnlineSpeakerInstalled => EffectiveSpeakerPurposes.Any;

    public AssistantComposition ValidateAndCreateComposition()
    {
        VoiceAssistantOptionsValidator.Validate(_options, "options");
        ValidateAudioFormat();
        ValidateOptionalCapabilities();
        if (OnlineSpeakerInstalled)
        {
            VoiceAssistantOptionsValidator.ValidateSpeakerGeometry(_options, _speaker!, EffectiveSpeakerPurposes, "options");
        }

        var speechSynthesis = new SpeechSynthesisStreamAdapter(_speechSynthesis, _options.TtsVoice, _options.TtsSpeed);
        var audioFormat = new AssistantAudioFormat(_audio.Input, speechSynthesis.OutputSampleRate, speechSynthesis.OutputChannels);
        var runtime = new AssistantRuntimePlan(
            _audio,
            new VadTurnBoundaryAdapter(_turnBoundary),
            new StreamRecognitionProviderAdapter(_recognition),
            _responseGeneration,
            speechSynthesis,
            _wakeup is null
                ? null
                : new WakeupModuleFactory(_wakeup, audioFormat, _options),
            OnlineSpeakerInstalled
                ? new SpeakerModuleFactory(_speaker!, _options.Speaker, EffectiveSpeakerPurposes)
                : null,
            _acousticDiagnostics is null
                ? null
                : new AcousticProcessingDiagnosticsAdapter(_acousticDiagnostics),
            _options.BargeIn.Enable
                ? new RenderAwarePlaybackBargeInDetectorFactory(
                    _options.BargeIn,
                    _acousticPathDelayEstimatorFactory!,
                    _detectorLogger,
                    _timeProvider)
                : null);
        runtime.Ownership = CreateOwnershipPlan();
        IReadOnlyList<AssistantLifecycleParticipant> lifecycle = CreateLifecyclePlan();
        return new AssistantComposition(runtime, new ModuleLifecyclePlan(lifecycle), CreateSnapshot());
    }

    private void ValidateAudioFormat()
    {
        IAssistantAudioInput input = _audio.Input;
        IAssistantAudioOutput output = _audio.Output;
        if (input.SampleRate == 0 || input.ChannelCount == 0 || output.SampleRate == 0 || output.ChannelCount == 0)
        {
            throw new AssistantCompositionException(
                "VBX-COMP-005",
                "Audio capture and playback must declare non-zero sample rate and channel count.");
        }

        if (!_audio.SupportsSimultaneousCapturePlayback &&
            (input.SampleRate != output.SampleRate ||
             input.ChannelCount != output.ChannelCount ||
             input.SampleFormat != output.SampleFormat))
        {
            throw new AssistantCompositionException(
                "VBX-COMP-006",
                "Split audio capture and playback formats must match before Runtime startup.");
        }
    }

    private void ValidateOptionalCapabilities()
    {
        if (_options.Wakeup.Enable && _wakeup is null)
        {
            throw new AssistantCompositionException(
                "VBX-COMP-003",
                "Wakeup is requested but no typed IWakeupService registration was provided.");
        }

        if (_options.Speaker.Confirmation?.Enable == true)
        {
            if (_speaker is null)
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-004",
                    "Speaker.Confirmation.Enable requires owner-speaker verification but no typed ISpeakerService registration was provided.");
            }
            if (!_audio.SupportsSpeakerCaptureTimeline || _audio.SpeakerCapture is null)
            {
                throw new AssistantCompositionException(
                    "VBX-COMP-013",
                    "Online speaker verification requires the identity capture tap (after the capture processor, before any independent DNR) with its own source timeline; the selected audio frontend does not provide it.");
            }
        }

        if (_options.BargeIn.Enable &&
            (!_audio.SupportsSimultaneousCapturePlayback || !_audio.SupportsRenderReference || !_audio.SupportsProcessedCaptureTimeline))
        {
            throw new AssistantCompositionException(
                "VBX-COMP-008",
                "Barge-in requires simultaneous capture/playback, render reference, and processed capture timeline.");
        }

        if (_options.BargeIn.Enable && _acousticPathDelayEstimatorFactory is null)
        {
            throw new AssistantCompositionException(
                "VBX-COMP-012",
                "Barge-in requires an IAcousticPathDelayEstimatorFactory registration.");
        }

        if (EffectiveSpeakerPurposes.SingleTalk && !_audio.SupportsProcessedCaptureTimeline)
        {
            throw new AssistantCompositionException(
                "VBX-COMP-015",
                "Speaker.Confirmation.Enable requires a locatable processed-capture source timeline so VAD chunks can be mapped to the identity query range.");
        }

        if (_wakeup is not null && !_audio.SupportsProcessedCaptureTimeline)
        {
            throw new AssistantCompositionException("VBX-COMP-009", "Wakeup requires the declared processed capture timeline.");
        }
    }

    /// <summary>
    /// Start order: every consumer of audio is ready before the frontend produces its first frame,
    /// so no identity or keyword evidence is lost to a start-up window; stop runs strictly in reverse
    /// (audio first). Only effectively enabled modules participate.
    /// </summary>
    private IReadOnlyList<AssistantLifecycleParticipant> CreateLifecyclePlan()
    {
        var participants = new List<AssistantLifecycleParticipant>();
        if (_responseGeneration is IConversationLifecycle)
            participants.Add(AssistantLifecycleParticipant.ResponseGeneration);
        if (OnlineSpeakerInstalled)
            participants.Add(AssistantLifecycleParticipant.SpeakerEvidence);
        if (_wakeup is not null)
            participants.Add(AssistantLifecycleParticipant.WakeupGate);
        if (_options.BargeIn.Enable)
            participants.Add(AssistantLifecycleParticipant.BargeIn);
        participants.Add(AssistantLifecycleParticipant.AudioFrontend);
        return Array.AsReadOnly(participants.ToArray());
    }

    private AssistantCompositionSnapshot CreateSnapshot()
    {
        var capabilities = new List<AssistantCapability>
        {
            AssistantCapability.AudioCapture,
            AssistantCapability.AudioPlayback,
            AssistantCapability.CaptureTimeline,
            AssistantCapability.TurnBoundary,
            AssistantCapability.SpeechRecognition,
            AssistantCapability.ResponseGeneration,
            AssistantCapability.SpeechSynthesis,
        };
        if (_audio.SupportsSimultaneousCapturePlayback)
            capabilities.Add(AssistantCapability.SimultaneousCapturePlayback);
        if (_audio.SupportsRenderReference)
            capabilities.Add(AssistantCapability.RenderReference);
        if (_audio.SupportsProcessedCaptureTimeline)
            capabilities.Add(AssistantCapability.ProcessedCaptureTimeline);
        if (_audio.SupportsProcessedCaptureTimeline)
            capabilities.Add(AssistantCapability.CaptureProcessorStage);
        if (_audio.SupportsSpeakerCaptureTimeline)
            capabilities.Add(AssistantCapability.SpeakerCaptureTimeline);
        if (_acousticDiagnostics is not null)
            capabilities.Add(AssistantCapability.AcousticProcessingDiagnostics);
        if (_wakeup is not null)
            capabilities.Add(AssistantCapability.WakeupGate);
        if (OnlineSpeakerInstalled)
            capabilities.Add(AssistantCapability.SpeakerEvidence);
        if (_options.BargeIn.Enable)
            capabilities.Add(AssistantCapability.BargeIn);

        string[] diagnosticCapabilities = capabilities.Select(static capability => capability.ToString()).ToArray();
        return new AssistantCompositionSnapshot(
            _profile.ToString(),
            Array.AsReadOnly(diagnosticCapabilities),
            ComputeCapabilityGraphHash(diagnosticCapabilities))
        {
            Ownership = CreateOwnershipPlan(),
        };
    }

    internal static string ComputeCapabilityGraphHash(IEnumerable<string> capabilities)
    {
        string canonical = string.Join('\n', capabilities.Order(StringComparer.Ordinal));
        return ComputeHex(canonical);
    }

    private static string ComputeHex(string value)
    {
        ArgumentNullException.ThrowIfNull(value);
        return Convert.ToHexString(SHA256.HashData(Encoding.UTF8.GetBytes(value))).ToLowerInvariant();
    }

    private IReadOnlyList<ModuleOwnership> CreateOwnershipPlan()
    {
        var ownership = new List<ModuleOwnership>
        {
            new("AudioFrontend.Record", ResourceOwnership.Borrowed),
            new("AudioFrontend.Playback", ResourceOwnership.Borrowed),
            new("TurnBoundary.Provider", ResourceOwnership.Borrowed),
            new("Recognition.Provider", ResourceOwnership.Borrowed),
            new("ResponseGeneration.Provider", ResourceOwnership.Borrowed),
            new("SpeechSynthesis.Provider", ResourceOwnership.Borrowed),
        };
        // Only an Assistant-created frontend adapter is owned; a duplex frontend borrows the
        // provider and therefore contributes no owned lifecycle participant.
        if (_audio is SplitAssistantAudioFrontend)
            ownership.Add(new ModuleOwnership("AudioFrontend.Adapter", ResourceOwnership.AssistantOwned));
        if (_wakeup is not null)
        {
            ownership.Add(new ModuleOwnership("Wakeup.Provider", ResourceOwnership.Borrowed));
            ownership.Add(new ModuleOwnership("Wakeup.Module", ResourceOwnership.AssistantOwned));
        }
        if (OnlineSpeakerInstalled)
        {
            ownership.Add(new ModuleOwnership("Speaker.Provider", ResourceOwnership.Borrowed));
            ownership.Add(new ModuleOwnership("Speaker.Module", ResourceOwnership.AssistantOwned));
        }
        if (_options.BargeIn.Enable)
            ownership.Add(new ModuleOwnership("BargeIn.Module", ResourceOwnership.AssistantOwned));
        return Array.AsReadOnly(ownership.ToArray());
    }
}
