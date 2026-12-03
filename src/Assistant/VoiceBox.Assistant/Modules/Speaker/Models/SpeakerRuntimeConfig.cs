using VoiceBox.Assistant.Api.Configuration;
using VoiceBox.Core.Services.SpeakerService;

namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>
/// Validated build-time inputs for creating the online <see cref="Controllers.SpeakerVerifier"/>.
/// Effective purposes are computed once by the capability graph.
/// </summary>
internal sealed record SpeakerRuntimeConfig(ISpeakerService Service, VoiceAssistantSpeakerOptions Options, SpeakerPurposeSet EffectivePurposes);
