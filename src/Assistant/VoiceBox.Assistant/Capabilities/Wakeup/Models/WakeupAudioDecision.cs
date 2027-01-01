using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Models.Buffering;
using VoiceBox.Core.Services.WakeupService.Models;

namespace VoiceBox.Assistant.Capabilities.Wakeup.Models;

internal readonly record struct WakeupAudioDecision(
    WakeupAudioRoute Route,
    AudioSegment ReplaySegment,
    AudioSegment WakeAnchor,
    WakeupEventArgs? Wakeup,
    WakeupTriggerKind TriggerKind,
    AssistantWakeMode OldMode,
    AssistantWakeMode NewMode,
    bool ModeChanged,
    string? MatchedUserId = null,
    long WakeEndSample = 0,
    long WakeupGeneration = 0,
    long PostWakeGuardEndSample = 0);
