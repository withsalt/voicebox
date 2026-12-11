using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Modules.Wakeup.Controllers;

namespace VoiceBox.Assistant.Modules.Wakeup.Models;

/// <summary>
/// Wake-mode outcome returned by <see cref="WakeupSessionGate"/>. It lives beside the concrete session gate so callers
/// can consume the decision without reaching into its internal state.
/// </summary>
internal readonly record struct WakeupTimeoutDecision(AssistantWakeMode OldMode, AssistantWakeMode NewMode, bool ModeChanged);
