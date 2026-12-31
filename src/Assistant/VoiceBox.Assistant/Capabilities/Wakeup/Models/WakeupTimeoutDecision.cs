using VoiceBox.Assistant.Api.State;

namespace VoiceBox.Assistant.Capabilities.Wakeup.Models;

/// <summary>唤醒模式超时或手动退回待唤醒态的决策结果。</summary>
internal readonly record struct WakeupTimeoutDecision(AssistantWakeMode OldMode, AssistantWakeMode NewMode, bool ModeChanged);
