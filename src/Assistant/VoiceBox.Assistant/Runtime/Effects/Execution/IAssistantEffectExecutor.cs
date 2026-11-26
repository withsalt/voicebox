using VoiceBox.Assistant.Kernel.Effects;

namespace VoiceBox.Assistant.Runtime.Effects.Execution;

internal interface IAssistantEffectExecutor
{
    ValueTask ExecuteAsync(AssistantEffect effect, CancellationToken cancellationToken = default);
}
