using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control.Models;

namespace VoiceBox.Assistant.Runtime.Control.Contracts;

internal interface IControlMailboxHandler
{
    ValueTask<ControlVerdict> HandleMessageAsync(ControlMessage message, CancellationToken cancellationToken);

    void HandleTerminalFault(AssistantFailure failure);
}
