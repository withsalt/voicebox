using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control.Models;

namespace VoiceBox.Assistant.Runtime.Control.Contracts;

internal interface IControlMailboxHandler
{
    ControlVerdict HandleMessage(ControlMessage message);

    void HandleTerminalFault(AssistantFailure failure);
}
