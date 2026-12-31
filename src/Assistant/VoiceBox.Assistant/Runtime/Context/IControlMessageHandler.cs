using VoiceBox.Assistant.CoreDomain.State;

namespace VoiceBox.Assistant.Runtime.Context;

internal interface IControlMessageHandler
{
    ControlVerdict HandleMessage(ControlMessage message);

    void HandleTerminalFault(AssistantFailure failure);
}
