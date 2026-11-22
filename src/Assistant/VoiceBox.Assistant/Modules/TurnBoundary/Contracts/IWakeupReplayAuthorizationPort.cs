namespace VoiceBox.Assistant.Modules.TurnBoundary.Contracts;

/// <summary>
/// Marks the synchronous VAD observation that replays audio already authorized by the initial
/// wake-word speaker gate. A speech start captures the marker when it is admitted to the control
/// loop, so later speech candidates still run the normal SingleTalk verification.
/// </summary>
internal interface IWakeupReplayAuthorizationPort
{
    void BeginWakeupReplay();

    void EndWakeupReplay();
}
