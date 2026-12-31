namespace VoiceBox.Assistant.Runtime.Users;

internal sealed class UserSessionActivatedEventArgs(UserSessionActivation activation) : EventArgs
{
    public UserSessionActivation Activation { get; } = activation;
}
