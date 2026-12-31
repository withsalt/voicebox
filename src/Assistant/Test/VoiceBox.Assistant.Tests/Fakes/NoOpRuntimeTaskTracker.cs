using VoiceBox.Assistant.CoreDomain.Context;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class NoOpRuntimeTaskTracker : IRuntimeTaskTracker
{
    public void Track(Task task, string taskName, long? ownerTurnId = null) { }
}
