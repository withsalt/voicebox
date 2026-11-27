namespace VoiceBox.Assistant.Runtime.Contracts;

/// <summary>Supervises module-owned background tasks so runtime stop can await them.</summary>
internal interface IRuntimeTaskTracker
{
    void Track(Task task, string taskName, long? ownerTurnId = null);
}
