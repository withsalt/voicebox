namespace VoiceBox.Assistant.Modules.Speaker.Models;

/// <summary>Scheduling priority; higher runs first. Background learning and prefetch always yield to formal candidates.</summary>
internal enum SpeakerInferencePriority
{
    CompetitorLearning = 0,
    WakeupPrefetch = 1,
    BargeInPrefetch = 2,
    SingleTalk = 3,
    WakeupCandidate = 4,
    BargeInCommandCandidate = 5,
}
