using VoiceBox.Assistant.Api.Events;

namespace VoiceBox.Assistant.Modules.Recognition.Contracts;

/// <summary>
/// Non-blocking preview publication sink consumed by <see cref="Controllers.RecognitionSession"/>
/// under its leaf lock. Isolates recognition from runtime snapshot stores and publication queues.
/// </summary>
internal interface IRecognitionPreviewSink
{
    bool AllowsPublish(long turnId);

    void Publish(UserSpeakingEventArgs args);
}
