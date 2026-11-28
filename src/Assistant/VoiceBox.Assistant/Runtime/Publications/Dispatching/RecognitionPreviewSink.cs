using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Kernel.Extensions;
using VoiceBox.Assistant.Modules.Recognition.Contracts;
using VoiceBox.Assistant.Runtime.Control.Contracts;

namespace VoiceBox.Assistant.Runtime.Publications.Dispatching;

/// <summary>
/// Evaluates <see cref="TurnPreviewPolicy"/> against the lock-free committed snapshot store and
/// enqueues accepted previews onto <see cref="OrderedPublicationBoundary"/> without blocking.
/// </summary>
internal sealed class RecognitionPreviewSink : IRecognitionPreviewSink
{
    private readonly ITurnStateView _turnState;
    private readonly OrderedPublicationBoundary _publications;

    public RecognitionPreviewSink(ITurnStateView turnState, OrderedPublicationBoundary publications)
    {
        _turnState = turnState ?? throw new ArgumentNullException(nameof(turnState));
        _publications = publications ?? throw new ArgumentNullException(nameof(publications));
    }

    public bool AllowsPublish(long turnId) => _turnState.Snapshot.AllowsSpeakingPreview(turnId);

    public void Publish(UserSpeakingEventArgs args)
    {
        try
        {
            _publications.RaiseUserSpeaking(args);
        }
        catch (ObjectDisposedException)
        {
        }
        catch (InvalidOperationException)
        {
        }
    }
}
