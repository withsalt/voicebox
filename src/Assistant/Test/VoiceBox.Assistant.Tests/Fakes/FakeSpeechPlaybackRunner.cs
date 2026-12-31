using System.Text;
using VoiceBox.Assistant.CoreDomain.Contracts;
using VoiceBox.Assistant.CoreDomain.Models;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeSpeechPlaybackRunner : ISpeechPlaybackRunner
{
    public bool ThrowPlaybackCanceledOnFirstDelta { get; set; }

    public List<string> PlayedTexts { get; } = [];

    public TaskCompletionSource<bool> FirstPlayCompleted { get; } = new(TaskCreationOptions.RunContinuationsAsynchronously);

    public async Task<string> PlayAsync(
        long turnId,
        IAsyncEnumerable<SpeakableTextDelta> text,
        CancellationToken cancellationToken,
        TtsSynthesisOptions? ttsOptions = null)
    {
        var sb = new StringBuilder();
        await foreach (SpeakableTextDelta delta in text.WithCancellation(cancellationToken).ConfigureAwait(false))
        {
            if (ThrowPlaybackCanceledOnFirstDelta)
                throw new ResponsePlaybackCanceledException(new OperationCanceledException("playback interrupted"));

            sb.Append(delta.Text);
            delta.SpeechBoundaryCompletion?.TrySetResult();
        }

        string spoken = sb.ToString();
        PlayedTexts.Add(spoken);
        FirstPlayCompleted.TrySetResult(true);
        return spoken;
    }
}
