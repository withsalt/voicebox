using System.Threading.Channels;
using VoiceBox.Assistant.Modules.Playback.Formatting;

namespace VoiceBox.Assistant.Modules.Playback.Buffering;

internal sealed class SpeakableSentenceQueue
{
    private readonly SentenceSplitter _splitter;
    private readonly Channel<SentenceItem> _sentences;
    private readonly List<string> _pendingSentences = [];

    public SpeakableSentenceQueue(int minSentenceChars)
    {
        _splitter = new SentenceSplitter(minSentenceChars);
        _sentences = Channel.CreateUnbounded<SentenceItem>(new UnboundedChannelOptions
        {
            SingleReader = true,
            SingleWriter = true,
            AllowSynchronousContinuations = false,
        });
    }

    public ChannelReader<SentenceItem> Reader => _sentences.Reader;

    public ValueTask WriteAsync(string text, CancellationToken cancellationToken)
    {
        if (cancellationToken.IsCancellationRequested)
            return ValueTask.FromCanceled(cancellationToken);

        string speakable = TtsTextSanitizer.Clean(text);
        if (string.IsNullOrEmpty(speakable))
            return ValueTask.CompletedTask;

        _pendingSentences.Clear();
        _splitter.Push(speakable, _pendingSentences);
        if (_pendingSentences.Count == 0)
            return ValueTask.CompletedTask;

        for (int i = 0; i < _pendingSentences.Count; i++)
        {
            if (!_sentences.Writer.TryWrite(new SentenceItem(_pendingSentences[i], Completion: null)))
                return WriteRemainingSlowAsync(i, cancellationToken);
        }

        _pendingSentences.Clear();
        return ValueTask.CompletedTask;
    }

    public ValueTask CompleteAsync(CancellationToken cancellationToken)
    {
        ValueTask flushTask = FlushAsync(completion: null, cancellationToken);
        if (flushTask.IsCompletedSuccessfully)
        {
            _sentences.Writer.TryComplete();
            return ValueTask.CompletedTask;
        }

        return CompleteSlowAsync(flushTask);
    }

    public ValueTask FlushAsync(TaskCompletionSource? completion, CancellationToken cancellationToken)
    {
        if (cancellationToken.IsCancellationRequested)
            return ValueTask.FromCanceled(cancellationToken);

        string? tail = _splitter.Flush();
        if (!string.IsNullOrWhiteSpace(tail))
        {
            var item = new SentenceItem(tail, completion);
            return _sentences.Writer.TryWrite(item) ? ValueTask.CompletedTask : _sentences.Writer.WriteAsync(item, cancellationToken);
        }

        if (completion is not null)
        {
            var item = new SentenceItem(Text: null, completion);
            return _sentences.Writer.TryWrite(item) ? ValueTask.CompletedTask : _sentences.Writer.WriteAsync(item, cancellationToken);
        }

        return ValueTask.CompletedTask;
    }

    public void Fail(Exception exception) => _sentences.Writer.TryComplete(exception);

    private async ValueTask WriteRemainingSlowAsync(int startIndex, CancellationToken cancellationToken)
    {
        try
        {
            for (int i = startIndex; i < _pendingSentences.Count; i++)
                await _sentences.Writer.WriteAsync(new SentenceItem(_pendingSentences[i], Completion: null), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _pendingSentences.Clear();
        }
    }

    private async ValueTask CompleteSlowAsync(ValueTask flushTask)
    {
        await flushTask.ConfigureAwait(false);
        _sentences.Writer.TryComplete();
    }

    internal readonly record struct SentenceItem(string? Text, TaskCompletionSource? Completion);
}
