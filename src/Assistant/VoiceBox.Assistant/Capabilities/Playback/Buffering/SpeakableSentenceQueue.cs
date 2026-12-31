using System.Threading.Channels;
using VoiceBox.Assistant.Capabilities.Playback.Formatting;

namespace VoiceBox.Assistant.Capabilities.Playback.Buffering;

/// <summary>
/// 清洗并分句写入无界短句通道（避免本地 TTS 慢时反压阻塞上游 LLM/SSE 流），通过 <see cref="ISentenceSink"/> 直通写通道消除中间列表。
/// </summary>
internal sealed class SpeakableSentenceQueue : ISentenceSink
{
    private readonly SentenceSplitter _splitter;
    private readonly Channel<SentenceItem> _sentences;

    public SpeakableSentenceQueue(int minSentenceChars, int maxSentenceChars = SentenceSplitter.DefaultMaxChars)
    {
        _splitter = new SentenceSplitter(minSentenceChars, maxSentenceChars);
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

        _splitter.Push(speakable, this);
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

    void ISentenceSink.OnSentence(string sentence)
    {
        if (!_sentences.Writer.TryWrite(new SentenceItem(sentence, Completion: null)))
            throw new ChannelClosedException();
    }

    private async ValueTask CompleteSlowAsync(ValueTask flushTask)
    {
        await flushTask.ConfigureAwait(false);
        _sentences.Writer.TryComplete();
    }
}
