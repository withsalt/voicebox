using System.Buffers;
using System.Text;

namespace VoiceBox.Assistant.Capabilities.Playback.Formatting;

/// <summary>
/// 将流式文本按中英文标点拆分为可朗读短句，并支持单句最大长度上限保护（无标点长句优先按空白切分，否则按上限硬切且不截断代理对），
/// 保证流式逐字符输入与整块输入切分结果严格一致。
/// </summary>
internal sealed class SentenceSplitter
{
    public const int DefaultMaxChars = 200;

    private static readonly SearchValues<char> SentenceBreakChars = SearchValues.Create("。！？，；.!?,;");
    private readonly int _minChars;
    private readonly int _maxChars;
    private readonly StringBuilder _buffer = new();

    public SentenceSplitter(int minChars, int maxChars = DefaultMaxChars)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(minChars, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(maxChars, minChars);
        _minChars = minChars;
        _maxChars = maxChars;
    }

    public IReadOnlyList<string> Push(string fragment)
    {
        if (string.IsNullOrEmpty(fragment))
            return [];

        var listSink = new ListSentenceSink();
        PushCore(fragment, ref listSink);
        return listSink.Items is null ? [] : listSink.Items;
    }

    public void Push(string fragment, ISentenceSink sink)
    {
        ArgumentNullException.ThrowIfNull(sink);
        if (string.IsNullOrEmpty(fragment))
            return;

        var adapter = new InterfaceSentenceSink(sink);
        PushCore(fragment, ref adapter);
    }

    public string? Flush()
    {
        if (_buffer.Length == 0)
            return null;
        string tail = _buffer.ToString();
        _buffer.Clear();
        return tail;
    }

    private void PushCore<TSink>(string fragment, ref TSink sink)
        where TSink : struct, ISentenceSink
    {
        ReadOnlySpan<char> span = fragment.AsSpan();
        int pos = 0;
        while (pos < span.Length)
        {
            int rel = span[pos..].IndexOfAny(SentenceBreakChars);
            if (rel < 0)
            {
                AppendAndEmitCapped(span[pos..], ref sink);
                break;
            }

            int len = rel + 1;
            if (_buffer.Length == 0 && len >= _minChars && len <= _maxChars)
            {
                sink.OnSentence(pos == 0 && len == span.Length ? fragment : new string(span.Slice(pos, len)));
            }
            else
            {
                AppendAndEmitCapped(span.Slice(pos, len), ref sink);
                if (_buffer.Length >= _minChars)
                {
                    sink.OnSentence(_buffer.ToString());
                    _buffer.Clear();
                }
            }

            pos += len;
        }
    }

    private void AppendAndEmitCapped<TSink>(ReadOnlySpan<char> chunk, ref TSink sink)
        where TSink : struct, ISentenceSink
    {
        _buffer.Append(chunk);
        // 严格采用 > _maxChars：保证长度恰好等于 _maxChars 的标点句（如 "abcdefg h."）在整块与逐字符流式输入下结果完全一致。
        while (_buffer.Length > _maxChars)
        {
            int splitLen = FindCappedSplitLength();
            sink.OnSentence(_buffer.ToString(0, splitLen));
            _buffer.Remove(0, splitLen);
        }
    }

    private int FindCappedSplitLength()
    {
        // 无标点长句优先在 [_minChars, _maxChars - 1] 范围内按最后一个空白切分，避免截断英文单词；无空白则按上限硬切且不拆散 UTF-16 代理对。
        for (int i = _maxChars - 1; i >= _minChars; i--)
        {
            if (char.IsWhiteSpace(_buffer[i]))
                return i + 1;
        }

        if (char.IsHighSurrogate(_buffer[_maxChars - 1]) && char.IsLowSurrogate(_buffer[_maxChars]))
            return _maxChars > 1 ? _maxChars - 1 : 2;

        return _maxChars;
    }

    private readonly struct InterfaceSentenceSink(ISentenceSink inner) : ISentenceSink
    {
        public void OnSentence(string sentence) => inner.OnSentence(sentence);
    }

    private struct ListSentenceSink : ISentenceSink
    {
        public List<string>? Items;

        public void OnSentence(string sentence) => (Items ??= []).Add(sentence);
    }
}
