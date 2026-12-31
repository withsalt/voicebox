using System.Buffers;

namespace VoiceBox.Assistant.CoreDomain.Text;

/// <summary>ASR 识别文本清洗、有效性判定、结束词短语匹配、打断语气词过滤与唤醒尾碎片归一规则（干净文本快路径稳态零分配）。</summary>
internal static class TranscriptTextRules
{
    private const int StackCharLimit = 256;
    private const string PlaybackBargeInFillerChars = "嗯恩啊呃额哦喔噢唔哼";
    private static readonly HashSet<string> PlaybackBargeInFillerWords = new(StringComparer.OrdinalIgnoreCase)
    {
        "uh",
        "um",
        "mm",
        "hm",
        "hmm",
        "mhm",
    };
    private static readonly HashSet<string>.AlternateLookup<ReadOnlySpan<char>> PlaybackBargeInFillerWordLookup =
        PlaybackBargeInFillerWords.GetAlternateLookup<ReadOnlySpan<char>>();

    /// <summary>去掉 ASR 输出中残留的短标签（如 &lt;sil&gt; / &lt;noise&gt;）并裁剪首尾空白。</summary>
    public static string Sanitize(string? text)
    {
        if (string.IsNullOrEmpty(text))
            return string.Empty;

        int firstTag = text.IndexOf('<');
        if (firstTag < 0)
            return text.Trim();

        char[]? rented = null;
        Span<char> buffer = text.Length <= StackCharLimit ? stackalloc char[StackCharLimit] : (rented = ArrayPool<char>.Shared.Rent(text.Length));
        try
        {
            text.AsSpan(0, firstTag).CopyTo(buffer);
            int written = firstTag;
            int i = firstTag;
            while (i < text.Length)
            {
                if (text[i] == '<')
                {
                    int end = text.IndexOf('>', i + 1);
                    if (end > i && end - i <= 32)
                    {
                        i = end + 1;
                        continue;
                    }
                }

                buffer[written++] = text[i];
                i++;
            }

            if (written == text.Length)
                return text.Trim();

            ReadOnlySpan<char> trimmed = buffer[..written].Trim();
            return trimmed.IsEmpty ? string.Empty : new string(trimmed);
        }
        finally
        {
            if (rented is not null)
                ArrayPool<char>.Shared.Return(rented);
        }
    }

    public static bool HasMeaningfulCharacters(string text)
    {
        foreach (char c in text)
        {
            if (char.IsLetterOrDigit(c))
                return true;
        }

        return false;
    }

    public static bool ContainsAnyPhrase(string text, IEnumerable<string>? phrases)
    {
        if (string.IsNullOrWhiteSpace(text) || phrases is null)
            return false;

        char[]? rentedText = null;
        Span<char> textBuf = text.Length <= StackCharLimit ? stackalloc char[StackCharLimit] : (rentedText = ArrayPool<char>.Shared.Rent(text.Length));
        try
        {
            int textLen = CompactLettersAndDigits(text.AsSpan(), textBuf);
            if (textLen == 0)
                return false;

            ReadOnlySpan<char> normalizedText = textBuf[..textLen];
            Span<char> phraseStackBuf = stackalloc char[StackCharLimit];
            if (phrases is IReadOnlyList<string> list)
            {
                for (int i = 0; i < list.Count; i++)
                {
                    if (MatchesCompactPhrase(normalizedText, list[i], phraseStackBuf))
                        return true;
                }
                return false;
            }

            foreach (string? phrase in phrases)
            {
                if (MatchesCompactPhrase(normalizedText, phrase, phraseStackBuf))
                    return true;
            }

            return false;
        }
        finally
        {
            if (rentedText is not null)
                ArrayPool<char>.Shared.Return(rentedText);
        }
    }

    public static bool IsMeaningfulPlaybackBargeInText(string text)
    {
        if (string.IsNullOrWhiteSpace(text))
            return false;

        Span<char> compact = stackalloc char[4];
        int count = 0;
        foreach (char c in text)
        {
            if (!char.IsLetterOrDigit(c))
                continue;

            // All filler words have length <= 3 and all filler-char checks apply only to length <= 2.
            if (count >= 3)
                return true;

            compact[count++] = char.ToLowerInvariant(c);
        }

        if (count == 0)
            return false;

        ReadOnlySpan<char> compactSpan = compact[..count];
        if (PlaybackBargeInFillerWordLookup.Contains(compactSpan))
            return false;

        if (count <= 2)
        {
            bool allFillers = true;
            foreach (char c in compactSpan)
            {
                if (!PlaybackBargeInFillerChars.Contains(c))
                {
                    allFillers = false;
                    break;
                }
            }

            if (allFillers)
                return false;
        }

        return true;
    }

    public static bool ShouldNormalizeWakeupFollowUpText(string text, string? wakeupKeyword)
    {
        if (string.IsNullOrWhiteSpace(wakeupKeyword))
            return false;

        if (!IsMeaningfulPlaybackBargeInText(text))
            return true;

        return IsWakeupKeywordOrTailFragment(text, wakeupKeyword);
    }

    public static bool IsWakeupKeywordOrTailFragment(string text, string? wakeupKeyword)
    {
        if (string.IsNullOrWhiteSpace(text) || string.IsNullOrWhiteSpace(wakeupKeyword))
            return false;

        char[]? rentedText = null;
        char[]? rentedKeyword = null;
        Span<char> textBuf = text.Length <= StackCharLimit ? stackalloc char[StackCharLimit] : (rentedText = ArrayPool<char>.Shared.Rent(text.Length));
        Span<char> keywordBuf = wakeupKeyword.Length <= StackCharLimit
            ? stackalloc char[StackCharLimit]
            : (rentedKeyword = ArrayPool<char>.Shared.Rent(wakeupKeyword.Length));
        try
        {
            int textLen = CompactLettersAndDigits(text.AsSpan(), textBuf);
            int keywordLen = CompactLettersAndDigits(wakeupKeyword.AsSpan(), keywordBuf);
            if (textLen == 0 || keywordLen == 0 || textLen > keywordLen)
                return false;

            return keywordBuf[..keywordLen].EndsWith(textBuf[..textLen], StringComparison.Ordinal);
        }
        finally
        {
            if (rentedText is not null)
                ArrayPool<char>.Shared.Return(rentedText);
            if (rentedKeyword is not null)
                ArrayPool<char>.Shared.Return(rentedKeyword);
        }
    }

    private static bool MatchesCompactPhrase(ReadOnlySpan<char> normalizedText, string? phrase, Span<char> phraseStackBuf)
    {
        if (string.IsNullOrEmpty(phrase))
            return false;

        char[]? rentedPhrase = null;
        Span<char> phraseBuf = phrase.Length <= StackCharLimit ? phraseStackBuf : (rentedPhrase = ArrayPool<char>.Shared.Rent(phrase.Length));
        try
        {
            int phraseLen = CompactLettersAndDigits(phrase.AsSpan(), phraseBuf);
            return phraseLen > 0 && normalizedText.Contains(phraseBuf[..phraseLen], StringComparison.Ordinal);
        }
        finally
        {
            if (rentedPhrase is not null)
                ArrayPool<char>.Shared.Return(rentedPhrase);
        }
    }

    private static int CompactLettersAndDigits(ReadOnlySpan<char> text, Span<char> destination)
    {
        int written = 0;
        foreach (char c in text)
        {
            if (char.IsLetterOrDigit(c))
                destination[written++] = char.ToLowerInvariant(c);
        }

        return written;
    }
}
