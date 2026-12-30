using System.Buffers;

namespace VoiceBox.Assistant.Modules.Recognition.Formatting
{
    internal static class AsrTextNormalizer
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
        private static readonly HashSet<string>.AlternateLookup<ReadOnlySpan<char>> PlaybackBargeInFillerWordLookup
            = PlaybackBargeInFillerWords.GetAlternateLookup<ReadOnlySpan<char>>();

        /// <summary>
        /// 去掉 ASR 输出里残留的特殊标记 (如 &lt;sil&gt; / &lt;noise&gt; / &lt;laughter&gt; 等)。
        /// </summary>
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

        /// <summary>
        /// 检测 ASR 文本是否含有至少一个有意义字符。纯标点、纯空白等明显噪音会被过滤。
        /// </summary>
        public static bool HasMeaningfulCharacters(string text)
        {
            foreach (char c in text)
            {
                if (char.IsLetterOrDigit(c)) return true;
            }

            return false;
        }

        /// <summary>
        /// 判断识别文本是否包含任一配置短语。匹配时只保留字母和数字,
        /// 因此 ASR 插入的空白、中文或英文标点不会影响结果。
        /// </summary>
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

        /// <summary>
        /// 播放期 barge-in 的二次确认: 普通对话里的"嗯"仍可作为有效发言,
        /// 但播放中短促的"嗯/啊/哦/呃"更常见于误触发或 ASR 占位, 不应打断 TTS。
        /// </summary>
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

        /// <summary>
        /// 唤醒随访回合（仅回放 wakeEnd 之后音频）的识别兜底判断：
        /// 若识别结果为空、仅语气词或仅残留唤醒词尾音片段（如“木”“小木”），应归一化为标准唤醒词。
        /// </summary>
        public static bool ShouldNormalizeWakeupFollowUpText(string text, string? wakeupKeyword)
        {
            if (string.IsNullOrWhiteSpace(wakeupKeyword))
                return false;

            if (!IsMeaningfulPlaybackBargeInText(text))
                return true;

            return IsWakeupKeywordOrTailFragment(text, wakeupKeyword);
        }

        /// <summary>
        /// 判断识别文本（去标点空白后）是否等于唤醒词本身或唤醒词尾部后缀片段。
        /// 仅匹配后缀（EndsWith），避免把“你好小智，你好”中的正常短句“你好”误判为唤醒词残留。
        /// </summary>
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
}
