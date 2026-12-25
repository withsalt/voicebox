using System.Buffers;

namespace VoiceBox.Assistant.Modules.Playback.Formatting
{
    /// <summary>
    /// 把 LLM 输出里对 TTS 朗读没意义、且容易导致音素生成错乱的字符过滤掉。
    /// 主要包括 emoji / 各类符号 / 零宽与变体选择符 / 常见 markdown 标记。
    /// 不动中英文、数字、常规标点和空白。
    /// </summary>
    internal static class TtsTextSanitizer
    {
        private const int StackCharLimit = 256;

        public static string Clean(string text)
        {
            if (string.IsNullOrEmpty(text))
                return text;

            // 多数 chunk 都不含被屏蔽的字符, 快速路径直接返回原串。
            ReadOnlySpan<char> span = text.AsSpan();
            int firstBlocked = FindFirstBlockedOrSurrogate(span);
            if (firstBlocked < 0)
                return text;

            char[]? rented = null;
            Span<char> buffer = span.Length <= StackCharLimit ? stackalloc char[StackCharLimit] : (rented = ArrayPool<char>.Shared.Rent(span.Length));
            try
            {
                span[..firstBlocked].CopyTo(buffer);
                int written = firstBlocked;
                for (int i = firstBlocked; i < span.Length; i++)
                {
                    char c = span[i];
                    if (!char.IsSurrogate(c))
                    {
                        if (!IsBlockedBmp(c))
                            buffer[written++] = c;
                        continue;
                    }

                    if (i + 1 < span.Length && char.IsSurrogatePair(c, span[i + 1]))
                    {
                        int cp = char.ConvertToUtf32(c, span[i + 1]);
                        if (!IsBlockedSupplementary(cp))
                        {
                            buffer[written++] = c;
                            buffer[written++] = span[i + 1];
                        }

                        i++;
                    }
                    else
                    {
                        buffer[written++] = '\uFFFD';
                    }
                }

                return written == 0 ? string.Empty : new string(buffer[..written]);
            }
            finally
            {
                if (rented is not null)
                    ArrayPool<char>.Shared.Return(rented);
            }
        }

        private static int FindFirstBlockedOrSurrogate(ReadOnlySpan<char> span)
        {
            int firstUnpairedSurrogate = -1;
            for (int i = 0; i < span.Length; i++)
            {
                char c = span[i];
                if (!char.IsSurrogate(c))
                {
                    if (IsBlockedBmp(c))
                        return firstUnpairedSurrogate >= 0 ? firstUnpairedSurrogate : i;
                    continue;
                }

                if (i + 1 < span.Length && char.IsSurrogatePair(c, span[i + 1]))
                {
                    if (IsBlockedSupplementary(char.ConvertToUtf32(c, span[i + 1])))
                        return firstUnpairedSurrogate >= 0 ? firstUnpairedSurrogate : i;
                    i++;
                }
                else if (firstUnpairedSurrogate < 0)
                {
                    firstUnpairedSurrogate = i;
                }
            }

            return firstUnpairedSurrogate;
        }

        private static bool IsBlockedSupplementary(int cp) => cp >= 0x1F000 && cp <= 0x1FFFF;

        private static bool IsBlockedBmp(char c)
        {
            if (c < 0x200B)
                return c is '*' or '`' or '~';

            return c is (>= '\u2600' and <= '\u27BF') or (>= '\u2300' and <= '\u23FF') or (>= '\u2B00' and <= '\u2BFF') or (>= '\uE000' and <= '\uF8FF')
                or '\u200B' or '\u200C' or '\u200D' or '\uFE0E' or '\uFE0F';
        }
    }
}
