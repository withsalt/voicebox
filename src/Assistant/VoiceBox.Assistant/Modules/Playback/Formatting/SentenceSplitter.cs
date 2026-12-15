using System.Buffers;
using System.Text;

namespace VoiceBox.Assistant.Modules.Playback.Formatting
{
    /// <summary>
    /// Accumulates streamed text into speakable sentences, splitting at punctuation once the
    /// minimum length is reached. Each push consumes its fragment immediately.
    /// </summary>
    internal sealed class SentenceSplitter
    {
        private static readonly SearchValues<char> SentenceBreakChars = SearchValues.Create("。！？，；.!?,;");
        private readonly int minChars;
        private readonly StringBuilder buffer = new();

        /// <summary>Creates a splitter with a positive minimum sentence length.</summary>
        public SentenceSplitter(int minChars)
        {
            ArgumentOutOfRangeException.ThrowIfLessThan(minChars, 1);
            this.minChars = minChars;
        }

        /// <summary>
        /// Consumes a fragment and returns the completed sentences. Enumerating the result again
        /// does not alter the pending text.
        /// </summary>
        public IReadOnlyList<string> Push(string fragment)
        {
            if (string.IsNullOrEmpty(fragment))
                return [];

            List<string>? sentences = null;
            PushCore(fragment, ref sentences);
            return sentences is null ? [] : sentences;
        }

        /// <summary>
        /// Consumes a fragment and appends any completed sentences directly into <paramref name="destination"/>
        /// so callers can reuse one list across tokens without allocating per sentence.
        /// </summary>
        internal void Push(string fragment, List<string> destination)
        {
            if (string.IsNullOrEmpty(fragment))
                return;

            List<string>? target = destination;
            PushCore(fragment, ref target);
        }

        /// <summary>
        /// Returns and clears the pending text, or null when no text remains.
        /// </summary>
        public string? Flush()
        {
            if (buffer.Length == 0)
                return null;
            string tail = buffer.ToString();
            buffer.Clear();
            return tail;
        }

        private void PushCore(string fragment, ref List<string>? sentences)
        {
            ReadOnlySpan<char> span = fragment.AsSpan();
            int pos = 0;
            while (pos < span.Length)
            {
                int rel = span[pos..].IndexOfAny(SentenceBreakChars);
                if (rel < 0)
                {
                    buffer.Append(span[pos..]);
                    break;
                }

                int len = rel + 1;
                if (buffer.Length == 0 && len >= minChars)
                {
                    (sentences ??= []).Add(pos == 0 && len == span.Length ? fragment : new string(span.Slice(pos, len)));
                }
                else
                {
                    buffer.Append(span.Slice(pos, len));
                    if (buffer.Length >= minChars)
                    {
                        (sentences ??= []).Add(buffer.ToString());
                        buffer.Clear();
                    }
                }

                pos += len;
            }
        }
    }
}
