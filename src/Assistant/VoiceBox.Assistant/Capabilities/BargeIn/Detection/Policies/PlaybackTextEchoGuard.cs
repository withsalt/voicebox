using System.Buffers;
using System.Text;
using VoiceBox.Assistant.Capabilities.BargeIn.Detection.Models;

namespace VoiceBox.Assistant.Capabilities.BargeIn.Detection.Policies;

/// <summary>
/// 记录当前回合已排入 TTS 的播报文本，并在播放期识别返回时拦截高度重合的回声复读文本。
/// </summary>
internal sealed class PlaybackTextEchoGuard
{
    private const int MaxRememberedCharacters = 8192;
    private const int MinimumExactMatchCharacters = 6;
    private const int MinimumFuzzyMatchCharacters = 8;
    private const double MinimumContiguousCoverage = 0.72;
    private const double MinimumBigramCoverage = 0.78;

    private readonly Lock _sync = new();
    private readonly StringBuilder _scheduledSpeech = new();
    private string? _cachedScheduled;
    private long _turnId;

    public void BeginResponse(long turnId)
    {
        lock (_sync)
        {
            _turnId = turnId;
            _scheduledSpeech.Clear();
            _cachedScheduled = null;
        }
    }

    public void AppendScheduledSpeech(long turnId, string text)
    {
        if (string.IsNullOrEmpty(text))
            return;

        string normalized = Normalize(text);
        if (normalized.Length == 0)
            return;

        lock (_sync)
        {
            if (_turnId != turnId)
                return;

            _scheduledSpeech.Append(normalized);
            if (_scheduledSpeech.Length > MaxRememberedCharacters)
                _scheduledSpeech.Remove(0, _scheduledSpeech.Length - MaxRememberedCharacters);
            _cachedScheduled = null;
        }
    }

    public PlaybackTextEchoMatch Match(string recognizedText)
    {
        if (string.IsNullOrEmpty(recognizedText))
            return NoMatch("too-short");

        int maxChars = recognizedText.Length;
        char[]? rented = maxChars > 256 ? ArrayPool<char>.Shared.Rent(maxChars) : null;
        Span<char> buffer = rented is not null ? rented.AsSpan(0, maxChars) : stackalloc char[maxChars];
        try
        {
            ReadOnlySpan<char> recognized = TryNormalizeInto(recognizedText, buffer, out int written)
                ? buffer.Slice(0, written)
                : NormalizeFallback(recognizedText).AsSpan();
            if (recognized.Length < MinimumExactMatchCharacters)
                return NoMatch("too-short");

            string scheduled;
            lock (_sync)
                scheduled = _cachedScheduled ??= _scheduledSpeech.ToString();

            if (scheduled.Length < MinimumExactMatchCharacters)
                return NoMatch("no-playback-text");

            ReadOnlySpan<char> scheduledSpan = scheduled.AsSpan();
            if (scheduledSpan.Contains(recognized, StringComparison.Ordinal))
                return new PlaybackTextEchoMatch(true, "exact-substring");

            int longest = LongestCommonSubstringLength(recognized, scheduledSpan);
            double contiguousCoverage = longest / (double)recognized.Length;
            if (longest >= MinimumExactMatchCharacters && contiguousCoverage >= MinimumContiguousCoverage)
                return new PlaybackTextEchoMatch(true, "contiguous-coverage");

            double bigramCoverage = recognized.Length >= MinimumFuzzyMatchCharacters ? BigramCoverage(recognized, scheduledSpan) : 0;
            bool fuzzyMatch = recognized.Length >= MinimumFuzzyMatchCharacters && longest >= 4 && bigramCoverage >= MinimumBigramCoverage;
            return new PlaybackTextEchoMatch(fuzzyMatch, fuzzyMatch ? "bigram-coverage" : "different-text");
        }
        finally
        {
            if (rented is not null)
                ArrayPool<char>.Shared.Return(rented);
        }
    }

    private static PlaybackTextEchoMatch NoMatch(string reason) => new(false, reason);

    private static string Normalize(string text)
    {
        if (text.Length == 0)
            return string.Empty;

        int maxChars = text.Length;
        char[]? rented = maxChars > 256 ? ArrayPool<char>.Shared.Rent(maxChars) : null;
        Span<char> dest = rented is not null ? rented.AsSpan(0, maxChars) : stackalloc char[maxChars];
        try
        {
            if (!TryNormalizeInto(text, dest, out int written))
                return NormalizeFallback(text);

            return written == 0 ? string.Empty : new string(dest.Slice(0, written));
        }
        finally
        {
            if (rented is not null)
                ArrayPool<char>.Shared.Return(rented);
        }
    }

    private static bool TryNormalizeInto(string text, Span<char> dest, out int written)
    {
        written = 0;
        foreach (Rune rune in text.EnumerateRunes())
        {
            if (!Rune.IsLetterOrDigit(rune))
                continue;

            Rune lowered = Rune.ToLowerInvariant(rune);
            if (written + lowered.Utf16SequenceLength > dest.Length)
                return false;

            written += lowered.EncodeToUtf16(dest.Slice(written));
        }

        return true;
    }

    private static string NormalizeFallback(string text)
    {
        var fallback = new StringBuilder(text.Length);
        foreach (Rune r in text.EnumerateRunes())
        {
            if (Rune.IsLetterOrDigit(r))
                fallback.Append(Rune.ToLowerInvariant(r));
        }
        return fallback.ToString();
    }

    private static int LongestCommonSubstringLength(ReadOnlySpan<char> left, ReadOnlySpan<char> right)
    {
        ReadOnlySpan<char> shorter = left.Length <= right.Length ? left : right;
        ReadOnlySpan<char> longer = left.Length <= right.Length ? right : left;
        int cols = shorter.Length + 1;
        int[]? rented = cols > 256 ? ArrayPool<int>.Shared.Rent(cols * 2) : null;
        Span<int> previous = rented is not null ? rented.AsSpan(0, cols) : stackalloc int[cols];
        Span<int> current = rented is not null ? rented.AsSpan(cols, cols) : stackalloc int[cols];
        previous.Clear();
        current[0] = 0;
        try
        {
            int longest = 0;
            for (int i = 0; i < longer.Length; i++)
            {
                char lc = longer[i];
                for (int j = 0; j < shorter.Length; j++)
                {
                    if (lc == shorter[j])
                    {
                        int length = previous[j] + 1;
                        current[j + 1] = length;
                        if (length > longest)
                            longest = length;
                    }
                    else
                    {
                        current[j + 1] = 0;
                    }
                }

                Span<int> tmp = previous;
                previous = current;
                current = tmp;
                current[0] = 0;
            }

            return longest;
        }
        finally
        {
            if (rented is not null)
                ArrayPool<int>.Shared.Return(rented);
        }
    }

    private static double BigramCoverage(ReadOnlySpan<char> recognized, ReadOnlySpan<char> scheduled)
    {
        if (recognized.Length < 2 || scheduled.Length < 2)
            return 0;

        int total = recognized.Length - 1;
        int matched = 0;
        if (recognized.Length <= 64)
        {
            for (int i = 0; i < total; i++)
            {
                if (scheduled.IndexOf(recognized.Slice(i, 2)) >= 0)
                    matched++;
            }

            return matched / (double)total;
        }

        var scheduledBigrams = new HashSet<int>(scheduled.Length);
        for (int i = 1; i < scheduled.Length; i++)
            scheduledBigrams.Add(Bigram(scheduled[i - 1], scheduled[i]));

        for (int i = 1; i < recognized.Length; i++)
        {
            if (scheduledBigrams.Contains(Bigram(recognized[i - 1], recognized[i])))
                matched++;
        }

        return matched / (double)total;
    }

    private static int Bigram(char first, char second) => first << 16 | second;
}
