using System.Diagnostics;
using VoiceBox.Assistant.CoreDomain.Text;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Assistant.Tests;

public sealed class TranscriptTextRulesTests(ITestOutputHelper output)
{
    [Theory]
    [InlineData(null, "")]
    [InlineData("   ", "")]
    [InlineData("  你好世界  ", "你好世界")]
    [InlineData("  <sil> 你好<noise>世界 <laughter> ", "你好世界")]
    [InlineData(" keep <unclosed tag ", "keep <unclosed tag")]
    [InlineData("1 < 2 and 3", "1 < 2 and 3")]
    [InlineData("keep <this tag is way longer than thirty two chars>", "keep <this tag is way longer than thirty two chars>")]
    [InlineData("<sil><noise>", "")]
    public void Sanitize_AcrossTagAndWhitespaceEdgeCases_ReturnsExpectedText(string? input, string expected)
    {
        // Act & Assert
        Assert.Equal(expected, TranscriptTextRules.Sanitize(input));
    }

    [Fact]
    public void Sanitize_LongTaggedTextExceedingStackLimit_UsesArrayPoolSafely()
    {
        // Arrange: >256 characters exercises ArrayPool<char> rent/return branch.
        string body = new('你', 300);
        string input = $"<sil>{body}<noise>";

        // Act
        string actual = TranscriptTextRules.Sanitize(input);

        // Assert
        Assert.Equal(body, actual);
    }

    [Theory]
    [InlineData("嗯", false)]
    [InlineData("啊！嗯。", false)]
    [InlineData("Hmm...", false)]
    [InlineData("uh", false)]
    [InlineData("嗯嗯嗯", true)]
    [InlineData("停", true)]
    [InlineData("停一下", true)]
    [InlineData("别说了", true)]
    public void IsMeaningfulPlaybackBargeInText_ClassifiesFillersAndCommandsCorrectly(string input, bool expected)
    {
        // Act & Assert
        Assert.Equal(expected, TranscriptTextRules.IsMeaningfulPlaybackBargeInText(input));
    }

    [Theory]
    [InlineData("小木", "小木小木", true)]
    [InlineData("木", "小木小木", true)]
    [InlineData("嗯", "小木小木", true)]
    [InlineData("", "小木小木", true)]
    [InlineData("...", "小木小木", true)]
    [InlineData("你好", "你好小智", false)]
    [InlineData("今天天气", "小木小木", false)]
    public void ShouldNormalizeWakeupFollowUpText_DistinguishesTailFragmentsFromCommands(string text, string keyword, bool expected)
    {
        // Act & Assert
        Assert.Equal(expected, TranscriptTextRules.ShouldNormalizeWakeupFollowUpText(text, keyword));
    }

    [Fact]
    public void PhraseAndTailFragmentMatching_HandlesPunctuationCaseAndLongInputs()
    {
        // Arrange
        string[] keywords = ["再见", "结束对话", "bye bye"];
        string longInput = new string('a', 300) + "再见";

        // Act & Assert
        Assert.True(TranscriptTextRules.HasMeaningfulCharacters("你好"));
        Assert.False(TranscriptTextRules.HasMeaningfulCharacters("... ，。！？ "));
        Assert.True(TranscriptTextRules.ContainsAnyPhrase("好了，再、见！", keywords));
        Assert.True(TranscriptTextRules.ContainsAnyPhrase("BYE-BYE!", keywords));
        Assert.True(TranscriptTextRules.ContainsAnyPhrase(longInput, keywords));
        Assert.False(TranscriptTextRules.ContainsAnyPhrase("今天天气不错", keywords));
        Assert.True(TranscriptTextRules.IsWakeupKeywordOrTailFragment("小智", "你好小智"));
        Assert.False(TranscriptTextRules.IsWakeupKeywordOrTailFragment("你好", "你好小智"));
    }

    [Fact]
    public void CleanTextFastPath_SteadyState_IsZeroAllocationAndMeetsLatencyBudget()
    {
        // Arrange
        string[] keywords = ["再见", "结束对话", "bye bye"];
        const string clean = "今天天气真不错我们出去走走吧";
        const string tagged = "<sil> 今天<noise>天气真不错 <laughter>";

        for (int i = 0; i < 200; i++)
        {
            _ = TranscriptTextRules.Sanitize(clean);
            _ = TranscriptTextRules.Sanitize(tagged);
            _ = TranscriptTextRules.HasMeaningfulCharacters(clean);
            _ = TranscriptTextRules.IsMeaningfulPlaybackBargeInText(clean);
            _ = TranscriptTextRules.ContainsAnyPhrase(clean, keywords);
            _ = TranscriptTextRules.IsWakeupKeywordOrTailFragment("小智", "你好小智");
        }

        // Act
        long startTs = Stopwatch.GetTimestamp();
        int totalLen = 0;
        for (int i = 0; i < 50_000; i++)
        {
            totalLen += TranscriptTextRules.Sanitize(clean).Length;
            totalLen += TranscriptTextRules.Sanitize(tagged).Length;
        }
        double elapsedMs = Stopwatch.GetElapsedTime(startTs).TotalMilliseconds;

        long allocBefore = GC.GetAllocatedBytesForCurrentThread();
        for (int i = 0; i < 1_000; i++)
        {
            _ = TranscriptTextRules.Sanitize(clean);
            _ = TranscriptTextRules.HasMeaningfulCharacters(clean);
            _ = TranscriptTextRules.IsMeaningfulPlaybackBargeInText(clean);
            _ = TranscriptTextRules.ContainsAnyPhrase(clean, keywords);
            _ = TranscriptTextRules.IsWakeupKeywordOrTailFragment("小智", "你好小智");
        }
        long allocClean = GC.GetAllocatedBytesForCurrentThread() - allocBefore;

        // Assert
        output.WriteLine($"TranscriptTextRules.Sanitize (50k clean+tagged): {elapsedMs:F3} ms, clean1kAlloc={allocClean} B, totalLen={totalLen}");
        Assert.Equal(0, allocClean);
        Assert.Equal(1_050_000, totalLen);
        Assert.True(elapsedMs < 2_000d, $"Expected 50k Sanitize clean+tagged to finish well under 2000ms, got {elapsedMs:F3} ms.");
    }
}
