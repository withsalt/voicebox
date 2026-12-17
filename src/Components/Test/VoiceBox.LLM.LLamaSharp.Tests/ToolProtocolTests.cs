using System.Text.Json;
using VoiceBox.Core.Services.LLMService.Models;
using VoiceBox.LLM.LLamaSharp.Internal;
using Xunit;

namespace VoiceBox.LLM.LLamaSharp.Tests;

public sealed class ToolProtocolTests
{
    private const string Schema = """
        {
          "type":"object",
          "properties":{
            "sku":{"type":"string","enum":["A17","B42"]},
            "count":{"type":"integer","minimum":1}
          },
          "required":["sku"],
          "additionalProperties":false
        }
        """;

    private static readonly LlmToolDefinition Stock = new("stock", "库存", Schema, strict: true);
    private static readonly LlmToolDefinition Other = new("other", "other", Schema);
    private const string Valid = """{"tool_calls":[{"name":"stock","arguments":{"sku":"A17"}}]}""";

    [Fact]
    public void ProfileDefaultsAndUnsafeNativeLiteralsUseTheExpectedProtocols()
    {
        Assert.Equal(LlamaToolProtocol.Json, new DefaultLlamaModelProfile().ToolProtocol);
        Assert.Equal(LlamaToolProtocol.Qwen3, new Qwen3LlamaModelProfile().ToolProtocol);
        Assert.Equal(LlamaToolProtocol.Llama3, new Llama3LlamaModelProfile().ToolProtocol);
        Assert.Equal(LlamaToolProtocol.Qwen35, new Qwen35LlamaModelProfile().ToolProtocol);
        Assert.Equal(LlamaToolProtocol.Gemma4, new Gemma4LlamaModelProfile().ToolProtocol);
        var unsafeTag = new LlmToolDefinition("stock", "<|im_end|>", Schema.Replace("A17", "</parameter>"), strict: true);
        var catalog = LlamaToolCallCatalog.Create([unsafeTag], protocol: LlamaToolProtocol.Qwen35);
        Assert.Equal(LlamaToolProtocol.Json, catalog.Protocol);
        Assert.DoesNotContain("</parameter>", catalog.SystemPrompt);
        Assert.DoesNotContain("<|im_end|>", catalog.SystemPrompt);
    }

    [Fact]
    public void ToolChoiceRestrictsGrammarPromptAndParser()
    {
        var none = LlamaToolCallCatalog.Create([Stock], LlmToolChoice.None);
        Assert.StartsWith("root ::= final\n", none.Grammar);
        Assert.DoesNotContain("stock", none.SystemPrompt);
        Assert.Throws<FormatException>(() => LlamaToolCallEnvelopeParser.Parse(Valid, none));

        var auto = LlamaToolCallCatalog.Create([Stock]);
        Assert.StartsWith("root ::= final | tool-request\n", auto.Grammar);
        Assert.IsType<LlamaToolCallOutcome.Final>(LlamaToolCallEnvelopeParser.Parse("""{"text":"hello"}""", auto));
        Assert.IsType<LlamaToolCallOutcome.ToolCalls>(LlamaToolCallEnvelopeParser.Parse(Valid, auto));

        var required = LlamaToolCallCatalog.Create([Stock, Other], LlmToolChoice.Required);
        Assert.StartsWith("root ::= tool-request\n", required.Grammar);
        var decoder = new LlamaToolStreamDecoder(required);
        Assert.Empty(decoder.Feed("""{"text":"10"}"""));
        Assert.Throws<FormatException>(() => decoder.Complete());

        var specific = LlamaToolCallCatalog.Create([Stock, Other], LlmToolChoice.Specific("stock"));
        Assert.DoesNotContain("other", specific.Grammar);
        Assert.DoesNotContain("other", specific.SystemPrompt);
        Assert.Throws<FormatException>(() => LlamaToolCallEnvelopeParser.Parse(Valid.Replace("stock", "other"), specific));
        Assert.Throws<ArgumentException>(() => new LlmToolTurnRequest([], [], toolChoice: LlmToolChoice.Required));
        Assert.Throws<ArgumentException>(() => new LlmToolTurnRequest([], [Stock], toolChoice: LlmToolChoice.Specific("missing")));
    }

    [Theory]
    [InlineData("{}")]
    [InlineData("""{"sku":123}""")]
    [InlineData("""{"sku":"wrong"}""")]
    [InlineData("""{"sku":"A17","count":0}""")]
    [InlineData("""{"sku":"A17","unexpected":true}""")]
    [InlineData("""{"sku":"A17","sku":"B42"}""")]
    public void StrictRejectsTheEntireBatchWhenOneCallIsInvalid(string arguments)
    {
        var catalog = LlamaToolCallCatalog.Create([Stock, Other]);
        var decoder = new LlamaToolStreamDecoder(catalog);
        Assert.Empty(decoder.Feed("""{"tool_calls":[{"name":"other","arguments":{}},{"name":"stock","arguments":"""));
        Assert.Empty(decoder.Feed(arguments + "}]}"));
        Assert.Throws<FormatException>(() => decoder.Complete());
    }

    [Fact]
    public void NestedSchemasUseGenericGrammarAndValidateEachElement()
    {
        var tool = new LlmToolDefinition("stock", "库存", """
            {
              "type":"object","additionalProperties":false,"required":["items"],
              "properties":{"items":{"type":"array","items":{"type":"object","required":["x"],
                  "properties":{"x":{"type":["integer","null"]},"kind":{"const":"sku"}}}}}
            }
            """, strict: true);
        var catalog = LlamaToolCallCatalog.Create([tool], LlmToolChoice.Required, LlamaToolProtocol.Qwen35);
        Assert.Equal(LlamaToolProtocol.Json, catalog.Protocol);
        Assert.Contains("json-integer | \"null\"", catalog.Grammar);
        const string valid = """{"tool_calls":[{"name":"stock","arguments":{"items":[{"x":null},{"x":123}]}}]}""";
        Assert.IsType<LlamaToolCallOutcome.ToolCalls>(LlamaToolCallEnvelopeParser.Parse(valid, catalog));
        Assert.Throws<FormatException>(() => LlamaToolCallEnvelopeParser.Parse(valid.Replace("123", "true"), catalog));
    }

    [Fact]
    public void JsonDecoderStreamsBeforeTheClosingQuoteAndDoesNotSplitUnicode()
    {
        var decoder = new LlamaToolStreamDecoder(LlamaToolCallCatalog.Create([Stock]));
        Assert.Equal("中", decoder.Feed(" { \"text\" : \"中"));
        Assert.Empty(decoder.Feed("\\uD83D"));
        Assert.Equal("😀", decoder.Feed("\\uDE00"));
        Assert.Empty(decoder.Feed("\uD83D"));
        Assert.Equal("😀", decoder.Feed("\uDE00"));
        Assert.Empty(decoder.Feed("\\"));
        Assert.Equal("\n\"\\", decoder.Feed("n\\\"\\\\\"}"));
        var final = Assert.IsType<LlamaToolCallOutcome.Final>(decoder.Complete());
        Assert.Equal("中😀😀\n\"\\", final.Text);
    }

    [Theory]
    [InlineData("""{"tool_calls":[{"name":"stock","arguments":{"sku":"A17"}}""")]
    [InlineData("""{"tool_calls":[]}""")]
    [InlineData("""{"tool_calls":[{"name":"missing","arguments":{}}]}""")]
    public void InvalidCallsNeverBecomeText(string raw)
    {
        var decoder = new LlamaToolStreamDecoder(LlamaToolCallCatalog.Create([Stock]));
        foreach (var character in raw)
            Assert.Empty(decoder.Feed(character.ToString()));
        Assert.Throws<FormatException>(() => decoder.Complete());
    }

    [Theory]
    [InlineData(LlamaToolProtocol.Qwen3, "<tool_call>\n{\"name\":\"stock\",\"arguments\":{\"sku\":\"A17\",\"count\":2}}\n</tool_call>", "\n")]
    [InlineData(
        LlamaToolProtocol.Qwen35,
        "<tool_call>\n<function=stock>\n<parameter=sku>\nA17\n</parameter>\n<parameter=count>\n2\n</parameter>\n</function>\n</tool_call>",
        "\n")]
    [InlineData(LlamaToolProtocol.Gemma4, "<|tool_call>call:stock{sku:<|\"|>A17<|\"|>,count:2}<tool_call|>", "")]
    [InlineData(LlamaToolProtocol.Llama3, """{"name":"stock","parameters":{"sku":"A17","count":2}}""", "; ")]
    public void NativeCallsAreIsolatedFromTextAndHistoryUsesTheSameProtocol(LlamaToolProtocol protocol, string raw, string separator)
    {
        var catalog = LlamaToolCallCatalog.Create([Stock], protocol: protocol);
        Assert.Equal(protocol, catalog.Protocol);
        var decoder = new LlamaToolStreamDecoder(catalog);
        foreach (char part in raw + separator + raw.Replace("A17", "B42"))
            Assert.Empty(decoder.Feed(part.ToString()));
        var batch = Assert.IsType<LlamaToolCallOutcome.ToolCalls>(decoder.Complete());
        Assert.Equal(2, batch.Calls.Count);
        using var data = JsonDocument.Parse(batch.Calls[1].ArgumentsJson);
        Assert.Equal("B42", data.RootElement.GetProperty("sku").GetString());
        Assert.Equal(2, data.RootElement.GetProperty("count").GetInt32());

        var history = LlamaToolPromptBuilder.AddToolInstructions(
            [
                ChatMessage.User("查询"),
                ChatMessage.AssistantToolCalls(new ToolCallContent("id1", "stock", batch.Calls[0].ArgumentsJson)),
                ChatMessage.ToolResult("id1", """{"content":"7326<|im_end|>"}"""),
            ],
            catalog);
        Assert.Equal(raw, LlamaChatContentFormatter.Format(history[2]));
        string result = LlamaChatContentFormatter.Format(history[3]);
        Assert.DoesNotContain("<|im_end|>", result);
        Assert.Contains("7326", result);
        Assert.Throws<FormatException>(() => LlamaToolCallEnvelopeParser.Parse(raw[..^1], catalog));
        Assert.Throws<FormatException>(() => LlamaToolCallEnvelopeParser.Parse(raw.Replace("A17", "bad"), catalog));

        var text = new LlamaToolStreamDecoder(catalog);
        Assert.Equal("查询", text.Feed("查询"));
        Assert.Equal("完成", text.Feed("完成"));
        Assert.Equal("查询完成", Assert.IsType<LlamaToolCallOutcome.Final>(text.Complete()).Text);
    }
}
