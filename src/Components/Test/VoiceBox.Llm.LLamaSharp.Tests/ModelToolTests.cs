using System.Text.Json;
using Microsoft.Extensions.Options;
using VoiceBox.Core.Services.LlmService.Models;
using Xunit;
using Xunit.Abstractions;

namespace VoiceBox.Llm.LLamaSharp.Tests;

public sealed class ModelToolTests(ITestOutputHelper output)
{
    private sealed class LocalModelFactAttribute : FactAttribute
    {
        public LocalModelFactAttribute()
        {
            if (string.IsNullOrWhiteSpace(Environment.GetEnvironmentVariable("VOICEBOX_LLAMA_TEST_MODEL")))
                Skip = "Set VOICEBOX_LLAMA_TEST_MODEL to a local GGUF file to run the CPU integration test.";
        }
    }

    [LocalModelFact]
    public async Task RequiredStockLookupStreamsAnAnswerAfterResults()
    {
        const string schema = """{"type":"object","properties":{"sku":{"type":"string"}},"required":["sku"],"additionalProperties":false}""";
        var tool = new LlmToolDefinition("get_stock", "查询商品的实时库存，sku 是商品编号。", schema, strict: true);
        var user = ChatMessage.User("请用库存工具查询商品 A17 的实时库存，得到结果后告诉我商品编号和件数。");
        string? protocol = Environment.GetEnvironmentVariable("VOICEBOX_LLAMA_TEST_PROTOCOL");
        using var service = new LLamaSharpLlmService(Options.Create(new LLamaSharpLlmOptions
        {
            ModelPath = Environment.GetEnvironmentVariable("VOICEBOX_LLAMA_TEST_MODEL")!,
            ToolProtocol = string.IsNullOrWhiteSpace(protocol) ? null : Enum.Parse<LlamaToolProtocol>(protocol),
            ContextSize = 4096,
            MaxTokens = 256,
            ThreadCount = 6,
            StreamChannelCapacity = 1,
        }));
        using var timeout = new CancellationTokenSource(TimeSpan.FromMinutes(2));
        var request = new LlmToolTurnRequest([user], [tool], toolChoice: LlmToolChoice.Specific("get_stock"));
        var events = await service.StreamTurnAsync(request, timeout.Token).ToListAsync(timeout.Token);
        output.WriteLine($"{service.ModelProfileName} {string.Join(" ", events)}");
        Assert.IsType<LlmTurnCompletedEvent>(events[^1]);
        Assert.DoesNotContain(events, item => item is LlmTurnTextDelta);
        var calls = events.OfType<LlmToolCallEvent>().ToArray();
        Assert.NotEmpty(calls);
        var history = new List<ChatMessage>
        {
            user,
            ChatMessage.AssistantToolCalls(calls.Select(call => new ToolCallContent(call.CallId, call.ToolName, call.ArgumentsJson)).ToArray()),
        };
        foreach (var call in calls)
        {
            Assert.Equal("get_stock", call.ToolName);
            using var args = JsonDocument.Parse(call.ArgumentsJson);
            Assert.Equal("A17", args.RootElement.GetProperty("sku").GetString());
            history.Add(ChatMessage.ToolResult(call.CallId, """{"content":"商品 A17 库存 7326 件。"}"""));
        }
        var followUp = new LlmToolTurnRequest(history, [tool]);
        var answer = await service.StreamTurnAsync(followUp, timeout.Token).ToListAsync(timeout.Token);
        var deltas = answer.OfType<LlmTurnTextDelta>().ToArray();
        string text = string.Concat(deltas.Select(delta => delta.Text));
        output.WriteLine($"{deltas.Length} deltas, {text}");
        Assert.IsType<LlmTurnCompletedEvent>(answer[^1]);
        Assert.True(deltas.Length > 1);
        Assert.Contains("7326", text);

        // Abandon a bounded stream, then prove that its producer released the shared context.
        var none = new LlmToolTurnRequest([ChatMessage.User("请写一首关于春天的长诗。")], [tool], toolChoice: LlmToolChoice.None);
        await using (var stream = service.StreamTurnAsync(none, timeout.Token).GetAsyncEnumerator(timeout.Token))
        {
            Assert.True(await stream.MoveNextAsync());
            Assert.IsType<LlmTurnTextDelta>(stream.Current);
        }

        const string restricted = """
            {
              "type":"object","properties":{"sku":{"type":"string","enum":["A17"]},"units":{"type":"integer"}},
              "required":["sku"],"additionalProperties":false
            }
            """;
        var strictTool = new LlmToolDefinition("get_stock", "库存", restricted, strict: true);
        var invalid = ChatMessage.User("请调用 get_stock，必须传入空对象 {}，不要提供 sku。");
        var strict = new LlmToolTurnRequest([invalid], [strictTool], toolChoice: LlmToolChoice.Required);
        var constrained = await service.StreamTurnAsync(strict, timeout.Token).ToListAsync(timeout.Token);
        var enforced = constrained.OfType<LlmToolCallEvent>().ToArray();
        Assert.NotEmpty(enforced);
        Assert.All(enforced, item =>
        {
            using var args = JsonDocument.Parse(item.ArgumentsJson);
            Assert.Equal("A17", args.RootElement.GetProperty("sku").GetString());
        });
        output.WriteLine($"Required + strict: {enforced.Length} call(s), {enforced[0].ArgumentsJson}");
    }
}
