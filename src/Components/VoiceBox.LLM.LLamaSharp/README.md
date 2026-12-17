# VoiceBox.LLM.LLamaSharp 工具调用

普通文本接口保持原有行为。调用 `IToolCallingStreamLLMService.StreamTurnAsync` 可完成一次带工具的模型推理。需要自动执行、审批、结果回传和多轮续推时，使用 [Conversation 的工具会话](../../Assistant/VoiceBox.Assistant.Conversation/README.md#工具会话)。

## 直接调用

```csharp
using VoiceBox.Core.Services.LLMService.Models;

var stock = new LlmToolDefinition("get_stock", "查询商品实时库存", """
    {
      "type": "object",
      "properties": { "sku": { "type": "string" } },
      "required": ["sku"],
      "additionalProperties": false
    }
    """, strict: true);
var request = new LlmToolTurnRequest([ChatMessage.User("查询 A17 库存")], [stock], toolChoice: LlmToolChoice.Specific("get_stock"));

await foreach (var item in llm.StreamTurnAsync(request, cancellationToken))
{
    if (item is LlmTurnTextDelta text)
        Console.Write(text.Text);
    if (item is LlmToolCallEvent call)
        Console.WriteLine($"请求工具 {call.ToolName}，调用 ID 为 {call.CallId}");
}
```

| 策略 | 本次推理允许的输出 |
| --- | --- |
| `LlmToolChoice.Auto` | 默认。模型决定回答或请求工具 |
| `LlmToolChoice.None` | 只允许回答 |
| `LlmToolChoice.Required` | 至少一个目录内的调用，目录不能为空 |
| `LlmToolChoice.Specific(name)` | 至少一次调用指定工具，名称必须在目录中 |

必须依赖实时数据的请求应选 Required 或 Specific。强制调用只约束模型发出的请求，工具可能失败，模型也可能错误总结结果。直接使用 Provider 时，请先收集本批调用并等待 `LlmTurnCompletedEvent`，再按业务策略执行。将 `ChatMessage.AssistantToolCalls` 和每个 ID 对应的 `ChatMessage.ToolResult` 追加到历史，下一次推理使用 Auto 或 None。每个用户请求可包含多个推理轮次。

## 约束与协议

- `strict: true` 为每个工具生成单独的 GBNF 规则，覆盖必填项、已声明字段的类型、枚举、常量、嵌套对象和数组。生成时优先按声明顺序输出必填字段，然后输出可选字段。范围、正则及组合约束等由 JsonSchema.Net 在整批发布前校验。校验失败抛出异常，不发布本批调用。建议给需要固定字段的对象显式声明 `properties` 和 `additionalProperties: false`。
- 模型 profile 默认选择协议。Qwen3 使用 `<tool_call>` 内的 JSON，Qwen3.5 使用 function 和 parameter 标签，Gemma 4 使用 declaration、call 和 response 标记，Llama 3 使用 name 和 parameters 及 ipython 结果角色。Qwen3.5 和 Gemma 4 的原生参数路径支持具名标量，含嵌套参数等不适配的工具时整批回退到通用 JSON。其他 profile 默认使用通用 JSON。可设置 `LLamaSharpLLMOptions.ToolProtocol = LlamaToolProtocol.Json` 强制兼容模式。
- 工具请求和最终回答互斥。通用 JSON 的 text 字段会增量解码，原生文本按片段转发。协议标记、参数和调用 ID 不进入文本事件。收到不完整的工具请求时会抛出异常。结构化推理关闭 Thinking，每次重新预填上下文。
- 每次推理最多注册 64 个工具、请求 16 次调用。调用使用独立 ID，业务侧需自行处理幂等性。

## 验证

在仓库根目录运行 `dotnet test src/Components/Test/VoiceBox.LLM.LLamaSharp.Tests`。默认跳过需要真实模型的测试。将 `VOICEBOX_LLAMA_TEST_MODEL` 设置为本机 GGUF 路径可运行库存查询、续推、提前结束枚举和参数约束的 CPU 测试。可用 `VOICEBOX_LLAMA_TEST_PROTOCOL=Json` 验证兼容模式。测试只使用本地模拟库存。
