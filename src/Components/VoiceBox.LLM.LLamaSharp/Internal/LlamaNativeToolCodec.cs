using System.Text;
using System.Text.Json;
using System.Text.Json.Nodes;
using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.LLM.LLamaSharp.Internal;

/// <summary>Native wire formats. Only a complete, validated batch can become tool events.</summary>
internal static class LlamaNativeToolCodec
{
    private const string GemmaQuote = "<|\"|>";

    public static bool Supports(LlmToolDefinition tool)
    {
        using JsonDocument document = JsonDocument.Parse(tool.InputSchemaJson);
        JsonElement root = document.RootElement;
        bool closed = root.TryGetProperty("additionalProperties", out var extra) && extra.ValueKind == JsonValueKind.False;
        if (!root.TryGetProperty("properties", out var properties))
            return closed && !root.TryGetProperty("required", out _);
        if (properties.ValueKind != JsonValueKind.Object || (!closed && !properties.EnumerateObject().Any()))
            return false;

        foreach (var property in properties.EnumerateObject())
        {
            if (!SafeKey(property.Name) || property.Value.ValueKind != JsonValueKind.Object)
                return false;
            if (!property.Value.TryGetProperty("type", out var type) || type.ValueKind != JsonValueKind.String)
                return false;
            if (type.GetString() is not ("string" or "integer" or "number" or "boolean" or "null"))
                return false;
            if (property.Value.TryGetProperty("const", out var literal) && !SupportsLiteral(literal))
                return false;
            if (property.Value.TryGetProperty("enum", out var choices) && !choices.EnumerateArray().All(SupportsLiteral))
                return false;
        }

        return !root.TryGetProperty("required", out var names) || names.EnumerateArray().All(name => properties.TryGetProperty(name.GetString()!, out _));
    }

    private static bool SupportsLiteral(JsonElement literal) => literal.ValueKind switch
    {
        JsonValueKind.String => !literal.GetString()!.Any(static ch => ch == '<' || char.IsControl(ch)),
        JsonValueKind.Array or JsonValueKind.Object => false,
        _ => true,
    };

    private static bool SafeKey(string key) => key.Length > 0 && key.All(static c => char.IsAsciiLetterOrDigit(c) || c is '_' or '.' or '-');

    public static bool IsCallPrefix(char first, LlamaToolProtocol protocol) => first == (protocol == LlamaToolProtocol.Llama3 ? '{' : '<');

    public static string FormatValue(JsonElement value, LlamaToolProtocol protocol)
    {
        if (value.ValueKind != JsonValueKind.String)
            return JsonSerializer.Serialize(value, LlamaToolPromptBuilder.Json);
        string text = Escape(value.GetString()!);
        return protocol == LlamaToolProtocol.Gemma4 ? GemmaQuote + text + GemmaQuote : text;
    }

    private static string Escape(string text) => text.Replace("<", "\\u003c", StringComparison.Ordinal);

    public static string GemmaDeclaration(LlmToolDefinition tool)
    {
        using JsonDocument document = JsonDocument.Parse(tool.InputSchemaJson);
        var declaration = new StringBuilder("<|tool>declaration:").Append(tool.Name).Append("{description:")
            .Append(GemmaQuote).Append(Escape(tool.Description)).Append(GemmaQuote).Append(",parameters:");
        AppendGemmaSchema(declaration, document.RootElement);
        return declaration.Append("}<tool|>").ToString();
    }

    private static void AppendGemmaSchema(StringBuilder result, JsonElement value)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.Object:
                result.Append('{');
                bool first = true;
                foreach (var field in value.EnumerateObject())
                {
                    if (!first)
                        result.Append(',');
                    first = false;
                    result.Append(Escape(field.Name)).Append(':');
                    if (field.Name == "type" && field.Value.ValueKind == JsonValueKind.String)
                        result.Append(GemmaQuote).Append(Escape(field.Value.GetString()!.ToUpperInvariant())).Append(GemmaQuote);
                    else
                        AppendGemmaSchema(result, field.Value);
                }
                result.Append('}');
                break;
            case JsonValueKind.Array:
                result.Append('[');
                int index = 0;
                foreach (var item in value.EnumerateArray())
                {
                    if (index++ > 0)
                        result.Append(',');
                    AppendGemmaSchema(result, item);
                }
                result.Append(']');
                break;
            default:
                result.Append(FormatValue(value, LlamaToolProtocol.Gemma4));
                break;
        }
    }

    public static string FormatCall(ToolCallContent call, LlamaToolProtocol protocol)
    {
        using JsonDocument document = JsonDocument.Parse(call.ArgumentsJson);
        JsonElement args = document.RootElement;
        if (args.ValueKind != JsonValueKind.Object || !SafeKey(call.ToolName))
            throw new FormatException("Invalid tool history.");

        if (protocol == LlamaToolProtocol.Qwen3)
            return "<tool_call>\n" + JsonSerializer.Serialize(new { name = call.ToolName, arguments = args }, LlamaToolPromptBuilder.Json) + "\n</tool_call>";
        if (protocol == LlamaToolProtocol.Llama3)
            return JsonSerializer.Serialize(new { name = call.ToolName, parameters = args }, LlamaToolPromptBuilder.Json);

        var result = new StringBuilder();
        bool gemma = protocol == LlamaToolProtocol.Gemma4;
        result.Append(gemma ? "<|tool_call>call:" + call.ToolName + "{" : "<tool_call>\n<function=" + call.ToolName + ">\n");
        bool first = true;
        foreach (var property in args.EnumerateObject())
        {
            if (!SafeKey(property.Name))
                throw new FormatException("Invalid tool parameter name in history.");
            string value = FormatValue(property.Value, protocol);
            if (gemma)
                result.Append(first ? "" : ",").Append(property.Name).Append(':').Append(value);
            else
                result.Append("<parameter=").Append(property.Name).Append(">\n").Append(value).Append("\n</parameter>\n");
            first = false;
        }
        return result.Append(gemma ? "}<tool_call|>" : "</function>\n</tool_call>").ToString();
    }

    public static string ToEnvelope(string output, LlamaToolCallCatalog catalog)
    {
        var calls = new List<string>();
        ReadOnlySpan<char> rest = output.AsSpan().Trim();
        while (!rest.IsEmpty)
        {
            if (calls.Count == 16)
                throw new FormatException("Too many tool calls.");
            calls.Add(catalog.Protocol switch
            {
                LlamaToolProtocol.Qwen3 => ReadJsonCall(ref rest, true),
                LlamaToolProtocol.Llama3 => ReadJsonCall(ref rest, false),
                LlamaToolProtocol.Qwen35 => ReadNamedCall(ref rest, catalog, false),
                LlamaToolProtocol.Gemma4 => ReadNamedCall(ref rest, catalog, true),
                _ => throw new NotSupportedException(),
            });
            rest = rest.TrimStart();
            if (!rest.IsEmpty && catalog.Protocol == LlamaToolProtocol.Llama3)
            {
                Consume(ref rest, ";");
                rest = rest.TrimStart();
                if (rest.IsEmpty)
                    throw new FormatException("Missing tool call after separator.");
            }
        }
        return "{\"tool_calls\":[" + string.Join(',', calls) + "]}";
    }

    private static string ReadJsonCall(ref ReadOnlySpan<char> rest, bool qwen)
    {
        if (qwen)
            Consume(ref rest, "<tool_call>");
        try
        {
            var reader = new Utf8JsonReader(Encoding.UTF8.GetBytes(rest.ToString()));
            using JsonDocument document = JsonDocument.ParseValue(ref reader);
            JsonElement root = document.RootElement;
            string raw = root.GetRawText();
            rest = rest.TrimStart()[raw.Length..].TrimStart();
            if (qwen)
            {
                Consume(ref rest, "</tool_call>");
                return raw;
            }

            if (root.ValueKind != JsonValueKind.Object || root.EnumerateObject().Count() != 2 ||
                !root.TryGetProperty("name", out var name) || !root.TryGetProperty("parameters", out var parameters))
                throw new FormatException("Invalid Llama 3 tool call.");
            return "{\"name\":" + name.GetRawText() + ",\"arguments\":" + parameters.GetRawText() + "}";
        }
        catch (JsonException ex)
        {
            throw new FormatException("Invalid native JSON tool call.", ex);
        }
    }

    private static string ReadNamedCall(ref ReadOnlySpan<char> rest, LlamaToolCallCatalog catalog, bool gemma)
    {
        Consume(ref rest, gemma ? "<|tool_call>call:" : "<tool_call>\n<function=");
        string name = Take(ref rest, gemma ? "{" : ">\n");
        if (!catalog.ToolsByName.TryGetValue(name, out var tool))
            throw new FormatException("Unknown native tool.");

        using JsonDocument schema = JsonDocument.Parse(tool.InputSchemaJson);
        var args = new JsonObject();
        string end = gemma ? "}<tool_call|>" : "</function>\n</tool_call>";
        while (!rest.StartsWith(end, StringComparison.Ordinal))
        {
            if (!gemma)
                Consume(ref rest, "<parameter=");
            else if (args.Count > 0)
            {
                Consume(ref rest, ",");
                rest = rest.TrimStart();
            }

            string key = Take(ref rest, gemma ? ":" : ">\n");
            if (args.ContainsKey(key) || !schema.RootElement.TryGetProperty("properties", out var properties) || !properties.TryGetProperty(key, out var field))
                throw new FormatException("Unknown or duplicate native parameter.");

            bool isString = field.GetProperty("type").GetString() == "string";
            string value;
            if (!gemma)
                value = Take(ref rest, "\n</parameter>\n");
            else if (isString)
            {
                Consume(ref rest, GemmaQuote);
                value = Take(ref rest, GemmaQuote);
            }
            else
            {
                int boundary = rest.IndexOfAny(',', '}');
                if (boundary < 0)
                    throw new FormatException("Incomplete Gemma parameter.");
                value = rest[..boundary].ToString();
                rest = rest[boundary..];
            }

            if (isString)
                args.Add(key, JsonValue.Create(value));
            else
            {
                try
                {
                    var scalar = JsonNode.Parse(value);
                    if (scalar is JsonArray or JsonObject)
                        throw new FormatException("Expected a scalar parameter.");
                    args.Add(key, scalar);
                }
                catch (JsonException ex)
                {
                    throw new FormatException("Invalid scalar parameter.", ex);
                }
            }
        }
        Consume(ref rest, end);
        return JsonSerializer.Serialize(new { name, arguments = args }, LlamaToolPromptBuilder.Json);
    }

    private static void Consume(ref ReadOnlySpan<char> input, string expected)
    {
        if (!input.StartsWith(expected, StringComparison.Ordinal))
            throw new FormatException("Unexpected native tool delimiter.");
        input = input[expected.Length..];
    }

    private static string Take(ref ReadOnlySpan<char> input, string delimiter)
    {
        int index = input.IndexOf(delimiter, StringComparison.Ordinal);
        if (index < 0)
            throw new FormatException("Incomplete native tool call.");
        string value = input[..index].ToString();
        input = input[(index + delimiter.Length)..];
        return value;
    }
}
