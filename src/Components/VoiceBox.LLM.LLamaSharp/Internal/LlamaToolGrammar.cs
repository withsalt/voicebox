using System.Text;
using System.Text.Json;
using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.LLM.LLamaSharp.Internal;

/// <summary>Compiles a separate argument production for each function. Schema validation also runs before publishing the batch.</summary>
internal sealed class LlamaToolGrammar
{
    private readonly StringBuilder _rules = new();
    private int _nextRule;

    public static string Build(LlamaToolCallCatalog catalog)
    {
        var compiler = new LlamaToolGrammar();
        var grammar = new StringBuilder();
        bool json = catalog.Protocol == LlamaToolProtocol.Json;
        string root = catalog.Tools.Count == 0 ? "final" : catalog.Choice.MustCall ? "tool-request" : "final | tool-request";
        grammar.Append("root ::= ").AppendLine(root);
        grammar.AppendLine(json
            ? "final ::= \"{\" ws \"\\\"text\\\"\" ws \":\" ws json-string ws \"}\""
            : """final ::= [^<{\x00-\x20] [^<\x00-\x08\x0b\x0c\x0e-\x1f]*""");

        if (catalog.Tools.Count > 0)
        {
            grammar.AppendLine(json
                ? "tool-request ::= \"{\" ws \"\\\"tool_calls\\\"\" ws \":\" ws \"[\" ws tool-call-list-16 ws \"]\" ws \"}\""
                : "tool-request ::= tool-call-list-16");
            grammar.Append("tool-call ::= ").AppendJoin(" | ", catalog.Tools.Select(tool => compiler.Call(tool, catalog.Protocol))).AppendLine();
            string separator = catalog.Protocol switch
            {
                LlamaToolProtocol.Json => " ws \",\" ws ",
                LlamaToolProtocol.Llama3 => " \";\" ws ",
                LlamaToolProtocol.Qwen3 or LlamaToolProtocol.Qwen35 => " \"\\n\" ",
                _ => " ",
            };
            grammar.AppendLine("tool-call-list-1 ::= tool-call");
            for (int count = 2; count <= 16; count++)
                grammar.Append($"tool-call-list-{count} ::= tool-call (").Append(separator).AppendLine($"tool-call-list-{count - 1})?");
        }

        grammar.Append(compiler._rules);
        grammar.AppendLine("""json-integer ::= "-"? ("0" | [1-9] [0-9]*)""");
        grammar.AppendLine("""native-string ::= [^<\x00-\x1f]*""");
        grammar.AppendLine("json-string ::= \"\\\"\" json-char* \"\\\"\"");
        grammar.AppendLine("""json-char ::= [^"\\\x00-\x1F] | "\\" ( "\"" | "\\" | "/" | "b" | "f" | "n" | "r" | "t" ) | unicode-bmp | unicode-pair""");
        grammar.AppendLine("""unicode-bmp ::= "\\" "u" ( [0-9a-cA-C] hex hex hex | [dD] [0-7] hex hex | [e-fE-F] hex hex hex )""");
        grammar.AppendLine("""unicode-pair ::= "\\" "u" [dD] [89aAbB] hex hex "\\" "u" [dD] [c-fC-F] hex hex""");
        grammar.AppendLine("hex ::= [0-9a-fA-F]");
        grammar.AppendLine("""json-number ::= "-"? ("0" | [1-9] [0-9]*) ("." [0-9]+)? ([eE] [+-]? [0-9]+)?""");
        grammar.AppendLine("""ws ::= [ \t\n\r]*""");

        const int maximumNesting = 24;
        grammar.Append("json-value-").Append(maximumNesting)
            .AppendLine(" ::= json-string | json-number | \"true\" | \"false\" | \"null\"");
        for (int depth = maximumNesting; depth >= 1; depth--)
        {
            if (depth < maximumNesting)
            {
                grammar.Append("json-value-").Append(depth)
                    .Append(" ::= json-string | json-number | \"true\" | \"false\" | \"null\" | json-object-")
                    .Append(depth).Append(" | json-array-").Append(depth).AppendLine();
            }
            grammar.Append("json-property-").Append(depth).Append(" ::= json-string ws \":\" ws json-value-").Append(depth).AppendLine();
            grammar.Append("json-object-").Append(depth - 1).Append(" ::= \"{\" ws \"}\" | \"{\" ws json-property-")
                .Append(depth).Append(" (ws \",\" ws json-property-").Append(depth).Append(")* ws \"}\"").AppendLine();
            grammar.Append("json-array-").Append(depth - 1).Append(" ::= \"[\" ws \"]\" | \"[\" ws json-value-").Append(depth)
                .Append(" (ws \",\" ws json-value-").Append(depth).Append(")* ws \"]\"").AppendLine();
        }

        return grammar.ToString().ReplaceLineEndings("\n");
    }

    private static string GbnfTerminal(string value)
    {
        var terminal = new StringBuilder("\"");
        foreach (char character in value)
        {
            terminal.Append(character switch
            {
                '\\' => "\\\\",
                '"' => "\\\"",
                '\n' => "\\n",
                '\r' => "\\r",
                '\t' => "\\t",
                _ => character.ToString(),
            });
        }
        return terminal.Append('"').ToString();
    }

    private string Call(LlmToolDefinition tool, LlamaToolProtocol protocol)
    {
        using JsonDocument document = JsonDocument.Parse(tool.InputSchemaJson);
        var schema = document.RootElement;
        if (protocol is LlamaToolProtocol.Qwen35 or LlamaToolProtocol.Gemma4)
        {
            string fields = Fields(schema, protocol, 0);
            if (protocol == LlamaToolProtocol.Gemma4)
                return $"{GbnfTerminal("<|tool_call>call:" + tool.Name + "{")} {fields} {GbnfTerminal("}<tool_call|>")}";

            return $"{GbnfTerminal("<tool_call>\n<function=" + tool.Name + ">\n")} {fields} {GbnfTerminal("</function>\n</tool_call>")}";
        }

        string args = tool.Strict ? JsonObject(schema, 0) : "json-object-0";
        string key = protocol == LlamaToolProtocol.Llama3 ? "parameters" : "arguments";
        string name = GbnfTerminal(JsonSerializer.Serialize(tool.Name));
        string call = $"\"{{\" ws \"\\\"name\\\"\" ws \":\" ws {name} ws \",\" ws \"\\\"{key}\\\"\" ws \":\" ws {args} ws \"}}\"";
        return protocol == LlamaToolProtocol.Qwen3 ? $"\"<tool_call>\\n\" {call} \"\\n</tool_call>\"" : call;
    }

    private string Rule(string expression)
    {
        string name = $"schema-{++_nextRule}";
        _rules.Append(name).Append(" ::= ").AppendLine(expression);
        return name;
    }

    private string JsonObject(JsonElement schema, int depth)
    {
        if (depth >= 24)
            throw new ArgumentException("Strict tool schemas may nest at most 24 levels.");
        if (!schema.TryGetProperty("properties", out _) && !schema.TryGetProperty("required", out _) && !IsClosed(schema))
            return $"json-object-{depth}";
        string fields = Fields(schema, LlamaToolProtocol.Json, depth);
        return Rule($"\"{{\" ws {fields} \"}}\"");
    }

    private static bool IsClosed(JsonElement schema) =>
        schema.TryGetProperty("additionalProperties", out var additional) && additional.ValueKind == JsonValueKind.False;

    // Required fields first, then an ordered subsequence of optional fields. The suffix rules avoid 2^n alternatives.
    private string Fields(JsonElement schema, LlamaToolProtocol protocol, int depth)
    {
        var required = schema.TryGetProperty("required", out var names)
            ? names.EnumerateArray().Select(static name => name.GetString()!).ToHashSet(StringComparer.Ordinal)
            : new HashSet<string>(StringComparer.Ordinal);
        var mandatory = new List<string>();
        var optional = new List<string>();
        if (schema.TryGetProperty("properties", out var properties))
        {
            foreach (var property in properties.EnumerateObject())
            {
                string value = Value(property.Value, protocol, depth + 1);
                string field = protocol switch
                {
                    LlamaToolProtocol.Qwen35 => $"{GbnfTerminal("<parameter=" + property.Name + ">\n")} {value} \"\\n</parameter>\\n\"",
                    LlamaToolProtocol.Gemma4 => $"{GbnfTerminal(property.Name + ":")} {value}",
                    _ => $"{GbnfTerminal(JsonSerializer.Serialize(property.Name, LlamaToolPromptBuilder.Json))} ws \":\" ws {value} ws",
                };
                (required.Remove(property.Name) ? mandatory : optional).Add(Rule(field));
            }
        }

        if (required.Count > 0)
        {
            if (IsClosed(schema) || protocol != LlamaToolProtocol.Json)
                throw new ArgumentException("A required property is missing from the tool schema's properties.");
            foreach (string key in required)
                mandatory.Add(Rule($"{GbnfTerminal(JsonSerializer.Serialize(key))} ws \":\" ws json-value-{depth + 1} ws"));
        }

        string separator = protocol == LlamaToolProtocol.Qwen35 ? " " : " \",\" ws ";
        string prefix = string.Join(separator, mandatory);
        if (optional.Count == 0)
            return prefix;
        string suffix = optional[^1];
        for (int i = optional.Count - 2; i >= 0; i--)
            suffix = Rule($"{optional[i]} ({separator}{suffix})? | {suffix}");
        return mandatory.Count == 0 ? $"({suffix})?" : $"{prefix} ({separator}{suffix})?";
    }

    private string Value(JsonElement schema, LlamaToolProtocol protocol, int depth)
    {
        if (depth > 24)
            throw new ArgumentException("Strict tool schemas may nest at most 24 levels.");
        if (schema.ValueKind == JsonValueKind.True)
            return $"json-value-{depth}";
        if (schema.ValueKind != JsonValueKind.Object)
            throw new ArgumentException("Expected an object schema for a tool parameter.");

        if (schema.TryGetProperty("const", out var constant))
            return Literal(constant, protocol);
        if (schema.TryGetProperty("enum", out var values))
        {
            if (values.GetArrayLength() == 0)
                throw new ArgumentException("Tool parameter enum cannot be empty.");
            return Rule(string.Join(" | ", values.EnumerateArray().Select(value => Literal(value, protocol))));
        }

        if (!schema.TryGetProperty("type", out var type))
            return schema.TryGetProperty("properties", out _) ? JsonObject(schema, depth) : $"json-value-{depth}";
        if (type.ValueKind == JsonValueKind.Array)
        {
            if (type.GetArrayLength() == 0)
                throw new ArgumentException("Tool parameter type cannot be empty.");
            return Rule(string.Join(" | ", type.EnumerateArray().Select(item => TypedValue(item.GetString(), schema, protocol, depth))));
        }
        return TypedValue(type.GetString(), schema, protocol, depth);
    }

    private string TypedValue(string? type, JsonElement schema, LlamaToolProtocol protocol, int depth)
    {
        if (depth == 24 && type == "array")
            throw new ArgumentException("Strict tool schemas may nest at most 24 levels.");

        return type switch
        {
            "string" when protocol == LlamaToolProtocol.Qwen35 => "native-string",
            "string" when protocol == LlamaToolProtocol.Gemma4 => "\"<|\\\"|>\" native-string \"<|\\\"|>\"",
            "string" => "json-string",
            "integer" => "json-integer",
            "number" => "json-number",
            "boolean" => "(\"true\" | \"false\")",
            "null" => "\"null\"",
            "object" => JsonObject(schema, depth),
            "array" => JsonArray(schema, depth),
            _ => throw new ArgumentException($"Unknown JSON Schema type '{type}'."),
        };
    }

    private string JsonArray(JsonElement schema, int depth)
    {
        if (!schema.TryGetProperty("items", out var item))
            return $"json-array-{depth}";
        string value = Value(item, LlamaToolProtocol.Json, depth + 1);
        return Rule($"\"[\" ws ({value} ws (\",\" ws {value} ws)*)? \"]\"");
    }

    private static string Literal(JsonElement value, LlamaToolProtocol protocol)
    {
        if (protocol is LlamaToolProtocol.Qwen35 or LlamaToolProtocol.Gemma4)
            return GbnfTerminal(LlamaNativeToolCodec.FormatValue(value, protocol));
        return GbnfTerminal(JsonSerializer.Serialize(value, LlamaToolPromptBuilder.Json));
    }
}
