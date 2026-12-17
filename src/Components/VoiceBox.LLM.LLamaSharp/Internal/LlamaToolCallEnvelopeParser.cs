using System.Text.Json;

namespace VoiceBox.LLM.LLamaSharp.Internal;

internal abstract record LlamaToolCallOutcome
{
    private LlamaToolCallOutcome() { }

    public sealed record Final(string Text) : LlamaToolCallOutcome;

    public sealed record ToolCalls(IReadOnlyList<LlamaToolCall> Calls) : LlamaToolCallOutcome;
}

internal sealed record LlamaToolCall(string ToolName, string ArgumentsJson);

internal static class LlamaToolCallEnvelopeParser
{
    internal const int MaximumEnvelopeCharacters = 65_536;
    private const int MaximumCalls = 16;

    public static LlamaToolCallOutcome Parse(string output, LlamaToolCallCatalog catalog)
    {
        ArgumentNullException.ThrowIfNull(output);
        ArgumentNullException.ThrowIfNull(catalog);
        if (string.IsNullOrWhiteSpace(output))
            throw new FormatException("The model returned an empty structured response.");
        if (output.Length > MaximumEnvelopeCharacters)
            throw new FormatException($"The structured response exceeds {MaximumEnvelopeCharacters} characters.");

        if (catalog.Protocol != LlamaToolProtocol.Json)
        {
            if (!LlamaNativeToolCodec.IsCallPrefix(output.AsSpan().TrimStart()[0], catalog.Protocol))
            {
                if (catalog.Choice.MustCall)
                    throw new FormatException("A tool call is required.");
                return new LlamaToolCallOutcome.Final(output);
            }

            output = LlamaNativeToolCodec.ToEnvelope(output, catalog);
        }

        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(output, new JsonDocumentOptions
            {
                AllowTrailingCommas = false,
                CommentHandling = JsonCommentHandling.Disallow,
                MaxDepth = 32,
            });
        }
        catch (JsonException exception)
        {
            throw new FormatException("The model returned invalid JSON for a structured turn.", exception);
        }

        using (document)
        {
            JsonElement root = document.RootElement;
            if (root.ValueKind != JsonValueKind.Object)
                throw new FormatException("A structured response must be a JSON object.");
            JsonProperty[] properties = root.EnumerateObject().ToArray();
            EnsureUnique(properties, "response");
            if (properties.Length != 1)
                throw new FormatException("A structured response must contain exactly one output field.");

            JsonProperty property = properties[0];
            if (property.NameEquals("text"))
            {
                if (catalog.Choice.MustCall)
                    throw new FormatException("A tool call is required.");
                if (property.Value.ValueKind != JsonValueKind.String || string.IsNullOrWhiteSpace(property.Value.GetString()))
                {
                    throw new FormatException("The response 'text' field must be a non-empty string.");
                }
                return new LlamaToolCallOutcome.Final(property.Value.GetString()!);
            }

            if (!property.NameEquals("tool_calls"))
                throw new FormatException($"Unsupported structured response field '{property.Name}'.");
            if (property.Value.ValueKind != JsonValueKind.Array)
                throw new FormatException("The response 'tool_calls' field must be an array.");

            JsonElement.ArrayEnumerator calls = property.Value.EnumerateArray();
            var parsedCalls = new List<LlamaToolCall>();
            foreach (JsonElement call in calls)
            {
                if (parsedCalls.Count >= MaximumCalls)
                    throw new FormatException($"A structured response may contain at most {MaximumCalls} tool calls.");
                if (call.ValueKind != JsonValueKind.Object)
                    throw new FormatException("Each tool call must be a JSON object.");

                JsonProperty[] fields = call.EnumerateObject().ToArray();
                EnsureUnique(fields, "tool call");
                if (fields.Length != 2 || !call.TryGetProperty("name", out JsonElement name) || !call.TryGetProperty("arguments", out JsonElement arguments))
                {
                    throw new FormatException("Each tool call must contain only 'name' and 'arguments'.");
                }
                if (name.ValueKind != JsonValueKind.String || !catalog.ToolsByName.ContainsKey(name.GetString()!))
                {
                    throw new FormatException("The model requested a tool that is not in the current catalog.");
                }
                if (arguments.ValueKind != JsonValueKind.Object)
                    throw new FormatException("Tool call arguments must be a JSON object.");
                EnsureUniquePropertiesRecursively(arguments);
                catalog.ValidateArguments(name.GetString()!, arguments);
                parsedCalls.Add(new LlamaToolCall(name.GetString()!, arguments.GetRawText()));
            }

            if (parsedCalls.Count == 0)
                throw new FormatException("A tool request must contain at least one tool call.");
            return new LlamaToolCallOutcome.ToolCalls(Array.AsReadOnly(parsedCalls.ToArray()));
        }
    }

    private static void EnsureUniquePropertiesRecursively(JsonElement value)
    {
        if (value.ValueKind == JsonValueKind.Object)
        {
            JsonProperty[] properties = value.EnumerateObject().ToArray();
            EnsureUnique(properties, "tool arguments");
            foreach (JsonProperty property in properties)
                EnsureUniquePropertiesRecursively(property.Value);
        }
        else if (value.ValueKind == JsonValueKind.Array)
        {
            foreach (JsonElement item in value.EnumerateArray())
                EnsureUniquePropertiesRecursively(item);
        }
    }

    private static void EnsureUnique(IReadOnlyList<JsonProperty> properties, string description)
    {
        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (JsonProperty property in properties)
        {
            if (!names.Add(property.Name))
                throw new FormatException($"The {description} contains duplicate field '{property.Name}'.");
        }
    }
}
