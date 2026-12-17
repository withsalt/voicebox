using System.Text.Json;
using System.Text.RegularExpressions;
using Json.Schema;
using VoiceBox.Core.Services.LLMService.Models;

namespace VoiceBox.LLM.LLamaSharp.Internal;

internal sealed class LlamaToolCallCatalog
{
    private const int MaxTools = 64;
    private const int MaxSchemaCharacters = 32_768;
    private const int MaxCatalogCharacters = 65_536;
    private static readonly Regex ToolNamePattern = new(@"\A[A-Za-z_][A-Za-z0-9_.-]{0,63}\z", RegexOptions.CultureInvariant | RegexOptions.Compiled);

    private readonly Dictionary<string, JsonSchema> _validators = new(StringComparer.Ordinal);

    private LlamaToolCallCatalog(LlmToolDefinition[] tools, LlmToolChoice choice, LlamaToolProtocol protocol)
    {
        Tools = Array.AsReadOnly(tools);
        ToolsByName = tools.ToDictionary(static tool => tool.Name, StringComparer.Ordinal);
        Choice = choice;
        Protocol = protocol;
        foreach (var tool in tools.Where(static tool => tool.Strict))
            _validators.Add(tool.Name, JsonSchema.FromText(tool.InputSchemaJson));

        SystemPrompt = LlamaToolPromptBuilder.BuildSystemPrompt(this);
        if (SystemPrompt.Length > MaxCatalogCharacters)
            throw new ArgumentException($"The tool catalog prompt exceeds {MaxCatalogCharacters} characters.", nameof(tools));
        Grammar = LlamaToolGrammar.Build(this);
    }

    public IReadOnlyList<LlmToolDefinition> Tools { get; }
    public IReadOnlyDictionary<string, LlmToolDefinition> ToolsByName { get; }
    public LlmToolChoice Choice { get; }
    public LlamaToolProtocol Protocol { get; }
    public string Grammar { get; }
    public string SystemPrompt { get; }

    public void ValidateArguments(string name, JsonElement arguments)
    {
        if (_validators.TryGetValue(name, out JsonSchema? schema) && !schema.Evaluate(arguments).IsValid)
            throw new FormatException($"Tool '{name}' arguments do not match its strict input schema.");
    }

    public static LlamaToolCallCatalog Create(
        IEnumerable<LlmToolDefinition> definitions,
        LlmToolChoice? choice = null,
        LlamaToolProtocol protocol = LlamaToolProtocol.Json)
    {
        ArgumentNullException.ThrowIfNull(definitions);
        choice ??= LlmToolChoice.Auto;
        if (!Enum.IsDefined(protocol))
            throw new ArgumentOutOfRangeException(nameof(protocol));
        LlmToolDefinition[] tools = definitions.ToArray();
        if (tools.Length > MaxTools)
        {
            throw new ArgumentException($"A local structured turn supports at most {MaxTools} tools; received {tools.Length}.", nameof(definitions));
        }

        var names = new HashSet<string>(StringComparer.Ordinal);
        foreach (LlmToolDefinition? tool in tools)
        {
            if (tool is null)
                throw new ArgumentException("Tool definitions cannot contain null values.", nameof(definitions));
            if (!ToolNamePattern.IsMatch(tool.Name))
            {
                throw new ArgumentException(
                    $"Tool name '{tool.Name}' is invalid. Use 1-64 ASCII letters, digits, '_', '.', or '-', " +
                    "starting with a letter or underscore.",
                    nameof(definitions));
            }
            if (!names.Add(tool.Name))
                throw new ArgumentException($"Tool name '{tool.Name}' is repeated.", nameof(definitions));
            if (tool.InputSchemaJson.Length > MaxSchemaCharacters)
            {
                throw new ArgumentException($"Tool '{tool.Name}' schema exceeds {MaxSchemaCharacters} characters.", nameof(definitions));
            }

            try
            {
                using JsonDocument schema = JsonDocument.Parse(tool.InputSchemaJson, new JsonDocumentOptions { MaxDepth = 64 });
                if (schema.RootElement.ValueKind != JsonValueKind.Object)
                    throw new JsonException("The schema root must be a JSON object.");
                if (schema.RootElement.TryGetProperty("type", out JsonElement schemaType) && !AllowsObjectArguments(schemaType))
                {
                    throw new JsonException("The schema root must allow object-valued arguments.");
                }
            }
            catch (JsonException exception)
            {
                throw new ArgumentException($"Tool '{tool.Name}' has an invalid JSON input schema.", nameof(definitions), exception);
            }
        }

        LlmToolDefinition[] selected = tools.Where(tool => choice.Allows(tool.Name)).ToArray();
        if (choice.MustCall && selected.Length == 0)
            throw new ArgumentException("The required tool is not available.", nameof(choice));

        // XML parameters and Gemma's unquoted keys need unambiguous names and scalar types.
        if ((protocol is LlamaToolProtocol.Qwen35 or LlamaToolProtocol.Gemma4) && !selected.All(LlamaNativeToolCodec.Supports))
            protocol = LlamaToolProtocol.Json;

        return new LlamaToolCallCatalog(selected, choice, protocol);
    }

    private static bool AllowsObjectArguments(JsonElement schemaType)
    {
        if (schemaType.ValueKind == JsonValueKind.String)
            return schemaType.GetString() == "object";
        if (schemaType.ValueKind != JsonValueKind.Array)
            return false;

        return schemaType.EnumerateArray().Any(static item => item.ValueKind == JsonValueKind.String && item.GetString() == "object");
    }
}
