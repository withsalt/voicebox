using System.Text;

namespace VoiceBox.LLM.LLamaSharp.Internal;

/// <summary>Streams only an unambiguous final answer. A call batch stays private until the entire response validates.</summary>
internal sealed class LlamaToolStreamDecoder(LlamaToolCallCatalog catalog)
{
    private const string TextPrefix = "{\"text\":\"";
    private readonly StringBuilder _output = new();
    private int _prefix;
    private bool _calls;
    private bool _closed;
    private bool _escape;
    private int _hexDigits;
    private int _codeUnit;
    private char? _highSurrogate;

    public string Feed(string chunk)
    {
        if (chunk.Length > LlamaToolCallEnvelopeParser.MaximumEnvelopeCharacters - _output.Length)
            throw new FormatException("The structured response exceeds the character limit.");
        _output.Append(chunk);
        if (_calls || _closed || catalog.Choice.MustCall)
            return string.Empty;

        bool json = catalog.Protocol == LlamaToolProtocol.Json;
        var delta = new StringBuilder(chunk.Length);
        foreach (char character in chunk)
        {
            if (!json && _prefix == 0)
            {
                if (char.IsWhiteSpace(character))
                    continue;
                if (LlamaNativeToolCodec.IsCallPrefix(character, catalog.Protocol))
                {
                    _calls = true;
                    break;
                }
                _prefix = 1;
            }

            if (json && _prefix < TextPrefix.Length)
            {
                // Whitespace is allowed around the object key and colon, never inside the key itself.
                if ((character is ' ' or '\t' or '\n' or '\r') && _prefix is 0 or 1 or 7 or 8)
                    continue;
                if (character != TextPrefix[_prefix])
                {
                    _calls = true;
                    break;
                }
                _prefix++;
                continue;
            }

            char value = character;
            if (_hexDigits > 0)
            {
                if (!char.IsAsciiHexDigit(character))
                    throw new FormatException("Invalid JSON Unicode escape.");
                _codeUnit = (_codeUnit << 4) + (character <= '9' ? character - '0' : char.ToUpperInvariant(character) - 'A' + 10);
                if (--_hexDigits > 0)
                    continue;
                value = (char)_codeUnit;
            }
            else if (_escape)
            {
                _escape = false;
                if (character == 'u')
                {
                    _hexDigits = 4;
                    _codeUnit = 0;
                    continue;
                }
                value = character switch
                {
                    '"' or '\\' or '/' => character,
                    'n' => '\n',
                    'r' => '\r',
                    't' => '\t',
                    'b' => '\b',
                    'f' => '\f',
                    _ => throw new FormatException("Invalid JSON string escape."),
                };
            }
            else if (json && character == '\\')
            {
                _escape = true;
                continue;
            }
            else if (json && character == '"')
            {
                _closed = true;
                break;
            }
            else if (json && character < ' ')
                throw new FormatException("Unescaped JSON control character.");

            if (_highSurrogate is char high)
            {
                if (!char.IsLowSurrogate(value))
                    throw new FormatException("Incomplete Unicode surrogate pair.");
                delta.Append(high).Append(value);
                _highSurrogate = null;
            }
            else if (char.IsHighSurrogate(value))
                _highSurrogate = value;
            else if (char.IsLowSurrogate(value))
                throw new FormatException("Unexpected low surrogate.");
            else
                delta.Append(value);
        }
        return delta.ToString();
    }

    public LlamaToolCallOutcome Complete()
    {
        if (_highSurrogate is not null)
            throw new FormatException("Incomplete Unicode surrogate pair.");
        var result = LlamaToolCallEnvelopeParser.Parse(_output.ToString(), catalog);
        if (result is LlamaToolCallOutcome.Final && (_calls || catalog.Protocol == LlamaToolProtocol.Json && !_closed))
            throw new FormatException("Invalid final answer prefix.");
        return result;
    }
}
