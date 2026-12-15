using System.Buffers;
using System.Globalization;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;
using System.Text.Unicode;

namespace VoiceBox.Assistant.Conversation.Internal;

/// <summary>
/// JSON settings for everything this assembly sends to the model. Non-ASCII text such as CJK stays literal
/// instead of being inflated into \uXXXX escapes. HTML-sensitive ASCII such as '&lt;' stays escaped exactly as
/// with the default encoder, so tool text is no closer to spelling an angle-bracket chat-template token.
/// </summary>
internal static class ModelJson
{
    private const int MaxCachedBufferCapacity = 65_536;
    private const int StackHashBytesLimit = 256;

    private static readonly JavaScriptEncoder Encoder = JavaScriptEncoder.Create(UnicodeRanges.All);
    private static readonly JsonWriterOptions WriterOptions = new() { Encoder = Encoder };

    [ThreadStatic]
    private static ArrayBufferWriter<byte>? s_cachedBuffer;

    public static JsonSerializerOptions SerializerOptions { get; } = new() { Encoder = Encoder };

    public static string Write(Action<Utf8JsonWriter> write)
    {
        ArrayBufferWriter<byte>? buffer = s_cachedBuffer;
        if (buffer is not null)
            s_cachedBuffer = null;
        else
            buffer = new ArrayBufferWriter<byte>(256);

        try
        {
            using (var writer = new Utf8JsonWriter(buffer, WriterOptions))
                write(writer);
            return Encoding.UTF8.GetString(buffer.WrittenSpan);
        }
        finally
        {
            if (buffer.Capacity <= MaxCachedBufferCapacity)
            {
                buffer.ResetWrittenCount();
                s_cachedBuffer = buffer;
            }
        }
    }

    /// <summary>
    /// Property-sorted text without insignificant whitespace. Equal JSON values always produce equal text, so the
    /// text can identify a value and keeps provider transcripts byte-stable.
    /// </summary>
    public static string Canonicalize(JsonElement value) => Write(writer => WriteCanonical(writer, value));

    /// <summary>Canonical text of a JSON document given as text.</summary>
    public static string Canonicalize(string json)
    {
        using JsonDocument document = JsonDocument.Parse(json);
        return Canonicalize(document.RootElement);
    }

    /// <summary>Stable 64-bit FNV-1a digest for correlation and name shortening. It is not collision resistant.</summary>
    public static string StableHash(string value)
    {
        const ulong offsetBasis = 14695981039346656037UL;
        const ulong prime = 1099511628211UL;

        int maxBytes = Encoding.UTF8.GetMaxByteCount(value.Length);
        byte[]? rented = null;
        Span<byte> utf8 = maxBytes <= StackHashBytesLimit ? stackalloc byte[StackHashBytesLimit] : (rented = ArrayPool<byte>.Shared.Rent(maxBytes));
        try
        {
            int length = Encoding.UTF8.GetBytes(value.AsSpan(), utf8);
            ulong hash = offsetBasis;
            for (int i = 0; i < length; i++)
            {
                hash ^= utf8[i];
                hash *= prime;
            }
            return hash.ToString("x16", CultureInfo.InvariantCulture);
        }
        finally
        {
            if (rented is not null)
                ArrayPool<byte>.Shared.Return(rented);
        }
    }

    private static void WriteCanonical(Utf8JsonWriter writer, JsonElement value)
    {
        switch (value.ValueKind)
        {
            case JsonValueKind.Object:
                WriteCanonicalObject(writer, value);
                break;
            case JsonValueKind.Array:
                writer.WriteStartArray();
                foreach (JsonElement item in value.EnumerateArray())
                    WriteCanonical(writer, item);
                writer.WriteEndArray();
                break;
            case JsonValueKind.String:
                writer.WriteStringValue(value.GetString());
                break;
            case JsonValueKind.Number:
                writer.WriteRawValue(value.GetRawText(), skipInputValidation: false);
                break;
            case JsonValueKind.True:
                writer.WriteBooleanValue(true);
                break;
            case JsonValueKind.False:
                writer.WriteBooleanValue(false);
                break;
            case JsonValueKind.Null:
                writer.WriteNullValue();
                break;
            default:
                throw new ArgumentException($"Unsupported JSON value kind '{value.ValueKind}'.", nameof(value));
        }
    }

    private static void WriteCanonicalObject(Utf8JsonWriter writer, JsonElement value)
    {
        writer.WriteStartObject();
        JsonElement.ObjectEnumerator enumerator = value.EnumerateObject();
        if (!enumerator.MoveNext())
        {
            writer.WriteEndObject();
            return;
        }

        JsonProperty first = enumerator.Current;
        if (!enumerator.MoveNext())
        {
            writer.WritePropertyName(first.Name);
            WriteCanonical(writer, first.Value);
            writer.WriteEndObject();
            return;
        }

        (string Name, JsonElement Value)[] rented = ArrayPool<(string, JsonElement)>.Shared.Rent(8);
        int count = 0;
        bool sorted = true;
        try
        {
            string prevName = first.Name;
            rented[count++] = (prevName, first.Value);
            string secondName = enumerator.Current.Name;
            if (StringComparer.Ordinal.Compare(prevName, secondName) > 0)
                sorted = false;
            prevName = secondName;
            rented[count++] = (secondName, enumerator.Current.Value);

            while (enumerator.MoveNext())
            {
                if (count == rented.Length)
                {
                    (string, JsonElement)[] larger = ArrayPool<(string, JsonElement)>.Shared.Rent(rented.Length * 2);
                    Array.Copy(rented, larger, count);
                    Array.Clear(rented, 0, count);
                    ArrayPool<(string, JsonElement)>.Shared.Return(rented);
                    rented = larger;
                }

                string name = enumerator.Current.Name;
                if (sorted && StringComparer.Ordinal.Compare(prevName, name) > 0)
                    sorted = false;
                prevName = name;
                rented[count++] = (name, enumerator.Current.Value);
            }

            if (!sorted)
            {
                // Stable insertion sort preserves duplicate-key ordering identically to LINQ OrderBy.
                for (int i = 1; i < count; i++)
                {
                    (string Name, JsonElement Value) key = rented[i];
                    int j = i - 1;
                    while (j >= 0 && StringComparer.Ordinal.Compare(rented[j].Name, key.Name) > 0)
                    {
                        rented[j + 1] = rented[j];
                        j--;
                    }
                    rented[j + 1] = key;
                }
            }

            for (int i = 0; i < count; i++)
            {
                writer.WritePropertyName(rented[i].Name);
                WriteCanonical(writer, rented[i].Value);
            }
        }
        finally
        {
            Array.Clear(rented, 0, count);
            ArrayPool<(string, JsonElement)>.Shared.Return(rented);
        }

        writer.WriteEndObject();
    }
}
