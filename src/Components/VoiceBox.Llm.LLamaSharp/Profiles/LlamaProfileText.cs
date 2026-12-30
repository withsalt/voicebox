using System;

namespace VoiceBox.Llm.LLamaSharp
{
    internal static class LlamaProfileText
    {
        public static bool Contains(string? source, string value) => source?.Contains(value, StringComparison.OrdinalIgnoreCase) ?? false;
    }
}
