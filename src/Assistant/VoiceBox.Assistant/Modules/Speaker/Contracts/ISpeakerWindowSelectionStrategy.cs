using VoiceBox.Assistant.Modules.Speaker.Models;

namespace VoiceBox.Assistant.Modules.Speaker.Contracts;

/// <summary>Pure window selection algorithm operating only on window descriptors and readonly values.</summary>
internal interface ISpeakerWindowSelectionStrategy
{
    bool RequiresSpeechCoverage { get; }

    bool UsesFocusForRequiredEvidenceEnd { get; }

    int SelectWindows(in SpeakerWindowSelectionRequest request, ReadOnlySpan<SpeakerWindowDescriptor> candidates, Span<SpeakerSampleRange> destination);
}
