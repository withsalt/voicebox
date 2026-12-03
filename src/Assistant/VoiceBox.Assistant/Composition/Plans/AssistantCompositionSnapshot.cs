namespace VoiceBox.Assistant.Composition.Plans;

internal sealed record AssistantCompositionSnapshot(string ProfileId, IReadOnlyList<string> Capabilities)
{
    public IReadOnlyList<ModuleOwnership> Ownership { get; init; } = Array.AsReadOnly(Array.Empty<ModuleOwnership>());
}
