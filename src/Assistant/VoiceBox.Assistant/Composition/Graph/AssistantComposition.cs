using VoiceBox.Assistant.Composition.Plans;

namespace VoiceBox.Assistant.Composition.Graph;

internal sealed class AssistantComposition
{
    public AssistantComposition(AssistantRuntimePlan runtimePlan, ModuleLifecyclePlan lifecycle, AssistantCompositionSnapshot snapshot)
    {
        RuntimePlan = runtimePlan ?? throw new ArgumentNullException(nameof(runtimePlan));
        Lifecycle = lifecycle ?? throw new ArgumentNullException(nameof(lifecycle));
        Snapshot = snapshot ?? throw new ArgumentNullException(nameof(snapshot));
    }

    public AssistantRuntimePlan RuntimePlan { get; }

    public ModuleLifecyclePlan Lifecycle { get; }

    public AssistantCompositionSnapshot Snapshot { get; }
}
