using VoiceBox.Assistant.Kernel.Signals;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Models;

namespace VoiceBox.Assistant.Runtime.Control.State;

/// <summary>
/// Narrow semantic commit port granted exclusively to <c>Runtime.Control.Handlers</c> and
/// <see cref="AssistantControlLoopRouter"/>. Wraps the single
/// <see cref="AssistantControlLoopTurnWriter"/> without adding a second ID allocator or commit path.
/// </summary>
internal sealed class TurnCommitPort
{
    private readonly AssistantControlLoopTurnWriter _writer;

    public TurnCommitPort(AssistantControlLoopTurnWriter writer)
    {
        _writer = writer ?? throw new ArgumentNullException(nameof(writer));
    }

    public KernelCommitResult TryCommit(TurnSignal signal) => _writer.Commit(signal);

    public KernelCommitResult CommitRequired(TurnSignal signal, string source)
    {
        KernelCommitResult result = _writer.Commit(signal);
        if (!result.Accepted)
        {
            throw new InvalidOperationException($"TurnKernel rejected a runtime-owned semantic decision from '{source}'.");
        }

        return result;
    }
}
