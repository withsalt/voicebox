using VoiceBox.Assistant.Api.Users;
using VoiceBox.Assistant.Capabilities.Response.Adapters;
using VoiceBox.Assistant.Capabilities.Response.Contracts;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class FakeResponseUserResolver(ConversationResponseAdapter adapter) : IResponseUserResolver
{
    public TaskCompletionSource? AcquireEntered { get; set; }
    public TaskCompletionSource? ReleaseAcquire { get; set; }

    public AssistantUserIdentity ResolveSpeakerInfo(string userId) => new(userId, userId, null, true);

    public TtsSynthesisOptions? ResolveTtsOptions(string userId) => null;

    public async ValueTask<IResponseUserLease> AcquireAsync(string userId, CancellationToken cancellationToken)
    {
        cancellationToken.ThrowIfCancellationRequested();
        AcquireEntered?.TrySetResult();
        if (ReleaseAcquire is { } gate)
            await gate.Task.WaitAsync(cancellationToken).ConfigureAwait(false);

        var identity = new AssistantUserIdentity(userId, userId, null, true);
        var convUser = new ConversationUser(userId, userId);
        return new FakeResponseUserLease(adapter, identity, convUser);
    }
}
