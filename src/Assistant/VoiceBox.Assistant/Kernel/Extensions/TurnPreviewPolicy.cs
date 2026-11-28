using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Kernel.Models;

namespace VoiceBox.Assistant.Kernel.Extensions;

/// <summary>
/// Single source of truth for whether a committed turn snapshot authorizes streaming recognition previews.
/// </summary>
internal static class TurnPreviewPolicy
{
    public static bool AllowsSpeakingPreview(this TurnSnapshot snapshot, long sessionTurnId)
        => sessionTurnId > 0
            && snapshot.TurnId == sessionTurnId
            && snapshot.ConversationState is AssistantState.Listening or AssistantState.Recognizing
            && snapshot.Authorization is TurnAuthorizationStatus.NotRequired or TurnAuthorizationStatus.Authorized;
}
