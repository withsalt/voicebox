using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.CoreDomain.State;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class TurnAdmissionPolicyTests
{
    [Theory]
    [InlineData(false, false, AssistantWakeMode.ContinuousConversation, "alice", null, false, true)]
    [InlineData(true, true, AssistantWakeMode.ContinuousConversation, "alice", null, false, false)]
    [InlineData(true, true, AssistantWakeMode.ContinuousConversation, "alice", "unknown", false, false)]
    [InlineData(true, true, AssistantWakeMode.ContinuousConversation, "alice", "bob", true, true)]
    [InlineData(true, false, AssistantWakeMode.ContinuousConversation, "alice", "bob", true, false)]
    [InlineData(true, false, AssistantWakeMode.ContinuousConversation, "alice", "alice", true, true)]
    [InlineData(true, false, AssistantWakeMode.ContinuousConversation, null, "bob", true, true)]
    [InlineData(true, false, AssistantWakeMode.WaitingForWakeWord, "alice", "bob", true, true)]
    [InlineData(true, false, AssistantWakeMode.Disabled, "alice", "bob", true, true)]
    [InlineData(true, false, AssistantWakeMode.ContinuousConversation, "alice", "ALICE", true, false)]
    public void AllowsUserSwitch_AcrossAllPolicyCombinations_EnforcesStrictOrdinalContinuousSwitchRule(
        bool identityRequired,
        bool allowContinuousSwitch,
        AssistantWakeMode wakeMode,
        string? sessionFocusUserId,
        string? candidateUserId,
        bool isKnownUser,
        bool expected)
    {
        // Act
        bool actual = TurnAdmissionPolicy.AllowsUserSwitch(identityRequired, allowContinuousSwitch, wakeMode, sessionFocusUserId, candidateUserId, isKnownUser);

        // Assert
        Assert.Equal(expected, actual);
    }
}
