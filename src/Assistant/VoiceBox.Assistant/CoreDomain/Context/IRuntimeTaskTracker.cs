namespace VoiceBox.Assistant.CoreDomain.Context;

/// <summary>托管模块级后台任务，确保运行期停机时可确定性收敛等待。</summary>
internal interface IRuntimeTaskTracker
{
    void Track(Task task, string taskName, long? ownerTurnId = null);
}
