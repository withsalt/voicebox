using VoiceBox.Assistant.Api.Users;

namespace VoiceBox.Assistant.Runtime.Context;

/// <summary>只读用户身份快照解析契约，供事件分发器补全说话人快照，隔离事件层与用户槽位管理层。</summary>
internal interface IUserIdentityLookup
{
    AssistantUserIdentity Resolve(string? userId);
}
