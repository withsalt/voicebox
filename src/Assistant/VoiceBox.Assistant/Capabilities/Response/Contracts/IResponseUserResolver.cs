using VoiceBox.Assistant.Api.Users;
using VoiceBox.Core.Services.TtsService.Models;

namespace VoiceBox.Assistant.Capabilities.Response.Contracts;

/// <summary>响应模块面向用户会话槽的单向解析与租约获取契约，彻底切断 Response &lt;-&gt; Users 循环。</summary>
internal interface IResponseUserResolver
{
    AssistantUserIdentity ResolveSpeakerInfo(string userId);

    TtsSynthesisOptions? ResolveTtsOptions(string userId);

    ValueTask<IResponseUserLease> AcquireAsync(string userId, CancellationToken cancellationToken);
}
