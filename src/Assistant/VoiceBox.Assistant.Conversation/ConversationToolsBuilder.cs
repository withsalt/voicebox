using VoiceBox.Assistant.Conversation.Abstractions.Tools;

namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 为工具会话注册本地工具、外部工具来源和审批策略。
/// 支持通过 <c>owned: false</c> 借用跨多用户会话共享的无状态工具或 MCP 提供者，避免每用户重复拉起外部子进程。
/// </summary>
public sealed class ConversationToolsBuilder
{
    private readonly List<ToolRegistration> _tools = [];
    private readonly List<ToolProviderRegistration> _providers = [];
    private IConversationToolApprovalPolicy? _approvalPolicy;
    private ConversationToolOptions _options = new();
    private bool _optionsSpecified;

    /// <summary>
    /// 注册一个进程内工具。<paramref name="owned"/> 为 true 时由会话拥有并在释放时处置；
    /// 为 false 时视为借用（跨多用户共享无状态工具），会话释放时不处置该工具。
    /// </summary>
    public ConversationToolsBuilder AddTool(IConversationTool tool, bool owned = true)
    {
        ArgumentNullException.ThrowIfNull(tool);
        _tools.Add(new ToolRegistration(tool, owned));
        return this;
    }

    /// <summary>
    /// 注册一个外部工具来源（例如 MCP）。<paramref name="owned"/> 为 true 时由会话管理启停与释放；
    /// 为 false 时视为已由宿主启动并托管生命周期的共享无状态来源，会话仅发现并调用其工具，不启停也不释放。
    /// </summary>
    public ConversationToolsBuilder AddToolProvider(IConversationToolProvider provider, bool owned = true)
    {
        ArgumentNullException.ThrowIfNull(provider);
        _providers.Add(new ToolProviderRegistration(provider, owned));
        return this;
    }

    public ConversationToolsBuilder UseApprovalPolicy(IConversationToolApprovalPolicy approvalPolicy)
    {
        ArgumentNullException.ThrowIfNull(approvalPolicy);
        if (_approvalPolicy is not null)
            throw new InvalidOperationException("A tool approval policy is already registered.");
        _approvalPolicy = approvalPolicy;
        return this;
    }

    /// <summary>
    /// Configures the default tool options and stores a validated snapshot when the callback returns.
    /// </summary>
    public ConversationToolsBuilder UseOptions(Action<ConversationToolOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(configure);
        if (_optionsSpecified)
            throw new InvalidOperationException("Tool options are already registered.");

        var options = new ConversationToolOptions();
        configure(options);
        if (_optionsSpecified)
            throw new InvalidOperationException("Tool options are already registered.");

        _options = options.Clone();
        _optionsSpecified = true;
        return this;
    }

    internal ToolConfiguration Build()
    {
        if (_tools.Count == 0 && _providers.Count == 0)
            throw new InvalidOperationException("UseTools must register at least one tool or provider.");

        string? duplicateLocal = _tools
            .GroupBy(
                static entry => (entry.Tool.Descriptor ?? throw new InvalidOperationException("A local tool returned a null descriptor.")).Name,
                StringComparer.Ordinal)
            .FirstOrDefault(static group => group.Count() > 1)?.Key;
        if (duplicateLocal is not null)
            throw new InvalidOperationException($"Local tool '{duplicateLocal}' is already registered.");

        var aliases = new HashSet<string>(StringComparer.Ordinal) { "local" };
        foreach (ToolProviderRegistration entry in _providers)
        {
            if (entry.Provider is not IConversationToolProviderMetadata metadata)
                continue;
            foreach (string alias in metadata.ServerAliases)
            {
                if (string.Equals(alias, "local", StringComparison.Ordinal))
                    throw new ArgumentException("Tool provider alias 'local' is reserved for AddTool registrations.", nameof(entry.Provider));
                if (!aliases.Add(alias))
                    throw new InvalidOperationException($"Tool provider alias '{alias}' is already registered.");
            }
        }

        return new ToolConfiguration(_tools.ToArray(), _providers.ToArray(), _approvalPolicy, _options);
    }
}
