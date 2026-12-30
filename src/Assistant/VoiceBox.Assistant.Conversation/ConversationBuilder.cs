using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using VoiceBox.Assistant.Conversation.Abstractions;
using VoiceBox.Core.Services.LLMService;

namespace VoiceBox.Assistant.Conversation;

/// <summary>
/// 组装一个默认会话实例。它只做静态配置、校验和对象组合，不建立网络连接。
/// </summary>
/// <remarks>
/// Build 成功后 builder 视为已使用；拥有型工具与外部来源由返回的会话管理并释放。
/// </remarks>
public sealed class ConversationBuilder
{
    private readonly IStreamLLMService _llm;
    private readonly List<IConversationContextProvider> _contextProviders = [];
    private readonly List<IConversationTurnObserver> _turnObservers = [];
    private LlmConversationOptions _options = new();
    private bool _optionsSpecified;
    private ITokenEstimator? _tokenEstimator;
    private IConversationCompactor? _compactor;
    private ConversationSessionSnapshot? _initialSnapshot;
    private IConversationSnapshotStore? _snapshotStore;
    private string? _snapshotUserId;
    private string? _boundUserId;
    private ConversationToolsBuilder? _toolsBuilder;
    private ILoggerFactory? _loggerFactory;
    private string? _conversationId;
    private int _built;

    public ConversationBuilder(IStreamLLMService llm)
        => _llm = llm ?? throw new ArgumentNullException(nameof(llm));

    /// <summary>
    /// 指定业务会话身份。未调用时自动生成。该身份在实例生命周期内稳定。
    /// </summary>
    public ConversationBuilder UseConversationId(string conversationId)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(conversationId);
        if (_conversationId is not null)
            throw new InvalidOperationException("A conversation id is already registered.");
        _conversationId = conversationId;
        return this;
    }

    /// <summary>
    /// Configures the default conversation options and stores a validated snapshot when the callback returns.
    /// </summary>
    public ConversationBuilder UseOptions(Action<LlmConversationOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(configure);
        if (_optionsSpecified)
            throw new InvalidOperationException("Conversation options are already registered.");

        var options = new LlmConversationOptions();
        configure(options);
        if (_optionsSpecified)
            throw new InvalidOperationException("Conversation options are already registered.");

        _options = options.Clone();
        _optionsSpecified = true;
        return this;
    }

    /// <summary>
    /// 指定会话使用的日志工厂。未调用时不输出日志。工具调用的结果与失败、后台任务故障、压缩与观察者异常和资源释放故障
    /// 都写入这里。日志包含工具身份、调用 ID、结果分类、耗时和异常；会话自身不写入对话文字、工具参数或工具返回内容。
    /// </summary>
    public ConversationBuilder UseLoggerFactory(ILoggerFactory loggerFactory)
    {
        ArgumentNullException.ThrowIfNull(loggerFactory);
        if (_loggerFactory is not null)
            throw new InvalidOperationException("A logger factory is already registered.");
        _loggerFactory = loggerFactory;
        return this;
    }

    /// <summary>
    /// 注册一个上下文提供者。每轮在构建模型请求前按注册顺序调用一次。
    /// </summary>
    public ConversationBuilder AddContextProvider(IConversationContextProvider provider)
    {
        ArgumentNullException.ThrowIfNull(provider);
        _contextProviders.Add(provider);
        return this;
    }

    /// <summary>
    /// 注册一个异步回合观察者。每轮提交、后台回填或旧轮次被移出活动窗口时在后台队列按序回调。
    /// </summary>
    public ConversationBuilder AddTurnObserver(IConversationTurnObserver observer)
    {
        ArgumentNullException.ThrowIfNull(observer);
        _turnObservers.Add(observer);
        return this;
    }

    /// <summary>
    /// 指定自定义 token 估算器。未调用时使用内置启发式估算器，并在提供真实 PromptTokens 的结构化工具会话中自适应校准。
    /// </summary>
    public ConversationBuilder UseTokenEstimator(ITokenEstimator tokenEstimator)
    {
        ArgumentNullException.ThrowIfNull(tokenEstimator);
        if (_tokenEstimator is not null)
            throw new InvalidOperationException("A token estimator is already registered.");
        _tokenEstimator = tokenEstimator;
        return this;
    }

    /// <summary>
    /// 启用滚动摘要压缩器。在上下文逼近预算或轮次水位线时，于后台将较早轮次合并压缩为前情摘要。
    /// </summary>
    public ConversationBuilder UseContextCompaction(IConversationCompactor compactor)
    {
        ArgumentNullException.ThrowIfNull(compactor);
        if (_compactor is not null)
            throw new InvalidOperationException("A context compactor is already registered.");
        _compactor = compactor;
        return this;
    }

    /// <summary>
    /// 使用内置的 <see cref="LlmConversationCompactor"/> 启用后台滚动摘要压缩。
    /// 省略 <paramref name="compactorLlm"/> 时复用当前会话借用的 LLM 服务；可传入独立轻量模型以避免与主对话争抢并发。
    /// </summary>
    public ConversationBuilder UseLlmContextCompaction(ILLMService? compactorLlm = null, string? compactionPrompt = null)
        => UseContextCompaction(new LlmConversationCompactor(compactorLlm ?? _llm, compactionPrompt));

    /// <summary>
    /// 从此前导出的 <see cref="ConversationSessionSnapshot"/> 恢复滚动摘要与活动历史。
    /// </summary>
    public ConversationBuilder RestoreSnapshot(ConversationSessionSnapshot snapshot)
    {
        ArgumentNullException.ThrowIfNull(snapshot);
        if (_initialSnapshot is not null)
            throw new InvalidOperationException("A session snapshot is already registered.");
        _initialSnapshot = snapshot;
        return this;
    }

    /// <summary>
    /// 将该会话强绑定到单一用户 ID。绑定后若收到其他 <see cref="ConversationUser.UserId"/> 的请求将立即抛出异常，
    /// 从代码层强制隔离不同用户的上下文，杜绝跨用户串话。
    /// </summary>
    public ConversationBuilder UseBoundUser(string userId)
    {
        if (!ConversationUser.IsValidUserId(userId))
            throw new ArgumentException("UserId must be a valid user identifier.", nameof(userId));
        if (_boundUserId is not null)
            throw new InvalidOperationException("A bound user id is already registered.");
        _boundUserId = userId;
        return this;
    }

    /// <summary>
    /// 注册内置的 <see cref="UserIdentityContextProvider"/>，将受信任说话人身份注入系统稳定背景位以保持前缀缓存命中。
    /// </summary>
    public ConversationBuilder UseUserIdentityContext(bool includeWhenUnauthenticated = true)
        => AddContextProvider(new UserIdentityContextProvider(includeWhenUnauthenticated));

    /// <summary>
    /// 绑定按用户 ID 隔离的会话快照存储。会话停止或释放时若存在已提交更新将自动原子持久化快照。
    /// </summary>
    public ConversationBuilder UseSnapshotStore(IConversationSnapshotStore store, string? userId = null)
    {
        ArgumentNullException.ThrowIfNull(store);
        if (userId is not null && !ConversationUser.IsValidUserId(userId))
            throw new ArgumentException("UserId must be a valid user identifier.", nameof(userId));
        if (_snapshotStore is not null)
            throw new InvalidOperationException("A snapshot store is already registered.");
        _snapshotStore = store;
        _snapshotUserId = userId;
        return this;
    }

    /// <summary>
    /// 启用结构化工具。注册的工具和来源由返回的会话管理（owned 为 true 时由会话释放）。
    /// </summary>
    public ConversationBuilder UseTools(Action<ConversationToolsBuilder> configure)
    {
        ArgumentNullException.ThrowIfNull(configure);
        if (_toolsBuilder is not null)
            throw new InvalidOperationException("Tools are already configured for this builder.");

        var tools = new ConversationToolsBuilder();
        configure(tools);
        if (_toolsBuilder is not null)
            throw new InvalidOperationException("Tools are already configured for this builder.");
        _toolsBuilder = tools;
        return this;
    }

    /// <summary>
    /// 构建会话。返回的实例由调用方负责释放；借用的 LLM 服务不会随会话释放。
    /// </summary>
    public IConversationSession Build()
    {
        if (Interlocked.Exchange(ref _built, 1) != 0)
            throw new InvalidOperationException("This conversation builder has already been used.");

        LlmConversationOptions options = _options;
        if (_compactor is not null && options.MaxHistoryTurns <= options.Context.MinRecentVerbatimTurns)
        {
            throw new InvalidOperationException(
                $"MaxHistoryTurns ({options.MaxHistoryTurns}) must be greater than Context.MinRecentVerbatimTurns " +
                $"({options.Context.MinRecentVerbatimTurns}) when context compaction is enabled.");
        }
        IConversationContextProvider[] contextProviders = _contextProviders.ToArray();
        IConversationTurnObserver[] turnObservers = _turnObservers.ToArray();
        string conversationId = _conversationId
            ?? (!string.IsNullOrWhiteSpace(_initialSnapshot?.ConversationId) ? _initialSnapshot.ConversationId : Guid.NewGuid().ToString("N"));
        if (_boundUserId is not null
            && _snapshotUserId is not null
            && !string.Equals(_boundUserId, _snapshotUserId, StringComparison.OrdinalIgnoreCase))
        {
            throw new InvalidOperationException(
                $"Snapshot user id '{_snapshotUserId}' must match bound user id '{_boundUserId}'.");
        }
        string? effectiveSnapshotUserId = _snapshotStore is null ? null : (_snapshotUserId ?? _boundUserId ?? ConversationUser.DefaultUserId);
        ILoggerFactory loggerFactory = _loggerFactory ?? NullLoggerFactory.Instance;

        if (_toolsBuilder is null)
        {
            ILogger logger = loggerFactory.CreateLogger<LlmConversationSession>();
            return new LlmConversationSession(
                conversationId,
                options,
                contextProviders,
                turnObservers,
                _tokenEstimator,
                _compactor,
                _initialSnapshot,
                _llm,
                logger,
                _boundUserId,
                _snapshotStore,
                effectiveSnapshotUserId);
        }

        ToolConfiguration tools = _toolsBuilder.Build();
        if (_llm is not IToolCallingStreamLLMService toolCallingService)
        {
            throw new InvalidOperationException(
                "The configured LLM service does not implement IToolCallingStreamLLMService, " +
                "so a tool-enabled conversation cannot be built.");
        }

        ILogger toolLogger = loggerFactory.CreateLogger<LlmToolConversationSession>();
        return new LlmToolConversationSession(
            conversationId,
            options,
            contextProviders,
            turnObservers,
            _tokenEstimator,
            _compactor,
            _initialSnapshot,
            toolCallingService,
            tools,
            toolLogger,
            _boundUserId,
            _snapshotStore,
            effectiveSnapshotUserId);
    }
}
