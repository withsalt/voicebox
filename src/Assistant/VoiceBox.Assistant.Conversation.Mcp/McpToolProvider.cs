using System.Text;
using System.Text.Json;
using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;
using ModelContextProtocol;
using ModelContextProtocol.Client;
using ModelContextProtocol.Protocol;
using ModelContextProtocol.Extensions.Tasks;
using VoiceBox.Assistant.Conversation.Abstractions.Tools;

namespace VoiceBox.Assistant.Conversation.Mcp;

/// <summary>
/// 一个 MCP 工具来源。它拥有 client 连接, 并把协议结果转换为公共工具结果模型。
/// 审批、Schema 校验、并发/重试预算与历史关联由消费该来源的会话负责。
/// </summary>
/// <remarks>
/// 使用 <see cref="CreateStdio"/> 或 <see cref="CreateStreamableHttp"/> 创建实例。创建只校验并
/// 冻结配置, 不启动进程、不连接网络、不发现工具; 这些动作发生在 <see cref="StartAsync"/>。
/// 一个实例对应一个 MCP Server。
/// </remarks>
public sealed class McpToolProvider : IConversationToolProvider, IConversationToolProviderMetadata
{
    private static readonly TimeSpan MaxTimerDelay = TimeSpan.FromMilliseconds(uint.MaxValue - 1);
    private static readonly IReadOnlyDictionary<ConversationToolId, RegisteredTool> EmptyTools = new Dictionary<ConversationToolId, RegisteredTool>();

    private readonly McpServerRegistration[] _servers;
    private readonly ILoggerFactory _loggerFactory;
    private readonly ILogger _logger;
    private readonly object _stateLock = new();
    private readonly SemaphoreSlim _lifecycleGate = new(1, 1);
    private readonly List<McpClient> _clients = [];
    // Replaced as a whole and never mutated once published: in-flight calls may still read it while stopping.
    private volatile IReadOnlyDictionary<ConversationToolId, RegisteredTool> _tools = EmptyTools;
    private volatile IReadOnlyList<ConversationToolDefinition> _catalog = Array.Empty<ConversationToolDefinition>();
    private volatile bool _started;
    private bool _starting;
    private CancellationTokenSource? _startCts;
    private int _disposed;

    private McpToolProvider(IReadOnlyList<McpServerRegistration> servers, ILoggerFactory? loggerFactory)
    {
        ArgumentNullException.ThrowIfNull(servers);
        _servers = servers.ToArray();
        if (_servers.Length == 0)
            throw new ArgumentException("At least one MCP server registration is required.", nameof(servers));
        if (_servers.Select(static server => server.Alias).Distinct(StringComparer.Ordinal).Count() != _servers.Length)
        {
            throw new ArgumentException("MCP server aliases must be unique.", nameof(servers));
        }
        ServerAliases = Array.AsReadOnly(_servers.Select(static server => server.Alias).ToArray());
        _loggerFactory = loggerFactory ?? NullLoggerFactory.Instance;
        _logger = _loggerFactory.CreateLogger<McpToolProvider>();
    }

    /// <summary>创建 stdio MCP 工具来源。</summary>
    /// <param name="alias">工具来源别名。</param>
    /// <param name="configure">配置 server 选项; 返回后配置即被冻结。</param>
    /// <param name="loggerFactory">可选。接收 MCP client、transport 与本来源的诊断日志; 未提供时不输出日志。</param>
    public static McpToolProvider CreateStdio(string alias, Action<StdioMcpServerOptions> configure, ILoggerFactory? loggerFactory = null)
    {
        ArgumentNullException.ThrowIfNull(configure);
        var options = new StdioMcpServerOptions();
        configure(options);
        return new McpToolProvider([options.Freeze(alias)], loggerFactory);
    }

    /// <summary>创建 Streamable HTTP MCP 工具来源。</summary>
    /// <param name="alias">工具来源别名。</param>
    /// <param name="configure">配置 server 选项; 返回后配置即被冻结。</param>
    /// <param name="loggerFactory">可选。接收 MCP client、transport 与本来源的诊断日志; 未提供时不输出日志。</param>
    public static McpToolProvider CreateStreamableHttp(
        string alias,
        Action<StreamableHttpMcpServerOptions> configure,
        ILoggerFactory? loggerFactory = null)
    {
        ArgumentNullException.ThrowIfNull(configure);
        var options = new StreamableHttpMcpServerOptions();
        configure(options);
        return new McpToolProvider([options.Freeze(alias)], loggerFactory);
    }

    /// <summary>本来源在连接前即可确定的 server 别名。</summary>
    public IReadOnlyList<string> ServerAliases { get; }

    public async Task StartAsync(CancellationToken cancellationToken = default)
    {
        CancellationTokenSource startCts;
        lock (_stateLock)
        {
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            if (_started || _starting)
                throw new InvalidOperationException("The MCP tool provider is already started.");
            cancellationToken.ThrowIfCancellationRequested();
            _starting = true;
            startCts = new CancellationTokenSource();
            _startCts = startCts;
        }

        var newClients = new List<McpClient>(_servers.Length);
        var newTools = new Dictionary<ConversationToolId, RegisteredTool>();
        bool enteredGate = false;
        try
        {
            using var linked = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken, startCts.Token);
            await _lifecycleGate.WaitAsync(linked.Token).ConfigureAwait(false);
            enteredGate = true;
            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            linked.Token.ThrowIfCancellationRequested();

            foreach (McpServerRegistration registration in _servers)
                await AddServerAsync(registration, newClients, newTools, linked.Token).ConfigureAwait(false);

            ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
            linked.Token.ThrowIfCancellationRequested();

            _clients.AddRange(newClients);
            newClients.Clear();
            _tools = newTools;
            _catalog = Array.AsReadOnly(newTools.Values.Select(static value => value.Definition).ToArray());
            _started = true;
        }
        catch
        {
            await DisposeClientListAsync(newClients).ConfigureAwait(false);
            throw;
        }
        finally
        {
            lock (_stateLock)
            {
                _starting = false;
                if (ReferenceEquals(_startCts, startCts))
                    _startCts = null;
            }
            startCts.Dispose();
            if (enteredGate)
                _lifecycleGate.Release();
        }
    }

    public ValueTask<IReadOnlyList<ConversationToolDefinition>> GetToolsAsync(CancellationToken cancellationToken = default)
    {
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        cancellationToken.ThrowIfCancellationRequested();
        if (!_started)
            throw new InvalidOperationException("The MCP tool provider is not started.");
        return ValueTask.FromResult(_catalog);
    }

    public async ValueTask<ConversationToolResult> InvokeAsync(ConversationToolCall call, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(call);
        ObjectDisposedException.ThrowIf(Volatile.Read(ref _disposed) != 0, this);
        if (!_started)
            throw new InvalidOperationException("The MCP tool provider is not started.");
        if (!_tools.TryGetValue(call.ToolId, out RegisteredTool? registered))
            return ConversationToolResult.FromKind(ConversationToolResultKind.ProtocolError, "unknown_mcp_tool");

        return await ExecuteMcpAsync(registered, call, cancellationToken).ConfigureAwait(false);
    }

    public Task StopAsync() => StopCoreAsync();

    public async ValueTask DisposeAsync()
    {
        if (Interlocked.Exchange(ref _disposed, 1) != 0)
            return;

        await StopCoreAsync().ConfigureAwait(false);
    }

    private async Task StopCoreAsync()
    {
        CancellationTokenSource? startCts;
        lock (_stateLock)
            startCts = _startCts;
        if (startCts is not null)
        {
            try { await startCts.CancelAsync().ConfigureAwait(false); } catch { }
        }

        await _lifecycleGate.WaitAsync().ConfigureAwait(false);
        try
        {
            _started = false;
            _catalog = Array.Empty<ConversationToolDefinition>();
            _tools = EmptyTools;
            await DisposeClientListAsync(_clients).ConfigureAwait(false);
        }
        finally
        {
            _lifecycleGate.Release();
        }
    }

    private async Task AddServerAsync(
        McpServerRegistration registration,
        List<McpClient> clients,
        Dictionary<ConversationToolId, RegisteredTool> tools,
        CancellationToken cancellationToken)
    {
        IClientTransport transport = CreateTransport(registration);
        using var connect = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        CancelAfterIfBounded(connect, registration.ConnectTimeout);
        McpClient client;
        try
        {
            client = await McpClient.CreateAsync(transport, clientOptions: null, _loggerFactory, connect.Token).ConfigureAwait(false);
        }
        catch
        {
            if (transport is IAsyncDisposable disposable)
                await disposable.DisposeAsync().ConfigureAwait(false);
            throw;
        }

        clients.Add(client);
        // The per-server semaphore is never disposed: a left-behind call may still be unwinding
        // from cancellation and would otherwise throw ObjectDisposedException from Release.
        var executionGate = new SemaphoreSlim(registration.MaxConcurrentCalls, registration.MaxConcurrentCalls);
        using var discovery = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        CancelAfterIfBounded(discovery, registration.RequestTimeout);
        IList<McpClientTool> discovered = await client.ListToolsAsync(options: null, discovery.Token).ConfigureAwait(false);
        foreach (McpClientTool mcpTool in discovered)
        {
            if (registration.AllowedTools.Count > 0 && !registration.AllowedTools.Contains(mcpTool.Name))
            {
                continue;
            }

            Tool protocol = mcpTool.ProtocolTool;
            string? outputSchemaJson = protocol.OutputSchema is JsonElement { ValueKind: not (JsonValueKind.Undefined or JsonValueKind.Null) } outputSchema
                ? outputSchema.GetRawText()
                : null;
            var descriptor = new ConversationToolDescriptor(
                protocol.Name,
                registration.DisplayName,
                protocol.Description ?? string.Empty,
                protocol.InputSchema.GetRawText(),
                outputSchemaJson,
                registration.DefaultRisk,
                registration.ExecutionPolicy,
                executionPrompt: null,
                timeout: registration.RequestTimeout);
            var definition = new ConversationToolDefinition(new ConversationToolId(registration.Alias, protocol.Name), descriptor);
            if (!tools.TryAdd(definition.Id, new RegisteredTool(definition, mcpTool, client, registration, executionGate)))
            {
                throw new InvalidOperationException($"Duplicate MCP tool identity '{definition.Id}'.");
            }
        }
    }

    private IClientTransport CreateTransport(McpServerRegistration registration)
    {
        if (registration.Transport == McpServerTransport.Stdio)
        {
            Dictionary<string, string?> environment = StdioClientTransportOptions.GetDefaultEnvironmentVariables();
            foreach ((string name, string? value) in registration.EnvironmentVariables)
                environment[name] = value;
            return new StdioClientTransport(new StdioClientTransportOptions
            {
                Name = registration.Alias,
                Command = registration.Command!,
                Arguments = registration.Arguments.ToArray(),
                EnvironmentVariables = environment,
                InheritEnvironmentVariables = false,
                WorkingDirectory = registration.WorkingDirectory,
            }, _loggerFactory);
        }

        return new HttpClientTransport(new HttpClientTransportOptions
        {
            Name = registration.Alias,
            Endpoint = registration.Endpoint!,
            TransportMode = HttpTransportMode.StreamableHttp,
            ConnectionTimeout = registration.ConnectTimeout,
            AdditionalHeaders = new Dictionary<string, string>(registration.Headers),
        }, _loggerFactory);
    }

    private static async ValueTask<ConversationToolResult> ExecuteMcpAsync(
        RegisteredTool registered,
        ConversationToolCall call,
        CancellationToken cancellationToken)
    {
        McpServerRegistration server = registered.Server;
        if (Encoding.UTF8.GetByteCount(call.Arguments.GetRawText()) > server.MaxArgumentBytes)
            return ConversationToolResult.FromKind(ConversationToolResultKind.ProtocolError, "arguments_too_large");

        // The call owns its arguments, so the property values stay valid for the whole request.
        var arguments = new Dictionary<string, object?>(StringComparer.Ordinal);
        foreach (JsonProperty property in call.Arguments.EnumerateObject())
            arguments[property.Name] = property.Value;

        SemaphoreSlim executionGate = registered.ExecutionGate;
        using var timeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        CancelAfterIfBounded(timeout, server.RequestTimeout);
        bool acquired = false;
        bool dispatched = false;
        CallToolResult result;
        try
        {
            await executionGate.WaitAsync(timeout.Token).ConfigureAwait(false);
            acquired = true;
            timeout.Token.ThrowIfCancellationRequested();
            if (server.UseMcpTasks)
            {
                var taskArguments = arguments.ToDictionary(
                    static item => item.Key,
                    static item => (JsonElement)item.Value!,
                    StringComparer.Ordinal);
                dispatched = true;
                result = await registered.McpClient.CallToolWithPollingAsync(
                    new CallToolRequestParams
                    {
                        Name = registered.McpTool.ProtocolTool.Name,
                        Arguments = taskArguments,
                    },
                    checked((int)Math.Round(server.TaskPollingInterval.TotalMilliseconds)),
                    timeout.Token).ConfigureAwait(false);
            }
            else
            {
                dispatched = true;
                result = await registered.McpTool.CallAsync(arguments, progress: null, options: null, timeout.Token).ConfigureAwait(false);
            }
        }
        catch (OperationCanceledException) when (
            timeout.IsCancellationRequested && !cancellationToken.IsCancellationRequested)
        {
            // After dispatch, a timeout cannot prove that a remote mutation did not happen.
            bool unknownOutcome = dispatched && server.DefaultRisk is
                ConversationToolRisk.SideEffecting or
                ConversationToolRisk.Destructive or
                ConversationToolRisk.Privileged;
            return unknownOutcome
                ? ConversationToolResult.FromKind(ConversationToolResultKind.UnknownOutcome, "timeout")
                : ConversationToolResult.FromKind(ConversationToolResultKind.TimedOut, "timeout", isTransient: true);
        }
        finally
        {
            if (acquired)
                executionGate.Release();
        }

        if (TryDescribeUnsupportedContent(result) is { } unsupported)
        {
            return ConversationToolResult.FromKind(
                ConversationToolResultKind.UnsupportedCapability,
                "unsupported_content_type",
                structuredContentJson: unsupported);
        }

        IList<ContentBlock>? content = result.Content;
        string text = content is null
            ? string.Empty
            : string.Join("\n", content.OfType<TextContentBlock>().Select(static block => block.Text ?? string.Empty));
        string? structured = TryGetStructuredContent(result, out JsonElement element) ? element.GetRawText() : null;
        if (Encoding.UTF8.GetByteCount(text) > server.MaxResultBytes ||
            (structured is not null && Encoding.UTF8.GetByteCount(structured) > server.MaxResultBytes))
        {
            return ConversationToolResult.FromKind(ConversationToolResultKind.ProtocolError, "result_too_large");
        }

        return result.IsError == true
            ? ConversationToolResult.FromKind(ConversationToolResultKind.ToolError, "mcp_tool_error", text, structured)
            : ConversationToolResult.Success(text, structured);
    }

    /// <summary>
    /// Reports a result this release cannot represent for the model. Structured content and text
    /// are supported, so only a result whose payload is exclusively non-text blocks is rejected.
    /// </summary>
    private static string? TryDescribeUnsupportedContent(CallToolResult result)
    {
        if (TryGetStructuredContent(result, out _))
            return null;
        IList<ContentBlock>? content = result.Content;
        if (content is null || content.Count == 0 || content.OfType<TextContentBlock>().Any())
            return null;

        string[] kinds = content
            .Select(static block => block.Type)
            .Where(static type => !string.IsNullOrWhiteSpace(type))
            .Distinct(StringComparer.Ordinal)
            .ToArray();
        return JsonSerializer.Serialize(new
        {
            error = "unsupported_content_type",
            message = "This tool returned content this host cannot consume. Only text and structured content are supported.",
            contentTypes = kinds,
        });
    }

    private static bool TryGetStructuredContent(CallToolResult result, out JsonElement element)
    {
        if (result.StructuredContent is JsonElement { ValueKind: not (JsonValueKind.Undefined or JsonValueKind.Null) } value)
        {
            element = value;
            return true;
        }

        element = default;
        return false;
    }

    private static void CancelAfterIfBounded(CancellationTokenSource cts, TimeSpan delay)
    {
        if (delay < MaxTimerDelay)
            cts.CancelAfter(delay);
    }

    private async Task DisposeClientListAsync(List<McpClient> clients)
    {
        for (int index = clients.Count - 1; index >= 0; index--)
        {
            try
            {
                await clients[index].DisposeAsync().ConfigureAwait(false);
            }
            catch (Exception exception)
            {
                _logger.LogWarning(exception, "Closing an MCP client connection failed.");
            }
        }
        clients.Clear();
    }

    private sealed record RegisteredTool(
        ConversationToolDefinition Definition,
        McpClientTool McpTool,
        McpClient McpClient,
        McpServerRegistration Server,
        SemaphoreSlim ExecutionGate);
}
