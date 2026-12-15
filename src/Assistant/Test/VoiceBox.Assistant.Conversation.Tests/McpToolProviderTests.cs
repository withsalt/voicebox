using System.Net;
using System.Net.Sockets;
using VoiceBox.Assistant.Conversation.Abstractions.Tools;
using VoiceBox.Assistant.Conversation.Mcp;
using Xunit;

namespace VoiceBox.Assistant.Conversation.Tests;

public sealed class McpToolProviderTests
{
    [Fact]
    public async Task CreateStreamableHttp_WithMaxValueTimeouts_DoesNotThrowArgumentOutOfRangeOnStart()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;

        await using McpToolProvider provider = McpToolProvider.CreateStreamableHttp("srv", options =>
        {
            options.Endpoint = new Uri($"http://127.0.0.1:{port}/mcp");
            options.ConnectTimeout = TimeSpan.MaxValue;
            options.RequestTimeout = TimeSpan.MaxValue;
        });

        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(100));
        Exception ex = await Record.ExceptionAsync(() => provider.StartAsync(cts.Token));
        Assert.NotNull(ex);
        Assert.IsNotType<ArgumentOutOfRangeException>(ex);
    }

    [Fact]
    public async Task StartAsync_ConcurrentDuplicateCall_ThrowsInvalidOperationException()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;

        await using McpToolProvider provider = McpToolProvider.CreateStreamableHttp("srv", options =>
        {
            options.Endpoint = new Uri($"http://127.0.0.1:{port}/mcp");
            options.ConnectTimeout = TimeSpan.FromSeconds(5);
        });

        // Hold TCP connection open without responding so StartAsync stays in-flight.
        Task<Socket> acceptTask = listener.AcceptSocketAsync();
        Task firstStart = provider.StartAsync();
        using Socket accepted = await acceptTask.WaitAsync(TimeSpan.FromSeconds(2));

        await Assert.ThrowsAsync<InvalidOperationException>(() => provider.StartAsync());

        // StopAsync cancels the in-flight StartAsync and completes cleanly.
        await provider.StopAsync();
        await Assert.ThrowsAnyAsync<Exception>(() => firstStart);
    }

    [Fact]
    public async Task DisposeAsync_WhileStartInFlight_CancelsStartAndPreventsRestart()
    {
        using var listener = new TcpListener(IPAddress.Loopback, 0);
        listener.Start();
        int port = ((IPEndPoint)listener.LocalEndpoint).Port;

        McpToolProvider provider = McpToolProvider.CreateStreamableHttp("srv", options =>
        {
            options.Endpoint = new Uri($"http://127.0.0.1:{port}/mcp");
            options.ConnectTimeout = TimeSpan.FromSeconds(5);
        });

        Task<Socket> acceptTask = listener.AcceptSocketAsync();
        Task firstStart = provider.StartAsync();
        using Socket accepted = await acceptTask.WaitAsync(TimeSpan.FromSeconds(2));

        await provider.DisposeAsync();
        await Assert.ThrowsAnyAsync<Exception>(() => firstStart);
        await Assert.ThrowsAsync<ObjectDisposedException>(() => provider.StartAsync());
        await Assert.ThrowsAsync<ObjectDisposedException>(() => provider.GetToolsAsync().AsTask());
        await Assert.ThrowsAsync<ObjectDisposedException>(() =>
            provider.InvokeAsync(new ConversationToolCall("c1", new ConversationToolId("srv", "tool"), "{}")).AsTask());
    }
}
