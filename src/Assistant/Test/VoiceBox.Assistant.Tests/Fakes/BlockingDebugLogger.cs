using Microsoft.Extensions.Logging;
using Microsoft.Extensions.Logging.Abstractions;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class BlockingDebugLogger(string matchPrefix, TaskCompletionSource entered, TaskCompletionSource release) : ILogger
{
    public IDisposable BeginScope<TState>(TState state) where TState : notnull => NullLogger.Instance.BeginScope(state)!;

    public bool IsEnabled(LogLevel logLevel) => true;

    public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        string message = formatter(state, exception);
        if (message.StartsWith(matchPrefix, StringComparison.Ordinal))
        {
            entered.TrySetResult();
            release.Task.GetAwaiter().GetResult();
        }
    }
}
