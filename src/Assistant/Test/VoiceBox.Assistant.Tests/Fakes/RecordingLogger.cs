using Microsoft.Extensions.Logging;

namespace VoiceBox.Assistant.Tests.Fakes;

internal sealed class RecordingLogger : ILogger
{
    private readonly Lock _sync = new();
    private readonly List<(LogLevel Level, string Message)> _entries = [];

    public IReadOnlyList<(LogLevel Level, string Message)> Entries
    {
        get { lock (_sync) return [.. _entries]; }
    }

    public IDisposable? BeginScope<TState>(TState state) where TState : notnull => null;

    public bool IsEnabled(LogLevel logLevel) => true;

    public void Log<TState>(LogLevel logLevel, EventId eventId, TState state, Exception? exception, Func<TState, Exception?, string> formatter)
    {
        string text = formatter(state, exception);
        lock (_sync)
            _entries.Add((logLevel, text));
    }
}
