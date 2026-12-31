using System.Diagnostics;

namespace VoiceBox.Assistant.Tests.Fakes;

/// <summary>专用于验证 IL 级架构扫描器能捕获各类隐藏引用的正反自检目标类型。</summary>
[IlScannerSelfCheck(typeof(Version))]
internal sealed class IlScannerSelfCheckTarget<TConstraint> where TConstraint : IFormattable
{
    public static string RunHiddenBodyReferences()
    {
        try
        {
            Guid localId = Guid.Empty;
            bool ok = Uri.TryCreate("https://example.com", UriKind.Absolute, out _);
            int parsed = GenericHelper<decimal>();
            return ok && parsed == 0 ? localId.ToString("N") : string.Empty;
        }
        catch (FormatException)
        {
            return string.Empty;
        }
    }

    public static void CallAmbientClockApis()
    {
        _ = TimeProvider.System;
        _ = Stopwatch.GetTimestamp();
        _ = new Stopwatch();
        _ = Stopwatch.StartNew();
        _ = Environment.TickCount64;
        _ = DateTime.UtcNow;
        _ = DateTimeOffset.UtcNow;
        Thread.Sleep(0);
        _ = Task.Delay(1);
        _ = Task.CompletedTask.WaitAsync(TimeSpan.FromMilliseconds(1));
        _ = Task.CompletedTask.Wait(1);
        using var cts = new CancellationTokenSource(1);
        cts.CancelAfter(1);
        using var timer = new Timer(static _ => { }, null, 1, 1);
        using var periodic = new PeriodicTimer(TimeSpan.FromMilliseconds(1));
        using var legacyTimer = new System.Timers.Timer(1);
    }

    public static Task<int> CallGenericTaskWaitAsync() => Task.FromResult(1).WaitAsync(TimeSpan.FromMilliseconds(1));

    public static void CallInjectedTimeProviderApis(TimeProvider timeProvider)
    {
        _ = Task.Delay(TimeSpan.FromMilliseconds(1), timeProvider);
        _ = Task.FromResult(1).WaitAsync(TimeSpan.FromMilliseconds(1), timeProvider);
        using var cts = new CancellationTokenSource(TimeSpan.FromMilliseconds(1), timeProvider);
        using var periodic = new PeriodicTimer(TimeSpan.FromMilliseconds(1), timeProvider);
    }

    public static void CallMethodWithServiceProviderParam() => AcceptServiceProvider(null);

    public static async Task<string> RunAsyncStateMachineAndClosureHiddenRefs(int seed)
    {
        await Task.Yield();
        Func<int, bool> closure = x => BitConverter.IsLittleEndian && x == seed;
        return closure(seed) ? TimeZoneInfo.Utc.Id : IlScannerFileScopedTarget.TouchOperatingSystem();
    }

    private static int GenericHelper<T>() => default(T) is null ? 1 : 0;

    private static void AcceptServiceProvider(IServiceProvider? provider) => _ = provider;
}

file static class IlScannerFileScopedTarget
{
    public static string TouchOperatingSystem() => OperatingSystem.IsWindows() ? "win" : "other";
}
