using System.Diagnostics;
using System.Diagnostics.Metrics;
using Microsoft.Extensions.Hosting;
using Microsoft.Extensions.Logging;
using VoiceBox.Assistant.Api.Events;
using VoiceBox.Assistant.Hosting.Diagnostics;
using VoiceBox.Assistant.Hosting.Telemetry;

namespace VoiceBox.Assistant.Hosting.Lifecycle;

internal sealed class VoiceAssistantHostedLifecycle : IHostedService
{
    private readonly VoiceAssistant _assistant;
    private readonly VoiceAssistantRuntimeInfo _runtimeInfo;
    private readonly ILogger<VoiceAssistantHostedLifecycle> _logger;
    private VoiceAssistantRuntimeTelemetryObserver? _runtimeTelemetry;

    public VoiceAssistantHostedLifecycle(VoiceAssistant assistant, VoiceAssistantRuntimeInfo runtimeInfo, ILogger<VoiceAssistantHostedLifecycle> logger)
    {
        _assistant = assistant ?? throw new ArgumentNullException(nameof(assistant));
        _runtimeInfo = runtimeInfo ?? throw new ArgumentNullException(nameof(runtimeInfo));
        _logger = logger ?? throw new ArgumentNullException(nameof(logger));
    }

    public async Task StartAsync(CancellationToken cancellationToken)
    {
        using Activity? activity = VoiceAssistantHostingTelemetry.ActivitySource.StartActivity("voicebox.assistant.start", ActivityKind.Internal);
        _runtimeTelemetry = new VoiceAssistantRuntimeTelemetryObserver(_assistant);
        _runtimeInfo.SetLifecycleState("Starting");
        try
        {
            await _assistant.StartAsync(cancellationToken).ConfigureAwait(false);
            _runtimeInfo.SetLifecycleState("Running");
            VoiceAssistantHostingTelemetry.Started.Add(1);
            _logger.LogInformation(VoiceAssistantHostingEventIds.Started, "VoiceBox Assistant started.");
        }
        catch (Exception exception)
        {
            _runtimeInfo.SetLifecycleState("Faulted");
            VoiceAssistantHostingTelemetry.Faulted.Add(1);
            activity?.SetStatus(ActivityStatusCode.Error, exception.GetType().Name);
            _logger.LogError(VoiceAssistantHostingEventIds.StartFailed, exception, "VoiceBox Assistant failed during hosted startup.");
            DisposeRuntimeTelemetry();
            throw;
        }
    }

    public async Task StopAsync(CancellationToken cancellationToken)
    {
        using Activity? activity = VoiceAssistantHostingTelemetry.ActivitySource.StartActivity("voicebox.assistant.stop", ActivityKind.Internal);
        _runtimeInfo.SetLifecycleState("Stopping");
        try
        {
            await _assistant.StopAsync().ConfigureAwait(false);
            _runtimeInfo.SetLifecycleState("Stopped");
            VoiceAssistantHostingTelemetry.Stopped.Add(1);
            _logger.LogInformation(VoiceAssistantHostingEventIds.Stopped, "VoiceBox Assistant stopped.");
        }
        catch (Exception exception)
        {
            _runtimeInfo.SetLifecycleState("Faulted");
            VoiceAssistantHostingTelemetry.Faulted.Add(1);
            activity?.SetStatus(ActivityStatusCode.Error, exception.GetType().Name);
            _logger.LogError(VoiceAssistantHostingEventIds.StopFailed, exception, "VoiceBox Assistant failed during hosted shutdown.");
            throw;
        }
        finally
        {
            DisposeRuntimeTelemetry();
        }
    }

    private void DisposeRuntimeTelemetry()
    {
        VoiceAssistantRuntimeTelemetryObserver? observer = Interlocked.Exchange(ref _runtimeTelemetry, null);
        observer?.Dispose();
    }
}
