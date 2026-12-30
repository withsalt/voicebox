using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.SpeakerService;
using VoiceBox.Speaker.Streaming.Models;

namespace VoiceBox.Speaker.Streaming;

/// <summary>DI and <see cref="AudioServiceManager"/> registration extensions for <see cref="StreamingSpeakerService"/>.</summary>
public static class StreamingSpeakerServiceExtensions
{
    public static AudioServiceManager AddStreamingSpeakerService(
        this AudioServiceManager services,
        Action<StreamingSpeakerOptions>? configure = null,
        string? serviceName = "")
    {
        ArgumentNullException.ThrowIfNull(services);
        services.AddService<ISpeakerService, StreamingSpeakerService>(serviceName ?? string.Empty).Configure(configure ?? (static _ => { }));
        return services;
    }

    public static IServiceCollection AddStreamingSpeakerService(this IServiceCollection services, Action<StreamingSpeakerOptions>? configure = null)
    {
        ArgumentNullException.ThrowIfNull(services);
        services.Configure(configure ?? (static _ => { }));
        services.TryAddSingleton<StreamingSpeakerService>();
        services.TryAddSingleton<ISpeakerService>(static sp => sp.GetRequiredService<StreamingSpeakerService>());
        services.TryAddSingleton<IStreamingSpeakerService>(static sp => sp.GetRequiredService<StreamingSpeakerService>());
        return services;
    }
}
