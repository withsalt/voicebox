using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.AsrService;

namespace VoiceBox.Asr.Confucius4;

public static class Confucius4AsrServiceExtensions
{
    public static IServiceCollection AddConfucius4AsrService(this IServiceCollection services, Action<Confucius4AsrOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(configure);
        services.Configure(configure);
        services.TryAddSingleton<Confucius4AsrService>();
        services.TryAddSingleton<IStreamingAsrService>(sp => sp.GetRequiredService<Confucius4AsrService>());
        services.TryAddSingleton<IAsrService>(sp => sp.GetRequiredService<Confucius4AsrService>());
        return services;
    }

    public static AudioServiceManager AddConfucius4AsrService(this AudioServiceManager services,
        Action<Confucius4AsrOptions> configure, string? serviceName = "")
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(configure);
        if (string.IsNullOrEmpty(serviceName))
        {
            services.AddService<IStreamingAsrService, Confucius4AsrService>().Configure(configure);
            services.AddService<IAsrService>(s => s.TryAddSingleton<IAsrService>(sp => sp.GetRequiredService<IStreamingAsrService>()));
        }
        else
        {
            services.AddService<IStreamingAsrService, Confucius4AsrService>(serviceName).Configure(configure);
            services.AddService<IAsrService>(s => s.AddKeyedSingleton<IAsrService>(serviceName,
                (sp, _) => sp.GetRequiredKeyedService<IStreamingAsrService>(serviceName)));
        }
        return services;
    }
}
