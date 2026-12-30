using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.TtsService;

namespace VoiceBox.Tts.Hojo;

public static class HojoTtsServiceExtensions
{
    public static AudioServiceManager AddHojoTtsService(this AudioServiceManager services, Action<HojoTtsOptions> configure, string? serviceName = null)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(configure);
        if (string.IsNullOrWhiteSpace(serviceName))
        {
            services.AddService<IStreamingTtsService, HojoTtsService>().Configure(configure);
            services.AddService<ITtsService>(sc => sc.TryAddSingleton<ITtsService>(sp => sp.GetRequiredService<IStreamingTtsService>()));
        }
        else
        {
            services.AddService<IStreamingTtsService, HojoTtsService>(serviceName).Configure(configure);
            services.AddService<ITtsService>(sc => sc.AddKeyedSingleton<ITtsService>(serviceName, (sp, _) => sp.GetRequiredKeyedService<IStreamingTtsService>(serviceName)));
        }
        return services;
    }

    public static IServiceCollection AddHojoTtsService(this IServiceCollection services, Action<HojoTtsOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(configure);
        services.Configure(configure);
        services.TryAddSingleton<HojoTtsService>();
        services.TryAddSingleton<IStreamingTtsService>(sp => sp.GetRequiredService<HojoTtsService>());
        services.TryAddSingleton<ITtsService>(sp => sp.GetRequiredService<HojoTtsService>());
        return services;
    }
}
