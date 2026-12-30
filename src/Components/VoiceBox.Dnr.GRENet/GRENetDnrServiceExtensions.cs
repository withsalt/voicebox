using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.DnrService;
using VoiceBox.Dnr.GRENet.Models;

namespace VoiceBox.Dnr.GRENet;

/// <summary>Dependency injection extensions for GRE-Net DNR.</summary>
public static class GRENetDnrServiceExtensions
{
    /// <summary>Registers a GRE-Net service with the audio service manager.</summary>
    public static AudioServiceManager AddGRENetDnrService(
        this AudioServiceManager services,
        Action<GRENetOptions> configure,
        string? serviceName = "")
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(configure);

        if (!string.IsNullOrWhiteSpace(serviceName))
        {
            services.AddService<IDigitalNoiseReductionService, GRENetDnrService>(serviceName).Configure(configure);
        }
        else
        {
            services.AddService<IDigitalNoiseReductionService, GRENetDnrService>().Configure(configure);
        }

        return services;
    }

    /// <summary>Registers GRE-Net as the default singleton DNR service.</summary>
    public static IServiceCollection AddGRENetDnrService(this IServiceCollection services, Action<GRENetOptions> configure)
    {
        ArgumentNullException.ThrowIfNull(services);
        ArgumentNullException.ThrowIfNull(configure);

        services.Configure(configure);
        services.TryAddSingleton<IDigitalNoiseReductionService, GRENetDnrService>();
        return services;
    }
}
