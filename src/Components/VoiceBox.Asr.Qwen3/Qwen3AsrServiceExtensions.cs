using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.AsrService;

namespace VoiceBox.Asr.Qwen3
{
    public static class Qwen3AsrServiceExtensions
    {
        public static AudioServiceManager AddQwen3AsrService(
            this AudioServiceManager services,
            Action<Qwen3AsrOptions> configure,
            string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IStreamingAsrService, Qwen3AsrService>(serviceName).Configure(configure);
                services.AddService<IAsrService>(sc =>
                    sc.AddKeyedSingleton<IAsrService>(serviceName, (sp, _) => sp.GetRequiredKeyedService<IStreamingAsrService>(serviceName)));
            }
            else
            {
                services.AddService<IStreamingAsrService, Qwen3AsrService>().Configure(configure);
                services.AddService<IAsrService>(sc => sc.TryAddSingleton<IAsrService>(sp => sp.GetRequiredService<IStreamingAsrService>()));
            }
            return services;
        }

        public static IServiceCollection AddQwen3AsrService(this IServiceCollection services, Action<Qwen3AsrOptions> configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);
            services.Configure(configure);
            services.TryAddSingleton<IStreamingAsrService, Qwen3AsrService>();
            services.TryAddSingleton<IAsrService>(sp => sp.GetRequiredService<IStreamingAsrService>());
            return services;
        }
    }
}
