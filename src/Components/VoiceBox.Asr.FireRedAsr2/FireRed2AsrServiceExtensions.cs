using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.AsrService;

namespace VoiceBox.Asr.FireRedAsr2
{
    /// <summary>
    /// <see cref="FireRed2AsrService"/> 的注册扩展。同时把服务登记为
    /// <see cref="IStreamingAsrService"/> 与 <see cref="IAsrService"/>，共享同一单例实例。
    /// </summary>
    public static class FireRed2AsrServiceExtensions
    {
        public static AudioServiceManager AddFireRed2AsrService(
            this AudioServiceManager services,
            Action<FireRed2AsrOptions> configure,
            string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IStreamingAsrService, FireRed2AsrService>(serviceName).Configure(configure);
                services.AddService<IAsrService>(sc =>
                    sc.AddKeyedSingleton<IAsrService>(serviceName, (sp, _) => sp.GetRequiredKeyedService<IStreamingAsrService>(serviceName)));
            }
            else
            {
                services.AddService<IStreamingAsrService, FireRed2AsrService>().Configure(configure);
                services.AddService<IAsrService>(sc => sc.TryAddSingleton<IAsrService>(sp => sp.GetRequiredService<IStreamingAsrService>()));
            }
            return services;
        }

        public static IServiceCollection AddFireRed2AsrService(this IServiceCollection services, Action<FireRed2AsrOptions> configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);
            services.Configure(configure);
            services.TryAddSingleton<IStreamingAsrService, FireRed2AsrService>();
            services.TryAddSingleton<IAsrService>(sp => sp.GetRequiredService<IStreamingAsrService>());
            return services;
        }
    }
}
