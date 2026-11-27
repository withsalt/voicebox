using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.ASRService;

namespace VoiceBox.ASR.FireRedASR2
{
    /// <summary>
    /// <see cref="FireRed2ASRService"/> 的注册扩展。同时把服务登记为
    /// <see cref="IStreamASRService"/> 与 <see cref="IASRService"/>，共享同一单例实例。
    /// </summary>
    public static class FireRed2ASRServiceExtension
    {
        public static AudioServiceManager AddFireRed2ASRService(
            this AudioServiceManager services,
            Action<FireRed2ASROptions> configure,
            string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IStreamASRService, FireRed2ASRService>(serviceName).Configure(configure);
                services.AddService<IASRService>(sc =>
                    sc.AddKeyedSingleton<IASRService>(serviceName, (sp, _) => sp.GetRequiredKeyedService<IStreamASRService>(serviceName)));
            }
            else
            {
                services.AddService<IStreamASRService, FireRed2ASRService>().Configure(configure);
                services.AddService<IASRService>(sc => sc.TryAddSingleton<IASRService>(sp => sp.GetRequiredService<IStreamASRService>()));
            }
            return services;
        }

        public static IServiceCollection AddFireRed2ASRService(this IServiceCollection services, Action<FireRed2ASROptions> configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);
            services.Configure(configure);
            services.TryAddSingleton<IStreamASRService, FireRed2ASRService>();
            services.TryAddSingleton<IASRService>(sp => sp.GetRequiredService<IStreamASRService>());
            return services;
        }
    }
}
