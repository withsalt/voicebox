using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.ASRService;

namespace VoiceBox.ASR.DoubaoOnline
{
    /// <summary>
    /// <see cref="DoubaoOnlineAsrService"/> 的注册扩展。既支持 VoiceBox 的
    /// <see cref="AudioServiceManager"/>，也支持标准 <see cref="IServiceCollection"/>。
    /// 同时把服务登记为 <see cref="IStreamingAsrService"/> 与 <see cref="IAsrService"/>。
    /// </summary>
    public static class DoubaoOnlineAsrServiceExtensions
    {
        public static AudioServiceManager AddDoubaoOnlineAsrService(
            this AudioServiceManager services,
            Action<DoubaoOnlineAsrOptions> configure,
            string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IStreamingAsrService, DoubaoOnlineAsrService>(serviceName).Configure(configure);
                services.AddService<IAsrService>(sc =>
                    sc.AddKeyedSingleton<IAsrService>(serviceName, (sp, _) => sp.GetRequiredKeyedService<IStreamingAsrService>(serviceName)));
            }
            else
            {
                services.AddService<IStreamingAsrService, DoubaoOnlineAsrService>().Configure(configure);
                services.AddService<IAsrService>(sc => sc.TryAddSingleton<IAsrService>(sp => sp.GetRequiredService<IStreamingAsrService>()));
            }
            return services;
        }

        public static IServiceCollection AddDoubaoOnlineAsrService(
            this IServiceCollection services,
            Action<DoubaoOnlineAsrOptions> configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);
            services.Configure(configure);
            services.TryAddSingleton<IStreamingAsrService, DoubaoOnlineAsrService>();
            services.TryAddSingleton<IAsrService>(sp => sp.GetRequiredService<IStreamingAsrService>());
            return services;
        }
    }
}
