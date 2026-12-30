using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.TtsService;

namespace VoiceBox.Tts.DoubaoOnline
{
    /// <summary>
    /// <see cref="DoubaoOnlineTtsService"/> 的注册扩展。既支持 VoiceBox 的
    /// <see cref="AudioServiceManager"/>，也支持标准 <see cref="IServiceCollection"/>。
    /// 同时把服务登记为 <see cref="IStreamingTtsService"/> 与 <see cref="ITtsService"/>。
    /// </summary>
    public static class DoubaoOnlineTtsServiceExtensions
    {
        public static AudioServiceManager AddDoubaoOnlineTtsService(
            this AudioServiceManager services,
            Action<DoubaoOnlineTtsOptions> configure,
            string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IStreamingTtsService, DoubaoOnlineTtsService>(serviceName).Configure(configure);
                services.AddService<ITtsService>(sc =>
                    sc.AddKeyedSingleton<ITtsService>(serviceName, (sp, _) => sp.GetRequiredKeyedService<IStreamingTtsService>(serviceName)));
            }
            else
            {
                services.AddService<IStreamingTtsService, DoubaoOnlineTtsService>().Configure(configure);
                services.AddService<ITtsService>(sc => sc.TryAddSingleton<ITtsService>(sp => sp.GetRequiredService<IStreamingTtsService>()));
            }
            return services;
        }

        public static IServiceCollection AddDoubaoOnlineTtsService(
            this IServiceCollection services,
            Action<DoubaoOnlineTtsOptions> configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);
            services.Configure(configure);
            services.TryAddSingleton<IStreamingTtsService, DoubaoOnlineTtsService>();
            services.TryAddSingleton<ITtsService>(sp => sp.GetRequiredService<IStreamingTtsService>());
            return services;
        }
    }
}
