using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.TtsService;

namespace VoiceBox.Tts.VoxCPM
{
    public static class VoxCPMTtsServiceExtensions
    {
        /// <summary>注册 VoxCPM TTS 服务 (同时注册 IStreamingTtsService 与 ITtsService)。</summary>
        public static AudioServiceManager AddVoxCPMTtsService(
            this AudioServiceManager services, Action<VoxCPMTtsOptions> configure, string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IStreamingTtsService, VoxCPMTtsService>(serviceName).Configure(configure);
                services.AddService<ITtsService>(sc =>
                    sc.AddKeyedSingleton<ITtsService>(serviceName, (sp, _) => sp.GetRequiredKeyedService<IStreamingTtsService>(serviceName)));
            }
            else
            {
                services.AddService<IStreamingTtsService, VoxCPMTtsService>().Configure(configure);
                services.AddService<ITtsService>(sc => sc.TryAddSingleton<ITtsService>(sp => sp.GetRequiredService<IStreamingTtsService>()));
            }
            return services;
        }

        /// <summary>注册 VoxCPM TTS 服务到通用 DI 容器 (同时注册 IStreamingTtsService 与 ITtsService)。</summary>
        public static IServiceCollection AddVoxCPMTtsService(this IServiceCollection services, Action<VoxCPMTtsOptions> configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            services.Configure(configure);
            services.TryAddSingleton<IStreamingTtsService, VoxCPMTtsService>();
            services.TryAddSingleton<ITtsService>(sp => sp.GetRequiredService<IStreamingTtsService>());
            return services;
        }
    }
}
