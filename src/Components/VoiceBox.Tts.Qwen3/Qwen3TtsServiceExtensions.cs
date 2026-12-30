using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.TtsService;

namespace VoiceBox.Tts.Qwen3
{
    public static class Qwen3TtsServiceExtensions
    {
        /// <summary>注册 Qwen3-TTS 服务 (同时注册 IStreamingTtsService 与 ITtsService)。</summary>
        public static AudioServiceManager AddQwen3TtsService(
            this AudioServiceManager services, Action<Qwen3TtsOptions> configure, string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IStreamingTtsService, Qwen3TtsService>(serviceName).Configure(configure);
                services.AddService<ITtsService>(sc =>
                    sc.AddKeyedSingleton<ITtsService>(serviceName, (sp, _) => sp.GetRequiredKeyedService<IStreamingTtsService>(serviceName)));
            }
            else
            {
                services.AddService<IStreamingTtsService, Qwen3TtsService>().Configure(configure);
                services.AddService<ITtsService>(sc => sc.TryAddSingleton<ITtsService>(sp => sp.GetRequiredService<IStreamingTtsService>()));
            }
            return services;
        }

        /// <summary>注册 Qwen3-TTS 服务到通用 DI 容器 (同时注册 IStreamingTtsService 与 ITtsService)。</summary>
        public static IServiceCollection AddQwen3TtsService(this IServiceCollection services, Action<Qwen3TtsOptions> configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            services.Configure(configure);
            services.TryAddSingleton<IStreamingTtsService, Qwen3TtsService>();
            services.TryAddSingleton<ITtsService>(sp => sp.GetRequiredService<IStreamingTtsService>());
            return services;
        }
    }
}
