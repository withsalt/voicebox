using System;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using VoiceBox.Core;
using VoiceBox.Core.Services.LLMService;

namespace VoiceBox.LLM.OpenAI
{
    public static class OpenAILlmServiceExtensions
    {
        /// <summary>
        /// 将 <see cref="OpenAILlmService"/> 注册到 <see cref="IServiceCollection"/>。
        /// 同时注册 <see cref="ILlmService"/> 与 <see cref="IStreamingLlmService"/>, 二者共享同一实例。
        /// </summary>
        public static IServiceCollection AddOpenAILlmService(this IServiceCollection services, Action<OpenAILlmOptions> configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            services.AddOptions<OpenAILlmOptions>()
                .Configure(configure)
                .Validate(o => o.Endpoint is not null, "OpenAILlmOptions.Endpoint cannot be null.")
                .Validate(o => !string.IsNullOrWhiteSpace(o.Model), "OpenAILlmOptions.Model cannot be null or empty.")
                .Validate(o => o.MaxConcurrentRequests >= 1, "OpenAILlmOptions.MaxConcurrentRequests must be >= 1.")
                .Validate(o => o.StreamChannelCapacity >= 0, "OpenAILlmOptions.StreamChannelCapacity must be >= 0.")
                .Validate(o => o.HttpTimeout > TimeSpan.Zero, "OpenAILlmOptions.HttpTimeout must be > 0.");

            services.TryAddSingleton<OpenAILlmService>();
            services.TryAddSingleton<IStreamingLlmService>(sp => sp.GetRequiredService<OpenAILlmService>());
            services.TryAddSingleton<ILlmService>(sp => sp.GetRequiredService<OpenAILlmService>());
            return services;
        }

        /// <summary>
        /// 注册到 <see cref="AudioServiceManager"/>, 与其他 VoiceBox 服务保持调用风格一致。
        /// </summary>
        public static AudioServiceManager AddOpenAILlmService(this AudioServiceManager manager, Action<OpenAILlmOptions> configure, string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(manager);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                manager.AddService<IStreamingLlmService, OpenAILlmService>(serviceName).Configure(configure);
                manager.AddService<ILlmService, OpenAILlmService>(serviceName).Configure(configure);
            }
            else
            {
                manager.AddService<IStreamingLlmService, OpenAILlmService>().Configure(configure);
                manager.AddService<ILlmService, OpenAILlmService>().Configure(configure);
            }
            return manager;
        }
    }
}
