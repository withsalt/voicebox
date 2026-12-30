using System;
using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using Microsoft.Extensions.Options;
using VoiceBox.Core;
using VoiceBox.Core.Services.LLMService;

namespace VoiceBox.LLM.LLamaSharp
{
    public static class LLamaSharpLlmServiceExtensions
    {
        /// <summary>
        /// 注册一个自定义模型兼容适配器。适配器会优先于内置自适应模板参与匹配；
        /// 适合应用级复用。单个服务的特例也可放进
        /// <see cref="LLamaSharpLlmOptions.AdditionalModelProfiles"/>。
        /// </summary>
        public static IServiceCollection AddLLamaSharpModelProfile<TProfile>(this IServiceCollection services)
            where TProfile : class, ILlamaModelProfile
        {
            ArgumentNullException.ThrowIfNull(services);
            services.TryAddEnumerable(ServiceDescriptor.Singleton<ILlamaModelProfile, TProfile>());
            return services;
        }

        /// <summary>
        /// 将 <see cref="LLamaSharpLlmService"/> 注册到 <see cref="IServiceCollection"/>。
        /// 注册 <see cref="ILlmService"/>, <see cref="IStreamingLlmService"/> 和
        /// <see cref="IToolCallingLlmService"/>, 全部共享同一实例。
        /// </summary>
        public static IServiceCollection AddLLamaSharpLlmService(this IServiceCollection services, Action<LLamaSharpLlmOptions> configure)
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            // 不变式校验集中在 LLamaSharpLlmOptionsValidator (与直接构造服务共用同一套规则);
            // 文件存在性单独在此校验, 以便启动即失败并给出清晰信息。
            services.TryAddEnumerable(ServiceDescriptor.Singleton<IValidateOptions<LLamaSharpLlmOptions>, LLamaSharpLlmOptionsValidator>());
            services.AddOptions<LLamaSharpLlmOptions>()
                .Configure(configure)
                .Validate(o => System.IO.File.Exists(o.ModelPath), "LLamaSharpLlmOptions.ModelPath does not exist.")
                .ValidateOnStart();

            services.TryAddSingleton<LLamaSharpLlmService>();
            services.TryAddSingleton<IStreamingLlmService>(sp => sp.GetRequiredService<LLamaSharpLlmService>());
            services.TryAddSingleton<ILlmService>(sp => sp.GetRequiredService<LLamaSharpLlmService>());
            services.TryAddSingleton<IToolCallingLlmService>(sp => sp.GetRequiredService<LLamaSharpLlmService>());
            return services;
        }

        /// <summary>
        /// Registers the service with <see cref="AudioServiceManager"/>.
        /// </summary>
        public static AudioServiceManager AddLLamaSharpLlmService(this AudioServiceManager manager, Action<LLamaSharpLlmOptions> configure, string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(manager);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                manager.AddService<IStreamingLlmService, LLamaSharpLlmService>(serviceName).Configure(configure);
                manager.AddService<ILlmService, LLamaSharpLlmService>(serviceName).Configure(configure);
            }
            else
            {
                manager.AddService<IStreamingLlmService, LLamaSharpLlmService>().Configure(configure);
                manager.AddService<ILlmService, LLamaSharpLlmService>().Configure(configure);
            }
            return manager;
        }
    }
}
