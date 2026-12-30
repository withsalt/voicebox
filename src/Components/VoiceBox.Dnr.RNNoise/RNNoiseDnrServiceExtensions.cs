using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using System;
using System.Collections.Generic;
using System.Text;
using VoiceBox.Core;
using VoiceBox.Core.Services.DnrService;

namespace VoiceBox.Dnr.RNNoise
{
    public static class RNNoiseDnrServiceExtensions
    {
        public static AudioServiceManager AddRNNoiseDnrService(this AudioServiceManager services, Action<RNNoiseOptions> configure, string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IDigitalNoiseReductionService, RNNoiseDnrService>(serviceName).Configure(configure);
            }
            else
            {
                services.AddService<IDigitalNoiseReductionService, RNNoiseDnrService>().Configure(configure);
            }
            return services;
        }

        public static IServiceCollection AddRNNoiseDnrService(this IServiceCollection services, Action<RNNoiseOptions> configure)
        {
            services.Configure(configure);
            services.TryAddSingleton<IDigitalNoiseReductionService, RNNoiseDnrService>();
            return services;
        }
    }
}
