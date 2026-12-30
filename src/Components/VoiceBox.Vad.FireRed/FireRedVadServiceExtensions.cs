using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using System;
using System.Collections.Generic;
using System.Text;
using VoiceBox.Core;
using VoiceBox.Core.Services.VadService;
using VoiceBox.Vad.FireRed.Models;

namespace VoiceBox.Vad.FireRed
{
    public static class FireRedVadServiceExtensions
    {
        public static AudioServiceManager AddFireRedVadService(this AudioServiceManager services, Action<FireRedVadOptions> configure, string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IVoiceActivityDetectionService, FireRedVadService>(serviceName).Configure(configure);

            }
            else
            {
                services.AddService<IVoiceActivityDetectionService, FireRedVadService>().Configure(configure);

            }
            return services;
        }

        public static IServiceCollection AddFireRedVadService(this IServiceCollection services, Action<FireRedVadOptions> configure)
        {
            services.Configure(configure);
            services.TryAddSingleton<IVoiceActivityDetectionService, FireRedVadService>();
            return services;
        }
    }
}
