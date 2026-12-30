using Microsoft.Extensions.DependencyInjection;
using Microsoft.Extensions.DependencyInjection.Extensions;
using System;
using System.Collections.Generic;
using System.Text;
using VoiceBox.Core;
using VoiceBox.Core.Services.VadService;
using VoiceBox.VAD.Silero.Models;

namespace VoiceBox.VAD.Silero
{
    public static class SileroVadServiceExtensions
    {
        public static AudioServiceManager AddSileroVadService(this AudioServiceManager services, Action<SileroVadOptions> configure, string? serviceName = "")
        {
            ArgumentNullException.ThrowIfNull(services);
            ArgumentNullException.ThrowIfNull(configure);

            if (!string.IsNullOrWhiteSpace(serviceName))
            {
                services.AddService<IVoiceActivityDetectionService, SileroVadService>(serviceName).Configure(configure);
            }
            else
            {
                services.AddService<IVoiceActivityDetectionService, SileroVadService>().Configure(configure);
            }
            return services;
        }

        public static IServiceCollection AddSileroVadService(this IServiceCollection services, Action<SileroVadOptions> configure)
        {
            services.Configure(configure);
            services.TryAddSingleton<IVoiceActivityDetectionService, SileroVadService>();
            return services;
        }
    }
}
