using System;
using System.Collections.Generic;
using System.Text;

namespace VoiceBox.Core.Services.AsrService.Models
{
    public enum LifecycleState
    {
        Created,
        Starting,
        Active,
        Finishing,
        Cancelling,
        Released,
        Faulted,
    }
}
