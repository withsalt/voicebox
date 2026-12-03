using System.Reflection;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.SpeakerEnrollment;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class ArchitectureBoundaryTests
{
    private static readonly Assembly AssistantAssembly = typeof(VoiceAssistant).Assembly;
    private static readonly Assembly EnrollmentAssembly = typeof(SpeakerEnrollmentCoordinator).Assembly;

    [Fact]
    public void VoiceBoxAssistant_DoesNotReferenceForbiddenAssemblies()
    {
        string[] referenced = AssistantAssembly.GetReferencedAssemblies()
            .Select(static name => name.Name ?? string.Empty)
            .ToArray();

        Assert.DoesNotContain("VoiceBox.Assistant.Conversation", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("VoiceBox.Assistant.Conversation.Mcp", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("VoiceBox.APM.WebRtc", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("VoiceBox.Assistant.SpeakerEnrollment", referenced, StringComparer.OrdinalIgnoreCase);
    }

    [Fact]
    public void VoiceBoxAssistant_HasNoInternalsVisibleToForSpeakerEnrollment()
    {
        string[] ivtTargets = AssistantAssembly
            .GetCustomAttributes<InternalsVisibleToAttribute>()
            .Select(static attr => attr.AssemblyName)
            .ToArray();

        Assert.DoesNotContain("VoiceBox.Assistant.SpeakerEnrollment", ivtTargets, StringComparer.OrdinalIgnoreCase);

        string[] enrollmentRefs = EnrollmentAssembly.GetReferencedAssemblies()
            .Select(static name => name.Name ?? string.Empty)
            .ToArray();
        Assert.Contains("VoiceBox.Assistant", enrollmentRefs, StringComparer.OrdinalIgnoreCase);
    }

    [Fact]
    public void VoiceBoxAssistant_DoesNotDependOnIAudioServiceManager()
    {
        foreach (Type type in AssistantAssembly.GetTypes())
        {
            Assert.All(type.GetFields(AllDeclared), field => Assert.DoesNotContain("IAudioServiceManager", field.FieldType.FullName ?? string.Empty));
            Assert.All(type.GetConstructors(AllDeclared), ctor => Assert.All(ctor.GetParameters(), p => Assert.DoesNotContain("IAudioServiceManager", p.ParameterType.FullName ?? string.Empty)));
            Assert.All(type.GetMethods(AllDeclared), method =>
            {
                Assert.DoesNotContain("IAudioServiceManager", method.ReturnType.FullName ?? string.Empty);
                Assert.All(method.GetParameters(), p => Assert.DoesNotContain("IAudioServiceManager", p.ParameterType.FullName ?? string.Empty));
            });
        }
    }

    [Fact]
    public void VoiceBoxAssistant_UsesIServiceProviderOnlyInHosting()
    {
        Type serviceProviderType = typeof(IServiceProvider);
        foreach (Type type in AssistantAssembly.GetTypes())
        {
            if (type.Namespace is not null && type.Namespace.StartsWith("VoiceBox.Assistant.Hosting", StringComparison.Ordinal))
                continue;

            Assert.All(type.GetFields(AllDeclared), field => Assert.NotEqual(serviceProviderType, field.FieldType));
            Assert.All(type.GetConstructors(AllDeclared), ctor => Assert.All(ctor.GetParameters(), p => Assert.NotEqual(serviceProviderType, p.ParameterType)));
            Assert.All(type.GetMethods(AllDeclared), method =>
            {
                Assert.NotEqual(serviceProviderType, method.ReturnType);
                Assert.All(method.GetParameters(), p => Assert.NotEqual(serviceProviderType, p.ParameterType));
            });
        }
    }

    private const BindingFlags AllDeclared = BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
}
