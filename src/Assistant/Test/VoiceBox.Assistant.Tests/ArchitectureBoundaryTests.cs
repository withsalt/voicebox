using System.Reflection;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class ArchitectureBoundaryTests
{
    private static readonly Assembly AssistantAssembly = typeof(VoiceAssistant).Assembly;

    [Fact]
    public void VoiceBoxAssistant_DoesNotReferenceForbiddenAssemblies()
    {
        string[] referenced = AssistantAssembly.GetReferencedAssemblies()
            .Select(static name => name.Name ?? string.Empty)
            .ToArray();

        Assert.DoesNotContain("VoiceBox.Assistant.Conversation", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("VoiceBox.Assistant.Conversation.Mcp", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("VoiceBox.Apm.WebRtc", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("VoiceBox.Assistant.SpeakerEnrollment", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("Microsoft.Extensions.Hosting.Abstractions", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("Microsoft.Extensions.Options", referenced, StringComparer.OrdinalIgnoreCase);
    }

    [Fact]
    public void VoiceBoxAssistant_DoesNotDependOnIAudioServiceManager()
    {
        foreach (Type type in AssistantAssembly.GetTypes())
        {
            Assert.All(type.GetFields(AllDeclared), field => Assert.DoesNotContain("IAudioServiceManager", field.FieldType.FullName ?? string.Empty));
            Assert.All(
                type.GetConstructors(AllDeclared),
                ctor => Assert.All(ctor.GetParameters(), p => Assert.DoesNotContain("IAudioServiceManager", p.ParameterType.FullName ?? string.Empty)));
            Assert.All(type.GetMethods(AllDeclared), method =>
            {
                Assert.DoesNotContain("IAudioServiceManager", method.ReturnType.FullName ?? string.Empty);
                Assert.All(method.GetParameters(), p => Assert.DoesNotContain("IAudioServiceManager", p.ParameterType.FullName ?? string.Empty));
            });
        }
    }

    [Fact]
    public void VoiceBoxAssistant_NeverUsesIServiceProvider()
    {
        Type serviceProviderType = typeof(IServiceProvider);
        foreach (Type type in AssistantAssembly.GetTypes())
        {
            Assert.All(type.GetFields(AllDeclared), field => Assert.NotEqual(serviceProviderType, field.FieldType));
            Assert.All(type.GetConstructors(AllDeclared), ctor => Assert.All(ctor.GetParameters(), p => Assert.NotEqual(serviceProviderType, p.ParameterType)));
            Assert.All(type.GetMethods(AllDeclared), method =>
            {
                Assert.NotEqual(serviceProviderType, method.ReturnType);
                Assert.All(method.GetParameters(), p => Assert.NotEqual(serviceProviderType, p.ParameterType));
            });
        }
    }

    [Fact]
    public void VoiceBoxAssistant_ModulesAndRuntime_NeverDependOnComposition()
    {
        AssertNamespaceDoesNotDependOn("VoiceBox.Assistant.Modules", ["VoiceBox.Assistant.Composition"]);
        AssertNamespaceDoesNotDependOn("VoiceBox.Assistant.Runtime", ["VoiceBox.Assistant.Composition"]);
    }

    [Fact]
    public void VoiceBoxAssistant_PureAlgorithms_DoNotDependOnRuntimeOrComposition()
    {
        string[] forbidden = ["VoiceBox.Assistant.Runtime", "VoiceBox.Assistant.Composition"];
        AssertNamespaceDoesNotDependOn("VoiceBox.Assistant.Modules.BargeIn.RenderAware", forbidden);
        AssertNamespaceDoesNotDependOn("VoiceBox.Assistant.Modules.Speaker", forbidden);
    }

    [Fact]
    public void VoiceBoxAssistant_NeverExportsInternalLayerTypes()
    {
        string[] leaked = AssistantAssembly.GetExportedTypes()
            .Select(static t => t.FullName ?? string.Empty)
            .Where(static n =>
                n.Contains(".Modules.", StringComparison.Ordinal)
                || n.Contains(".Runtime.", StringComparison.Ordinal)
                || n.Contains(".Kernel.", StringComparison.Ordinal)
                || n.Contains(".Realtime.", StringComparison.Ordinal)
                || n.Contains(".Diagnostics.", StringComparison.Ordinal)
                || n.StartsWith("VoiceBox.Assistant.Configuration.", StringComparison.Ordinal))
            .ToArray();

        Assert.Empty(leaked);
    }

    [Fact]
    public void VoiceBoxAssistant_HasSingleTopLevelConfigurationNamespace()
    {
        string[] stray = AssistantAssembly.GetTypes()
            .Where(static t => t.Namespace is not null
                && (t.Namespace.Equals("VoiceBox.Assistant.Configuration", StringComparison.Ordinal)
                    || t.Namespace.StartsWith("VoiceBox.Assistant.Configuration.", StringComparison.Ordinal)))
            .Select(static t => t.FullName ?? string.Empty)
            .ToArray();

        Assert.Empty(stray);
        AssertNamespaceDoesNotDependOn(
            "VoiceBox.Assistant.Api.Configuration",
            ["VoiceBox.Assistant.Composition", "VoiceBox.Assistant.Modules", "VoiceBox.Assistant.Runtime", "VoiceBox.Assistant.Diagnostics"]);
    }

    private static void AssertNamespaceDoesNotDependOn(string sourcePrefix, string[] forbiddenPrefixes)
    {
        Type[] scopedTypes = AssistantAssembly.GetTypes()
            .Where(type => type.Namespace is not null && type.Namespace.StartsWith(sourcePrefix, StringComparison.Ordinal))
            .ToArray();
        Assert.NotEmpty(scopedTypes);

        foreach (Type type in scopedTypes)
        {
            AssertTypeNotInNamespaces(type.BaseType, forbiddenPrefixes);
            foreach (Type iface in type.GetInterfaces())
                AssertTypeNotInNamespaces(iface, forbiddenPrefixes);
            foreach (FieldInfo field in type.GetFields(AllDeclared))
                AssertTypeNotInNamespaces(field.FieldType, forbiddenPrefixes);
            foreach (PropertyInfo property in type.GetProperties(AllDeclared))
                AssertTypeNotInNamespaces(property.PropertyType, forbiddenPrefixes);
            foreach (ConstructorInfo ctor in type.GetConstructors(AllDeclared))
            {
                foreach (ParameterInfo parameter in ctor.GetParameters())
                    AssertTypeNotInNamespaces(parameter.ParameterType, forbiddenPrefixes);
            }
            foreach (MethodInfo method in type.GetMethods(AllDeclared))
            {
                AssertTypeNotInNamespaces(method.ReturnType, forbiddenPrefixes);
                foreach (ParameterInfo parameter in method.GetParameters())
                    AssertTypeNotInNamespaces(parameter.ParameterType, forbiddenPrefixes);
            }
        }
    }

    private static void AssertTypeNotInNamespaces(Type? candidate, string[] forbiddenPrefixes)
    {
        if (candidate is null)
            return;

        string fullName = candidate.FullName ?? string.Empty;
        foreach (string prefix in forbiddenPrefixes)
            Assert.DoesNotContain(prefix, fullName, StringComparison.Ordinal);

        if (candidate.IsGenericType)
        {
            foreach (Type genericArgument in candidate.GetGenericArguments())
                AssertTypeNotInNamespaces(genericArgument, forbiddenPrefixes);
        }
    }

    private const BindingFlags AllDeclared =
        BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;
}
