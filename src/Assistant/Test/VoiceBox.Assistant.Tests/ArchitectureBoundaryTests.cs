using System.Diagnostics;
using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Api.State;
using VoiceBox.Assistant.Tests.Fakes;
using Xunit;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// Day-1 全程序集 IL 级架构红线守卫（Fail-Closed）。
/// 完整解码全部方法体 IL 指令、局部变量、异常子句、泛型参数约束、方法实参与自定义特性参数，
/// 配合全图三色 DFS 环检测与完备裸时钟拦截，确保零绕过漏洞。
/// </summary>
public sealed class ArchitectureBoundaryTests
{
    private static readonly Assembly AssistantAssembly = typeof(AssistantState).Assembly;
    private static readonly OpCode[] SingleByteOpCodes = BuildOpCodeTable(isTwoByte: false);
    private static readonly OpCode[] MultiByteOpCodes = BuildOpCodeTable(isTwoByte: true);

    private const BindingFlags AllDeclared =
        BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.Instance | BindingFlags.Static | BindingFlags.DeclaredOnly;

    [Fact]
    public void IlScannerSelfCheck_DetectsHiddenBodyLocalsGenericsConstraintsAttributesAndParamRefs()
    {
        // Arrange & Act
        var decodeErrors = new List<string>();
        var refs = new HashSet<Type>();
        foreach (Type t in typeof(IlScannerSelfCheckTarget<>).Assembly.GetTypes())
        {
            if (t == typeof(IlScannerSelfCheckTarget<>)
                || t.DeclaringType == typeof(IlScannerSelfCheckTarget<>)
                || (t.Namespace == typeof(IlScannerSelfCheckTarget<>).Namespace && t.Name.EndsWith("__IlScannerFileScopedTarget", StringComparison.Ordinal)))
            {
                Assert.False(IsCompilerGeneratedRootType(t));
                refs.UnionWith(CollectReferencedTypes(t, decodeErrors));
            }
        }

        // Assert: Zero decode failures and every hidden reference category (incl. async state machine, closure, and file-scoped type) is captured.
        Assert.Empty(decodeErrors);
        Assert.Contains(typeof(Guid), refs);
        Assert.Contains(typeof(Uri), refs);
        Assert.Contains(typeof(decimal), refs);
        Assert.Contains(typeof(IFormattable), refs);
        Assert.Contains(typeof(FormatException), refs);
        Assert.Contains(typeof(Version), refs);
        Assert.Contains(typeof(IServiceProvider), refs);
        Assert.Contains(typeof(TimeZoneInfo), refs);
        Assert.Contains(typeof(BitConverter), refs);
        Assert.Contains(typeof(OperatingSystem), refs);
    }

    [Fact]
    public void IlScannerSelfCheck_DetectsAllAmbientClockAndDelayViolations()
    {
        // Arrange & Act
        var decodeErrors = new List<string>();
        MethodInfo ambientMethod = typeof(IlScannerSelfCheckTarget<>).GetMethod(nameof(IlScannerSelfCheckTarget<int>.CallAmbientClockApis))!;
        MethodInfo genericWaitAsyncMethod = typeof(IlScannerSelfCheckTarget<>).GetMethod(nameof(IlScannerSelfCheckTarget<int>.CallGenericTaskWaitAsync))!;
        MethodInfo injectedMethod = typeof(IlScannerSelfCheckTarget<>).GetMethod(nameof(IlScannerSelfCheckTarget<int>.CallInjectedTimeProviderApis))!;

        List<string> clockViolations = FindAmbientClockViolations(typeof(IlScannerSelfCheckTarget<>), ambientMethod, decodeErrors);
        List<string> genericWaitAsyncViolations = FindAmbientClockViolations(typeof(IlScannerSelfCheckTarget<>), genericWaitAsyncMethod, decodeErrors);
        List<string> injectedViolations = FindAmbientClockViolations(typeof(IlScannerSelfCheckTarget<>), injectedMethod, decodeErrors);

        // Assert
        Assert.Empty(decodeErrors);
        Assert.Contains(clockViolations, static v => v.Contains("TimeProvider.get_System", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("Stopwatch.GetTimestamp", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("Stopwatch..ctor", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("Stopwatch.StartNew", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("Environment.get_TickCount64", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("DateTime.get_UtcNow", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("DateTimeOffset.get_UtcNow", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("Thread.Sleep", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("Task.Delay(without TimeProvider)", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("Task.WaitAsync(without TimeProvider)", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("Task.Wait(without TimeProvider)", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("CancellationTokenSource..ctor(without TimeProvider)", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("CancellationTokenSource.CancelAfter(without TimeProvider)", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("System.Threading.Timer..ctor(without TimeProvider)", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("System.Threading.PeriodicTimer..ctor(without TimeProvider)", StringComparison.Ordinal));
        Assert.Contains(clockViolations, static v => v.Contains("System.Timers.Timer..ctor(without TimeProvider)", StringComparison.Ordinal));

        // Task<TResult>.WaitAsync must be detected independently of non-generic Task.WaitAsync.
        Assert.Contains(genericWaitAsyncViolations, static v => v.Contains("Task.WaitAsync(without TimeProvider)", StringComparison.Ordinal));

        // Injected TimeProvider overloads must be allowed with zero false positives.
        Assert.Empty(injectedViolations);
    }

    [Fact]
    public void GraphCycleDetectorSelfCheck_DetectsThreeNodeCyclesAndAcceptsDag()
    {
        // Arrange: A -> B -> C -> A (3-node cycle without any 2-node reciprocal edge).
        var cyclic = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal)
        {
            ["Runtime.AudioPipeline"] = ["Runtime.Control"],
            ["Runtime.Control"] = ["Runtime.Users"],
            ["Runtime.Users"] = ["Runtime.AudioPipeline"],
        };
        var acyclic = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal)
        {
            ["Composition"] = ["Runtime.Control", "CoreDomain"],
            ["Runtime.Control"] = ["CoreDomain", "Api"],
            ["CoreDomain"] = ["Api"],
        };

        // Act
        List<string> detectedCycles = FindDirectedCycles(cyclic);
        List<string> noCycles = FindDirectedCycles(acyclic);

        // Assert
        Assert.NotEmpty(detectedCycles);
        Assert.Empty(noCycles);
    }

    [Fact]
    public void VoiceBoxAssistant_DoesNotReferenceForbiddenAssemblies()
    {
        string[] referenced = AssistantAssembly.GetReferencedAssemblies().Select(static name => name.Name ?? string.Empty).ToArray();

        Assert.DoesNotContain("VoiceBox.Assistant.Conversation", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("VoiceBox.Assistant.Conversation.Mcp", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("VoiceBox.Apm.WebRtc", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("VoiceBox.Assistant.SpeakerEnrollment", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("Microsoft.Extensions.Hosting.Abstractions", referenced, StringComparer.OrdinalIgnoreCase);
        Assert.DoesNotContain("Microsoft.Extensions.Options", referenced, StringComparer.OrdinalIgnoreCase);
    }

    [Fact]
    public void VoiceBoxAssistant_NeverUsesIServiceProviderOrIAudioServiceManagerAnywhere()
    {
        var decodeErrors = new List<string>();
        var violations = new List<string>();
        Type[] allTypes = AssistantAssembly.GetTypes();
        Assert.NotEmpty(allTypes);

        foreach (Type dep in CollectAssemblyAndModuleAttributeTypes(AssistantAssembly))
            CheckForbiddenType("Assembly/Module", dep, violations);

        foreach (Type type in allTypes)
        {
            foreach (Type dep in CollectReferencedTypes(type, decodeErrors))
                CheckForbiddenType(type.FullName ?? type.Name, dep, violations);
        }

        Assert.Empty(decodeErrors);
        Assert.Empty(violations);
    }

    [Fact]
    public void VoiceBoxAssistant_ForbidsPortSuffixNamingEverywhere()
    {
        var violations = new List<string>();
        foreach (Type type in AssistantAssembly.GetTypes())
        {
            if (IsCompilerGeneratedType(type))
                continue;

            if (type.Namespace is { Length: > 0 } ns)
            {
                foreach (string segment in ns.Split('.'))
                {
                    if (segment.EndsWith("Port", StringComparison.Ordinal))
                        violations.Add($"Namespace: {type.FullName}");
                }
            }

            if (StripGenericArity(GetUnqualifiedMemberName(type.Name)).EndsWith("Port", StringComparison.Ordinal))
                violations.Add($"Type: {type.FullName}");

            foreach (Type genericParam in type.GetGenericArguments())
            {
                if (genericParam.Name.EndsWith("Port", StringComparison.Ordinal))
                    violations.Add($"GenericParam: {type.FullName}<{genericParam.Name}>");
            }

            foreach (MemberInfo member in type.GetMembers(AllDeclared))
            {
                if (member is MethodBase { IsSpecialName: true } || IsCompilerGeneratedMember(member))
                    continue;
                if (StripGenericArity(GetUnqualifiedMemberName(member.Name)).EndsWith("Port", StringComparison.Ordinal))
                    violations.Add($"Member: {type.FullName}.{member.Name}");

                if (member is MethodInfo methodInfo && methodInfo.IsGenericMethodDefinition)
                {
                    foreach (Type methodGenericParam in methodInfo.GetGenericArguments())
                    {
                        if (methodGenericParam.Name.EndsWith("Port", StringComparison.Ordinal))
                            violations.Add($"MethodGenericParam: {type.FullName}.{methodInfo.Name}<{methodGenericParam.Name}>");
                    }
                }

                if (member is MethodBase methodBase)
                {
                    foreach (ParameterInfo parameter in methodBase.GetParameters())
                    {
                        if (parameter.Name is { Length: > 0 } paramName && paramName.EndsWith("Port", StringComparison.Ordinal))
                            violations.Add($"Parameter: {type.FullName}.{methodBase.Name}({paramName})");
                    }
                }
            }
        }

        Assert.Empty(violations);
    }

    [Fact]
    public void VoiceBoxAssistant_ForbidsBindMethodsAndConfinesAssistantStopSignalWriteHandle()
    {
        var decodeErrors = new List<string>();
        var bindViolations = new List<string>();
        var stopSignalViolations = new List<string>();
        HashSet<string> allowedStopSignalHolders = new(StringComparer.Ordinal)
        {
            "VoiceBox.Assistant.CoreDomain.Context.AssistantStopSignal",
            "VoiceBox.Assistant.CoreDomain.Context.AssistantContext",
            "VoiceBox.Assistant.Runtime.Context.RuntimeFaultSignal",
            "VoiceBox.Assistant.Runtime.Lifecycle.RuntimeLifecycleManager",
            "VoiceBox.Assistant.Composition.Wiring.AssistantAssembler",
        };

        foreach (Type type in AssistantAssembly.GetTypes())
        {
            if (IsCompilerGeneratedRootType(type))
                continue;

            if (!IsCompilerGeneratedType(type))
            {
                foreach (MethodBase method in GetDeclaredMethodsAndConstructors(type))
                {
                    if (!method.IsSpecialName && GetUnqualifiedMemberName(method.Name).StartsWith("Bind", StringComparison.Ordinal))
                        bindViolations.Add($"{type.FullName}.{method.Name}");
                }
            }

            Type rootType = type;
            while (rootType.IsNested && rootType.DeclaringType is not null)
                rootType = rootType.DeclaringType;

            string rootFullName = rootType.FullName ?? rootType.Name;
            if (!allowedStopSignalHolders.Contains(rootFullName))
            {
                foreach (Type dep in CollectReferencedTypes(type, decodeErrors))
                {
                    if (dep.FullName == "VoiceBox.Assistant.CoreDomain.Context.AssistantStopSignal")
                        stopSignalViolations.Add($"{type.FullName} -> AssistantStopSignal");
                }
            }
        }

        Assert.Empty(decodeErrors);
        Assert.Empty(bindViolations);
        Assert.Empty(stopSignalViolations);
    }

    [Fact]
    public void VoiceBoxAssistant_StrictFourLayerDagAndZeroCycles_EnforcedFailClosedAtIlLevel()
    {
        var decodeErrors = new List<string>();
        var violations = new List<string>();
        var areaEdges = new Dictionary<string, HashSet<string>>(StringComparer.Ordinal);
        int scannedTypes = 0;

        foreach (Type attrType in CollectAssemblyAndModuleAttributeTypes(AssistantAssembly))
        {
            if (attrType.Assembly == AssistantAssembly && ResolveLogicalArea(attrType) == "Unclassified")
                violations.Add($"Assembly/Module attribute -> Unclassified {attrType.FullName}");
        }

        foreach (Type type in AssistantAssembly.GetTypes())
        {
            if (IsCompilerGeneratedRootType(type))
                continue;

            scannedTypes++;
            string sourceArea = ResolveLogicalArea(type);
            if (sourceArea == "Unclassified")
            {
                violations.Add($"Unclassified type outside 4-layer DAG: {type.FullName}");
                continue;
            }

            foreach (Type target in CollectReferencedTypes(type, decodeErrors))
            {
                if (target.Assembly != AssistantAssembly)
                {
                    if (!IsAllowedExternalAssembly(sourceArea, target.Assembly.GetName().Name ?? string.Empty))
                        violations.Add($"{type.FullName} [{sourceArea}] -> ExternalAssembly {target.Assembly.GetName().Name} ({target.FullName})");
                    continue;
                }

                if (IsCompilerGeneratedRootType(target))
                    continue;

                string targetArea = ResolveLogicalArea(target);
                if (targetArea == "Unclassified")
                {
                    violations.Add($"{type.FullName} [{sourceArea}] -> Unclassified {target.FullName}");
                    continue;
                }

                if (string.Equals(sourceArea, targetArea, StringComparison.Ordinal))
                    continue;

                if (!areaEdges.TryGetValue(sourceArea, out HashSet<string>? targets))
                {
                    targets = new HashSet<string>(StringComparer.Ordinal);
                    areaEdges[sourceArea] = targets;
                }
                targets.Add(targetArea);

                if (!IsAllowedAreaEdge(sourceArea, targetArea))
                    violations.Add($"{type.FullName} [{sourceArea}] -> {target.FullName} [{targetArea}]");
            }
        }

        List<string> cycles = FindDirectedCycles(areaEdges);

        Assert.True(scannedTypes > 50, $"Expected > 50 scanned types, got {scannedTypes}.");
        Assert.Empty(decodeErrors);
        Assert.Empty(violations);
        Assert.Empty(cycles);
    }

    [Fact]
    public void VoiceBoxAssistant_NeverUsesAmbientClockOrUninjectedDelayInIl()
    {
        var decodeErrors = new List<string>();
        var violations = new List<string>();
        int scannedMethods = 0;

        foreach (Type type in AssistantAssembly.GetTypes())
        {
            foreach (MethodBase method in GetDeclaredMethodsAndConstructors(type))
            {
                scannedMethods++;
                violations.AddRange(FindAmbientClockViolations(type, method, decodeErrors));
            }
        }

        Assert.True(scannedMethods > 100, $"Expected > 100 scanned methods, got {scannedMethods}.");
        Assert.Empty(decodeErrors);
        Assert.Empty(violations);
    }

    [Fact]
    public void VoiceBoxAssistant_NeverExportsInternalLayerTypes()
    {
        string[] leaked = AssistantAssembly.GetExportedTypes()
            .Select(static t => t.FullName ?? string.Empty)
            .Where(static n =>
                !n.StartsWith("VoiceBox.Assistant.Api.", StringComparison.Ordinal)
                && n is not ("VoiceBox.Assistant.VoiceAssistant"
                    or "VoiceBox.Assistant.VoiceAssistantBuilder"
                    or "VoiceBox.Assistant.AssistantCompositionException"))
            .ToArray();

        Assert.Empty(leaked);
    }

    private static void CheckForbiddenType(string owner, Type dep, List<string> violations)
    {
        string fullName = dep.FullName ?? dep.Name;
        if (dep == typeof(IServiceProvider) || fullName.Contains("IAudioServiceManager", StringComparison.Ordinal))
            violations.Add($"{owner} -> {fullName}");
    }

    private static bool IsAllowedAreaEdge(string sourceArea, string targetArea)
    {
        if (sourceArea == "Api")
            return false;

        if (sourceArea == "CoreDomain")
            return targetArea == "Api";

        if (sourceArea == "Capabilities.BargeIn.Session")
            return targetArea is "Api" or "CoreDomain" or "Capabilities.BargeIn.Detection";

        if (sourceArea.StartsWith("Capabilities.", StringComparison.Ordinal))
            return targetArea is "Api" or "CoreDomain";

        if (sourceArea.StartsWith("Runtime.", StringComparison.Ordinal))
        {
            return targetArea == "Api"
                || targetArea == "CoreDomain"
                || targetArea.StartsWith("Capabilities.", StringComparison.Ordinal)
                || targetArea.StartsWith("Runtime.", StringComparison.Ordinal);
        }

        return sourceArea == "Composition";
    }

    private static bool IsAllowedExternalAssembly(string sourceArea, string assemblyName)
    {
        if (assemblyName is "System.Private.CoreLib" or "System.Runtime" or "netstandard"
            || assemblyName.StartsWith("System.", StringComparison.Ordinal))
        {
            return true;
        }

        if (sourceArea != "Api" && assemblyName.StartsWith("Microsoft.Extensions.Logging", StringComparison.Ordinal))
            return true;

        return sourceArea switch
        {
            "Api" => assemblyName is "VoiceBox.Core" or "VoiceBox.Dtd.RenderAware" or "VoiceBox.Assistant.Conversation.Abstractions",
            "CoreDomain" => assemblyName is "VoiceBox.Core",
            "Capabilities.BargeIn.Detection" => assemblyName is "VoiceBox.Core"
                or "VoiceBox.Audio.Common"
                or "VoiceBox.Dtd.RenderAware"
                or "Microsoft.ML.OnnxRuntime",
            "Composition" => assemblyName is "VoiceBox.Core"
                or "VoiceBox.Audio.Common"
                or "VoiceBox.Dtd.RenderAware"
                or "VoiceBox.Assistant.Conversation.Abstractions",
            _ => assemblyName is "VoiceBox.Core" or "VoiceBox.Audio.Common" or "VoiceBox.Assistant.Conversation.Abstractions",
        };
    }

    private static string ResolveLogicalArea(Type type)
    {
        Type owner = type;
        while (owner.IsNested && owner.DeclaringType is not null)
            owner = owner.DeclaringType;

        string? ns = owner.Namespace;
        if (string.IsNullOrEmpty(ns))
            return "Unclassified";

        // AssistantCompositionException is a pure Layer 1a public exception contract; VoiceAssistant and Builder belong to Layer 4 Composition.
        if (ns == "VoiceBox.Assistant")
        {
            return owner.Name == nameof(AssistantCompositionException)
                ? "Api"
                : owner.Name is "VoiceAssistant" or "VoiceAssistantBuilder" ? "Composition" : "Unclassified";
        }
        if (ns == "VoiceBox.Assistant.Api" || ns.StartsWith("VoiceBox.Assistant.Api.", StringComparison.Ordinal))
            return "Api";
        if (ns == "VoiceBox.Assistant.CoreDomain" || ns.StartsWith("VoiceBox.Assistant.CoreDomain.", StringComparison.Ordinal))
            return "CoreDomain";
        if (ns == "VoiceBox.Assistant.Capabilities.BargeIn.Detection"
            || ns.StartsWith("VoiceBox.Assistant.Capabilities.BargeIn.Detection.", StringComparison.Ordinal))
        {
            return "Capabilities.BargeIn.Detection";
        }
        if (ns == "VoiceBox.Assistant.Capabilities.BargeIn.Session"
            || ns.StartsWith("VoiceBox.Assistant.Capabilities.BargeIn.Session.", StringComparison.Ordinal))
        {
            return "Capabilities.BargeIn.Session";
        }
        if (ns.StartsWith("VoiceBox.Assistant.Capabilities.", StringComparison.Ordinal))
        {
            string rest = ns["VoiceBox.Assistant.Capabilities.".Length..];
            int dot = rest.IndexOf('.');
            string sub = dot >= 0 ? rest[..dot] : rest;
            return string.IsNullOrEmpty(sub) ? "Unclassified" : $"Capabilities.{sub}";
        }
        if (ns.StartsWith("VoiceBox.Assistant.Runtime.", StringComparison.Ordinal))
        {
            string rest = ns["VoiceBox.Assistant.Runtime.".Length..];
            int dot = rest.IndexOf('.');
            string sub = dot >= 0 ? rest[..dot] : rest;
            return string.IsNullOrEmpty(sub) ? "Unclassified" : $"Runtime.{sub}";
        }
        if (ns == "VoiceBox.Assistant.Composition" || ns.StartsWith("VoiceBox.Assistant.Composition.", StringComparison.Ordinal))
            return "Composition";

        return "Unclassified";
    }

    private static List<string> FindDirectedCycles(Dictionary<string, HashSet<string>> graph)
    {
        var state = new Dictionary<string, int>(StringComparer.Ordinal); // 0=unvisited, 1=visiting, 2=done
        var stack = new List<string>();
        var cycles = new List<string>();

        void Dfs(string node)
        {
            state[node] = 1;
            stack.Add(node);

            if (graph.TryGetValue(node, out HashSet<string>? neighbors))
            {
                foreach (string next in neighbors.OrderBy(static n => n, StringComparer.Ordinal))
                {
                    state.TryGetValue(next, out int nextState);
                    if (nextState == 1)
                    {
                        int idx = stack.IndexOf(next);
                        string cyclePath = string.Join(" -> ", stack.Skip(idx).Append(next));
                        cycles.Add(cyclePath);
                    }
                    else if (nextState == 0)
                    {
                        Dfs(next);
                    }
                }
            }

            stack.RemoveAt(stack.Count - 1);
            state[node] = 2;
        }

        foreach (string node in graph.Keys.OrderBy(static k => k, StringComparer.Ordinal))
        {
            if (!state.ContainsKey(node))
                Dfs(node);
        }

        return cycles;
    }

    private static List<string> FindAmbientClockViolations(Type ownerType, MethodBase method, List<string> decodeErrors)
    {
        var violations = new List<string>();
        foreach (MemberInfo member in CollectIlMemberReferences(method, decodeErrors))
        {
            Type? declaring = member.DeclaringType;
            if (declaring is null)
                continue;

            string loc = $"{ownerType.FullName}.{method.Name}";
            if (declaring == typeof(TimeProvider) && member.Name == "get_System")
            {
                // Sole sanctioned composition-root default clock entry point.
                if (ownerType.FullName == "VoiceBox.Assistant.VoiceAssistantBuilder" && method.Name == "ResolveDefaultTimeProvider")
                    continue;
                violations.Add($"{loc} -> TimeProvider.get_System");
            }
            else if (declaring == typeof(Stopwatch) && member.Name is ".ctor" or "GetTimestamp" or "StartNew" or "GetElapsedTime" or "Start" or "Restart")
            {
                violations.Add($"{loc} -> Stopwatch.{member.Name}");
            }
            else if ((declaring == typeof(DateTime) || declaring == typeof(DateTimeOffset)) && member.Name is "get_UtcNow" or "get_Now" or "get_Today")
            {
                violations.Add($"{loc} -> {declaring.Name}.{member.Name}");
            }
            else if (declaring == typeof(Environment) && member.Name is "get_TickCount" or "get_TickCount64")
            {
                violations.Add($"{loc} -> Environment.{member.Name}");
            }
            else if (declaring == typeof(Thread) && member.Name == "Sleep")
            {
                violations.Add($"{loc} -> Thread.Sleep");
            }
            else if (IsTaskType(declaring) && member is MethodInfo tm && tm.Name is "Delay" or "WaitAsync" or "Wait" or "WaitAll" or "WaitAny")
            {
                ParameterInfo[] parameters = tm.GetParameters();
                bool hasTimeoutParam = parameters.Any(static p => p.ParameterType == typeof(TimeSpan) || p.ParameterType == typeof(int));
                bool hasTimeProvider = parameters.Any(static p => p.ParameterType == typeof(TimeProvider));
                if (hasTimeoutParam && !hasTimeProvider)
                    violations.Add($"{loc} -> Task.{tm.Name}(without TimeProvider)");
            }
            else if (declaring == typeof(CancellationTokenSource) && member is MethodBase ctsMember && ctsMember.Name is "CancelAfter" or ".ctor")
            {
                ParameterInfo[] parameters = ctsMember.GetParameters();
                bool hasTimeoutParam = parameters.Any(static p => p.ParameterType == typeof(TimeSpan) || p.ParameterType == typeof(int));
                bool hasTimeProvider = parameters.Any(static p => p.ParameterType == typeof(TimeProvider));
                if (hasTimeoutParam && !hasTimeProvider)
                    violations.Add($"{loc} -> CancellationTokenSource.{ctsMember.Name}(without TimeProvider)");
            }
            else if (IsRawTimerType(declaring) && member is ConstructorInfo timerCtor)
            {
                bool hasTimeProvider = timerCtor.GetParameters().Any(static p => p.ParameterType == typeof(TimeProvider));
                if (!hasTimeProvider)
                    violations.Add($"{loc} -> {declaring.FullName}..ctor(without TimeProvider)");
            }
        }

        return violations;
    }

    private static bool IsTaskType(Type declaring) =>
        declaring == typeof(Task) || (declaring.IsGenericType && declaring.GetGenericTypeDefinition() == typeof(Task<>));

    private static bool IsRawTimerType(Type declaring) =>
        declaring == typeof(Timer) || declaring == typeof(PeriodicTimer) || declaring == typeof(System.Timers.Timer);

    private static HashSet<Type> CollectAssemblyAndModuleAttributeTypes(Assembly assembly)
    {
        var result = new HashSet<Type>();
        void CollectFromData(IEnumerable<CustomAttributeData> attrs)
        {
            foreach (CustomAttributeData attr in attrs)
            {
                AddTypeRecursive(attr.AttributeType, result);
                foreach (CustomAttributeTypedArgument arg in attr.ConstructorArguments)
                    AddAttributeArgumentTypes(arg, result);
                foreach (CustomAttributeNamedArgument named in attr.NamedArguments)
                    AddAttributeArgumentTypes(named.TypedValue, result);
            }
        }

        CollectFromData(assembly.GetCustomAttributesData());
        CollectFromData(assembly.ManifestModule.GetCustomAttributesData());
        return result;
    }

    private static HashSet<Type> CollectReferencedTypes(Type type, List<string> decodeErrors)
    {
        var result = new HashSet<Type>();

        void AddAttributes(IEnumerable<CustomAttributeData> attrs)
        {
            foreach (CustomAttributeData attr in attrs)
            {
                AddTypeRecursive(attr.AttributeType, result);
                foreach (CustomAttributeTypedArgument arg in attr.ConstructorArguments)
                    AddAttributeArgumentTypes(arg, result);
                foreach (CustomAttributeNamedArgument named in attr.NamedArguments)
                    AddAttributeArgumentTypes(named.TypedValue, result);
            }
        }

        AddTypeRecursive(type.BaseType, result);
        AddAttributes(type.GetCustomAttributesData());
        foreach (Type iface in type.GetInterfaces())
            AddTypeRecursive(iface, result);

        if (type.IsGenericTypeDefinition || type.ContainsGenericParameters)
        {
            foreach (Type gp in type.GetGenericArguments())
            {
                AddAttributes(gp.GetCustomAttributesData());
                if (gp.IsGenericParameter)
                {
                    foreach (Type constraint in gp.GetGenericParameterConstraints())
                        AddTypeRecursive(constraint, result);
                }
            }
        }

        foreach (FieldInfo field in type.GetFields(AllDeclared))
        {
            AddTypeRecursive(field.FieldType, result);
            AddAttributes(field.GetCustomAttributesData());
        }

        foreach (PropertyInfo prop in type.GetProperties(AllDeclared))
        {
            AddTypeRecursive(prop.PropertyType, result);
            AddAttributes(prop.GetCustomAttributesData());
        }

        foreach (EventInfo ev in type.GetEvents(AllDeclared))
        {
            AddTypeRecursive(ev.EventHandlerType, result);
            AddAttributes(ev.GetCustomAttributesData());
        }

        foreach (MethodBase method in GetDeclaredMethodsAndConstructors(type))
        {
            AddAttributes(method.GetCustomAttributesData());
            if (method is MethodInfo mi)
            {
                AddTypeRecursive(mi.ReturnType, result);
                AddAttributes(mi.ReturnParameter.GetCustomAttributesData());
                if (mi.IsGenericMethodDefinition)
                {
                    foreach (Type gp in mi.GetGenericArguments())
                    {
                        AddAttributes(gp.GetCustomAttributesData());
                        foreach (Type constraint in gp.GetGenericParameterConstraints())
                            AddTypeRecursive(constraint, result);
                    }
                }
            }

            foreach (ParameterInfo p in method.GetParameters())
            {
                AddTypeRecursive(p.ParameterType, result);
                AddAttributes(p.GetCustomAttributesData());
            }

            MethodBody? body = method.GetMethodBody();
            if (body is null)
                continue;

            foreach (LocalVariableInfo local in body.LocalVariables)
                AddTypeRecursive(local.LocalType, result);
            foreach (ExceptionHandlingClause clause in body.ExceptionHandlingClauses)
            {
                if (clause.Flags == ExceptionHandlingClauseOptions.Clause)
                    AddTypeRecursive(clause.CatchType, result);
            }

            foreach (MemberInfo member in CollectIlMemberReferences(method, decodeErrors))
            {
                switch (member)
                {
                    case Type referencedType:
                        AddTypeRecursive(referencedType, result);
                        break;
                    case FieldInfo referencedField:
                        AddTypeRecursive(referencedField.DeclaringType, result);
                        AddTypeRecursive(referencedField.FieldType, result);
                        break;
                    case MethodInfo referencedMethod:
                        AddTypeRecursive(referencedMethod.DeclaringType, result);
                        AddTypeRecursive(referencedMethod.ReturnType, result);
                        foreach (ParameterInfo p in referencedMethod.GetParameters())
                            AddTypeRecursive(p.ParameterType, result);
                        if (referencedMethod.IsGenericMethod)
                        {
                            foreach (Type arg in referencedMethod.GetGenericArguments())
                                AddTypeRecursive(arg, result);
                        }
                        break;
                    case ConstructorInfo referencedCtor:
                        AddTypeRecursive(referencedCtor.DeclaringType, result);
                        foreach (ParameterInfo p in referencedCtor.GetParameters())
                            AddTypeRecursive(p.ParameterType, result);
                        break;
                }
            }
        }

        return result;
    }

    private static void AddAttributeArgumentTypes(CustomAttributeTypedArgument arg, HashSet<Type> result)
    {
        AddTypeRecursive(arg.ArgumentType, result);
        if (arg.Value is Type typeVal)
        {
            AddTypeRecursive(typeVal, result);
        }
        else if (arg.Value is IReadOnlyCollection<CustomAttributeTypedArgument> nested)
        {
            foreach (CustomAttributeTypedArgument item in nested)
                AddAttributeArgumentTypes(item, result);
        }
    }

    private static void AddTypeRecursive(Type? candidate, HashSet<Type> result)
    {
        if (candidate is null)
            return;
        if (candidate.IsByRef || candidate.IsPointer || candidate.IsArray)
        {
            AddTypeRecursive(candidate.GetElementType(), result);
            return;
        }
        if (candidate.IsFunctionPointer)
        {
            AddTypeRecursive(candidate.GetFunctionPointerReturnType(), result);
            foreach (Type p in candidate.GetFunctionPointerParameterTypes())
                AddTypeRecursive(p, result);
            return;
        }
        if (candidate.IsGenericParameter)
            return;

        result.Add(candidate.IsGenericType ? candidate.GetGenericTypeDefinition() : candidate);
        if (candidate.IsGenericType)
        {
            foreach (Type arg in candidate.GetGenericArguments())
                AddTypeRecursive(arg, result);
        }
    }

    private static IEnumerable<MethodBase> GetDeclaredMethodsAndConstructors(Type type)
    {
        foreach (ConstructorInfo ctor in type.GetConstructors(AllDeclared))
            yield return ctor;
        foreach (MethodInfo method in type.GetMethods(AllDeclared))
            yield return method;
    }

    private static IEnumerable<MemberInfo> CollectIlMemberReferences(MethodBase method, List<string> decodeErrors)
    {
        MethodBody? body = method.GetMethodBody();
        byte[]? il = body?.GetILAsByteArray();
        if (il is null || il.Length == 0)
            yield break;

        Module module = method.Module;
        Type[]? typeArgs = method.DeclaringType?.IsGenericType == true ? method.DeclaringType.GetGenericArguments() : null;
        Type[]? methodArgs = method is MethodInfo { IsGenericMethod: true } mi ? mi.GetGenericArguments() : null;
        string loc = $"{method.DeclaringType?.FullName}.{method.Name}";

        int i = 0;
        while (i < il.Length)
        {
            int offset = i;
            byte code = il[i++];
            byte? secondByte = null;
            OpCode op;
            if (code == 0xFE)
            {
                if (i >= il.Length)
                {
                    decodeErrors.Add($"{loc}@IL_{offset:X4}: truncated 0xFE opcode prefix.");
                    yield break;
                }
                secondByte = il[i++];
                op = MultiByteOpCodes[secondByte.Value];
            }
            else
            {
                op = SingleByteOpCodes[code];
            }

            if (op.Size == 0)
            {
                string opText = secondByte.HasValue ? $"0xFE{secondByte.Value:X2}" : $"0x{code:X2}";
                decodeErrors.Add($"{loc}@IL_{offset:X4}: unmapped IL opcode {opText}.");
                yield break;
            }

            switch (op.OperandType)
            {
                case OperandType.InlineNone:
                    break;
                case OperandType.ShortInlineBrTarget:
                case OperandType.ShortInlineI:
                case OperandType.ShortInlineVar:
                    i += 1;
                    break;
                case OperandType.InlineVar:
                    i += 2;
                    break;
                case OperandType.InlineBrTarget:
                case OperandType.InlineI:
                case OperandType.ShortInlineR:
                case OperandType.InlineString:
                    i += 4;
                    break;
                case OperandType.InlineSig:
                {
                    decodeErrors.Add($"{loc}@IL_{offset:X4}: unexpected calli/InlineSig instruction is forbidden in safe managed layers.");
                    i += 4;
                    break;
                }
                case OperandType.InlineI8:
                case OperandType.InlineR:
                    i += 8;
                    break;
                case OperandType.InlineSwitch:
                {
                    int count = BitConverter.ToInt32(il, i);
                    i += 4 + count * 4;
                    break;
                }
                case OperandType.InlineField:
                case OperandType.InlineMethod:
                case OperandType.InlineType:
                case OperandType.InlineTok:
                {
                    int token = BitConverter.ToInt32(il, i);
                    i += 4;
                    MemberInfo? resolved;
                    try
                    {
                        resolved = module.ResolveMember(token, typeArgs, methodArgs);
                    }
                    catch (Exception ex)
                    {
                        decodeErrors.Add($"{loc}@IL_{offset:X4}: failed to resolve token 0x{token:X8} ({ex.GetType().Name}: {ex.Message}).");
                        resolved = null;
                    }
                    if (resolved is not null)
                        yield return resolved;
                    break;
                }
                default:
                    decodeErrors.Add($"{loc}@IL_{offset:X4}: unsupported operand type {op.OperandType} for opcode {op.Name}.");
                    yield break;
            }
        }
    }

    private static OpCode[] BuildOpCodeTable(bool isTwoByte)
    {
        var table = new OpCode[256];
        foreach (FieldInfo field in typeof(OpCodes).GetFields(BindingFlags.Public | BindingFlags.Static))
        {
            if (field.GetValue(null) is not OpCode op)
                continue;
            ushort val = unchecked((ushort)op.Value);
            if (!isTwoByte && val < 0x100)
                table[val] = op;
            else if (isTwoByte && (val & 0xFF00) == 0xFE00)
                table[val & 0xFF] = op;
        }

        return table;
    }

    private static bool IsCompilerGeneratedRootType(Type type)
        => !type.IsNested
            && string.IsNullOrEmpty(type.Namespace)
            && type.IsDefined(typeof(CompilerGeneratedAttribute), inherit: false)
            && type.Name.StartsWith("<", StringComparison.Ordinal);

    private static bool IsCompilerGeneratedType(Type type)
        => IsCompilerGeneratedRootType(type)
            || (type.IsNested && type.IsDefined(typeof(CompilerGeneratedAttribute), inherit: false) && type.Name.Contains('<'));

    private static bool IsCompilerGeneratedMember(MemberInfo member)
        => member.IsDefined(typeof(CompilerGeneratedAttribute), inherit: false) && member.Name.Contains('<');

    private static string GetUnqualifiedMemberName(string name)
    {
        int dot = name.LastIndexOf('.');
        return dot >= 0 ? name[(dot + 1)..] : name;
    }

    private static string StripGenericArity(string name)
    {
        int idx = name.IndexOf('`');
        return idx >= 0 ? name[..idx] : name;
    }
}
