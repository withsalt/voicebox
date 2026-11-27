using System.Reflection;
using System.Reflection.Emit;
using System.Runtime.CompilerServices;
using VoiceBox.Assistant.Modules.BargeIn.Controllers;
using VoiceBox.Assistant.Modules.Recognition.Controllers;
using VoiceBox.Assistant.Modules.Response.Controllers;
using VoiceBox.Assistant.Modules.TurnBoundary.Controllers;
using VoiceBox.Assistant.Runtime;
using VoiceBox.Assistant.Runtime.Control.Controllers;
using VoiceBox.Assistant.Runtime.Control.Handlers;
using VoiceBox.Assistant.Runtime.Control.State;
using VoiceBox.Assistant.Runtime.Effects.Execution;
using VoiceBox.Assistant.Runtime.Effects.Handlers;
using VoiceBox.Assistant.Runtime.TurnContext;
using Xunit;

namespace VoiceBox.Assistant.Tests;

public sealed class ControlLoopContractTests
{
    [Fact]
    public void ControlPlane_ExposesClosedTypedIngressLoopPublicationAndEffectBoundaries()
    {
        Assembly assembly = typeof(VoiceAssistant).Assembly;

        Type runtimeCommand = Require(assembly, "VoiceBox.Assistant.Runtime.Control.Models.RuntimeCommand");
        Type assistantSignal = Require(assembly, "VoiceBox.Assistant.Runtime.Control.Models.AssistantSignal");
        Type envelope = Require(assembly, "VoiceBox.Assistant.Runtime.Control.Models.ControlEnvelope");
        Type ingress = Require(assembly, "VoiceBox.Assistant.Runtime.Control.Controllers.AssistantControlIngress");
        Type loop = Require(assembly, "VoiceBox.Assistant.Runtime.Control.Controllers.AssistantControlLoop");
        Type publication = Require(assembly, "VoiceBox.Assistant.Runtime.Publications.Dispatching.OrderedPublicationBoundary");
        Type effect = Require(assembly, "VoiceBox.Assistant.Kernel.Effects.AssistantEffect");
        Type effectRunner = Require(assembly, "VoiceBox.Assistant.Runtime.Effects.Execution.AssistantEffectRunner");

        Assert.True(runtimeCommand.IsValueType || runtimeCommand.IsAbstract);
        Assert.True(assistantSignal.IsValueType || assistantSignal.IsAbstract);
        Assert.True(envelope.IsValueType);
        Assert.NotNull(envelope.GetProperty("IngressSequence"));
        Assert.NotNull(envelope.GetProperty("SourceTimestamp"));
        Assert.NotNull(envelope.GetProperty("Source"));
        Assert.NotNull(ingress.GetProperty("CriticalCapacity"));
        Assert.NotNull(ingress.GetProperty("CompletionAndLifecycleCapacity"));
        Assert.NotNull(ingress.GetMethod("TryEnqueueCritical"));
        Assert.NotNull(ingress.GetMethod("EnqueueAsync"));
        Assert.NotNull(loop.GetMethod("Start"));
        Assert.NotNull(publication.GetProperty("NextPublicationSequence"));
        Assert.True(effect.IsAbstract);
        Assert.NotNull(effectRunner.GetMethod("ExecuteAsync"));
        Assert.Null(assembly.GetType("VoiceBox.Assistant.State.AssistantTurnControlPorts"));
    }

    [Fact]
    public void CapabilityModules_DoNotOwnTheTurnKernelOrPublicEventDispatcher()
    {
        Assembly assembly = typeof(VoiceAssistant).Assembly;
        Type[] turnOwners =
        [
            Require(assembly, "VoiceBox.Assistant.Modules.BargeIn.Controllers.SpeechCandidateOwner"),
            Require(assembly, "VoiceBox.Assistant.Modules.BargeIn.Controllers.BargeInValidationTurnOwner"),
            Require(assembly, "VoiceBox.Assistant.Modules.Recognition.Controllers.RecognitionTurnOwner"),
            Require(assembly, "VoiceBox.Assistant.Runtime.Control.Controllers.AssistantControlLoopTurnWriter"),
        ];
        Type eventDispatcher = Require(assembly, "VoiceBox.Assistant.Runtime.Publications.Dispatching.AssistantEventDispatcher");

        foreach (Type module in new[]
        {
            typeof(RecognitionModule),
            typeof(ResponseModule),
            typeof(NearEndDataPlane),
            typeof(BargeInRecognitionOutcomeCoordinator),
        })
        {
            FieldInfo[] fields = module.GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
            Assert.DoesNotContain(fields, field => Array.Exists(turnOwners, owner => field.FieldType == owner));
            Assert.DoesNotContain(fields, field => field.FieldType == eventDispatcher);
        }
    }

    /// <summary>
    /// G1 namespace-level commit boundary guard: capability modules, effects and lifecycle must
    /// have zero references to <see cref="TurnCommitPort"/> or
    /// <see cref="AssistantControlLoopTurnWriter"/>, and IL calls to
    /// <see cref="TurnCommitPort.TryCommit"/> / <see cref="TurnCommitPort.CommitRequired"/> are
    /// restricted exclusively to <c>Runtime.Control.Handlers.*</c> and
    /// <see cref="AssistantControlLoopRouter"/>.
    /// </summary>
    [Fact]
    public void KernelCommitAuthority_IsRestrictedByNamespaceToControlHandlersAndRouter()
    {
        Assembly assembly = typeof(VoiceAssistant).Assembly;
        Assert.Null(assembly.GetType("VoiceBox.Assistant.Runtime.Control.ITurnSemanticRequestPort"));
        Assert.Null(assembly.GetType("VoiceBox.Assistant.Runtime.Control.TurnSemanticRequestPort"));

        Type writer = typeof(AssistantControlLoopTurnWriter);
        Type commitPort = typeof(TurnCommitPort);
        Type router = typeof(AssistantControlLoopRouter);
        const BindingFlags declared = BindingFlags.Instance | BindingFlags.Static | BindingFlags.Public | BindingFlags.NonPublic | BindingFlags.DeclaredOnly;

        var violations = new List<string>();
        foreach (Type type in assembly.GetTypes())
        {
            if (type.GetCustomAttribute<CompilerGeneratedAttribute>() is not null)
                continue;

            string ns = type.Namespace ?? string.Empty;
            bool isForbiddenNamespace =
                ns.StartsWith("VoiceBox.Assistant.Modules", StringComparison.Ordinal) ||
                ns.StartsWith("VoiceBox.Assistant.Runtime.Effects", StringComparison.Ordinal) ||
                ns.StartsWith("VoiceBox.Assistant.Runtime.Lifecycle", StringComparison.Ordinal);

            if (isForbiddenNamespace)
            {
                foreach (FieldInfo field in type.GetFields(declared))
                {
                    if (field.FieldType == writer || field.FieldType == commitPort)
                        violations.Add($"forbidden-field:{type.FullName}.{field.Name}:{field.FieldType.Name}");
                }

                foreach (ConstructorInfo ctor in type.GetConstructors(declared))
                {
                    if (ctor.GetParameters().Any(p => p.ParameterType == writer || p.ParameterType == commitPort))
                        violations.Add($"forbidden-ctor:{type.FullName}");
                }
            }

            bool canCallTurnCommit =
                ns.StartsWith("VoiceBox.Assistant.Runtime.Control.Handlers", StringComparison.Ordinal) ||
                type == router;
            bool canCallWriterCommit = type == commitPort;

            foreach (MethodInfo method in type.GetMethods(declared))
            {
                if (method.GetMethodBody() is null)
                    continue;
                foreach (MethodBase callee in GetCalledMethods(method))
                {
                    if (!canCallTurnCommit && callee.DeclaringType == commitPort && callee.Name is nameof(TurnCommitPort.TryCommit) or nameof(TurnCommitPort.CommitRequired))
                        violations.Add($"forbidden-commit-port-call:{type.FullName}.{method.Name}->{callee.Name}");

                    if (!canCallWriterCommit && callee.DeclaringType == writer && callee.Name == nameof(AssistantControlLoopTurnWriter.Commit))
                        violations.Add($"forbidden-writer-commit-call:{type.FullName}.{method.Name}->{callee.Name}");
                }
            }
        }

        Assert.True(violations.Count == 0, string.Join(Environment.NewLine, violations));

        // Verify the narrow commit port exposes only TryCommit and CommitRequired.
        string[] portMethods = commitPort
            .GetMethods(BindingFlags.Instance | BindingFlags.Public | BindingFlags.DeclaredOnly)
            .Select(static m => m.Name)
            .Order(StringComparer.Ordinal)
            .ToArray();
        Assert.Equal([nameof(TurnCommitPort.CommitRequired), nameof(TurnCommitPort.TryCommit)], portMethods);
    }

    [Fact]
    public void Runtime_OwnsExactlyOneControlLoopWithoutDynamicRoutingSurfaces()
    {
        Assert.NotNull(Require(typeof(VoiceAssistant).Assembly, "VoiceBox.Assistant.Runtime.Control.Controllers.AssistantControlLoop"));

        // Collaborators may share a reference to the loop and the effect runner, so "exactly one"
        // is a construction fact: the whole assembly creates each of them in a single place.
        Assert.Equal(1, CountConstructions("AssistantControlLoop"));
        Assert.Equal(1, CountConstructions("AssistantEffectRunner"));

        FieldInfo[] fields = ShellSurface.Fields;
        Assert.DoesNotContain(fields, static field =>
            field.FieldType == typeof(IServiceProvider) ||
            field.FieldType.Name.Contains("ServiceLocator", StringComparison.Ordinal) ||
            field.FieldType.Name.Contains("Plugin", StringComparison.Ordinal));
    }

    [Fact]
    public void SupersededObservationStoreAndPlanTrampolines_AreReplacedByTypedOwnersAndHandlers()
    {
        Assembly assembly = typeof(VoiceAssistant).Assembly;
        Assert.Null(assembly.GetType("VoiceBox.Assistant.State.AssistantTurnObservationStore"));
        Assert.Null(assembly.GetType("VoiceBox.Assistant.Runtime.AssistantTurnObservationCoordinator"));
        Assert.Null(assembly.GetType("VoiceBox.Assistant.Modules.BargeIn.Models.BargeInSemanticPlan"));
        Assert.Null(assembly.GetType("VoiceBox.Assistant.Modules.TurnBoundary.Models.SpeechBoundaryObservation"));
        Assert.Null(assembly.GetType("VoiceBox.Assistant.Modules.Recognition.Models.RecognitionSemanticPlan"));
        Assert.Null(assembly.GetType("VoiceBox.Assistant.Modules.Recognition.Models.RecognitionResetPlan"));
        Assert.Null(assembly.GetType("VoiceBox.Assistant.Modules.Wakeup.Models.WakeupSemanticPlan"));

        Type candidates = typeof(SpeechCandidateOwner);
        Type validation = typeof(BargeInValidationTurnOwner);
        Type recognitionTurn = typeof(RecognitionTurnOwner);

        // The facade holds none of the three owners: it can no longer observe or mutate a turn.
        FieldInfo[] runtimeFields = typeof(AssistantRuntime).GetFields(
            BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly);
        Assert.DoesNotContain(
            runtimeFields,
            field => field.FieldType == candidates || field.FieldType == validation || field.FieldType == recognitionTurn);

        // Every control-plane handler still follows the four-stage contract on typed owners.
        AssertCalls(typeof(BargeInHandler), "TryAcquireAndCommitNearEndLease", typeof(ConfirmedBargeInApplier), "TryConfirmFromNearEndWindow");
        AssertCalls(typeof(BargeInHandler), "HandleConfirmedBargeIn", typeof(ConfirmedBargeInApplier), "Apply");
        AssertCalls(typeof(BargeInHandler), "HandleConfirmedBargeIn", typeof(BargeInDiagnosticsCoordinator), "RecordConfirmed");
        AssertCalls(typeof(BargeInHandler), "CommitValidationAcceptance", validation, "TryGetValidated");
        AssertCalls(typeof(BargeInHandler), "ApplyValidationAccepted", validation, "CommitAccepted");
        AssertCalls(typeof(BargeInHandler), "ApplyValidationAccepted", typeof(TurnContextStore), "TryCreate");
        AssertCalls(typeof(BargeInHandler), "CommitValidationRejection", validation, "TryGetRejection");
        AssertCalls(typeof(BargeInHandler), "ApplyValidationRejected", validation, "CommitRejected");
        AssertCalls(typeof(WakeupHandler), "HandleWakeupObserved", typeof(TurnCompletionCoordinator), "TryObserveWakeupInterrupt");
        AssertCalls(typeof(WakeupHandler), "HandleWakeupObserved", typeof(TurnCompletionCoordinator), "CommitWakeupInterrupt");
        AssertCalls(typeof(RecognitionHandler), "UnwindAsrStartFailure", typeof(BargeInHandler), "TryGetAsrStartFailure");
        AssertCalls(typeof(RecognitionHandler), "UnwindAsrStartFailure", typeof(BargeInHandler), "CommitAsrStartFailure");
        AssertCalls(typeof(RecognitionHandler), "UnwindAsrStartFailure", typeof(NearEndDataPlane), "StopCapture");
        AssertCalls(typeof(RecognitionHandler), "HandleSessionStarted", typeof(TurnContextStore), "TryAttachAsrSession");
        AssertCalls(typeof(RecognitionHandler), "BeginRecognition", typeof(RecognitionTurnOwner), "CommitEnterRecognizing");
    }

    [Fact]
    public void ResponseModule_UsesTypedControlSignalsAndOnlyTheAssistantTextStreamEndpoint()
    {
        FieldInfo[] fields = typeof(ResponseModule).GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
        string[] fieldTypes = fields.Select(static field => field.FieldType.FullName ?? field.FieldType.Name).ToArray();

        Assert.Contains("VoiceBox.Assistant.Runtime.Control.Controllers.AssistantControlSignalGateway", fieldTypes);
        Assert.Contains("VoiceBox.Assistant.Runtime.Publications.Dispatching.OrderedPublicationBoundary", fieldTypes);
        Assert.DoesNotContain("VoiceBox.Assistant.State.IResponseTurnControlPort", fieldTypes);
        Assert.DoesNotContain("VoiceBox.Assistant.Runtime.Publications.IAssistantPublicEventSink", fieldTypes);
    }

    [Fact]
    public void RecognitionModule_ReportsTypedCompletionWithoutOwningTurnOrPublicationPorts()
    {
        FieldInfo[] fields = typeof(RecognitionModule).GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
        string[] fieldTypes = fields.Select(static field => field.FieldType.FullName ?? field.FieldType.Name).ToArray();

        Assert.Contains("VoiceBox.Assistant.Runtime.Control.Contracts.IRecognitionControlSignalPort", fieldTypes);
        Assert.DoesNotContain("VoiceBox.Assistant.State.IRecognitionTurnControlPort", fieldTypes);
        Assert.DoesNotContain("VoiceBox.Assistant.Runtime.Publications.IAssistantPublicEventSink", fieldTypes);
    }

    [Fact]
    public void ValidationModule_ReportsTypedOutcomesWithoutOwningTurnOrPublicationPorts()
    {
        FieldInfo[] fields = typeof(BargeInRecognitionOutcomeCoordinator).GetFields(
            BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public);
        string[] fieldTypes = fields.Select(static field => field.FieldType.FullName ?? field.FieldType.Name).ToArray();

        Assert.Contains("VoiceBox.Assistant.Runtime.Control.Controllers.AssistantControlSignalGateway", fieldTypes);
        Assert.DoesNotContain(typeof(ResponseModule).FullName!, fieldTypes);
        Assert.DoesNotContain("VoiceBox.Assistant.State.IBargeInValidationTurnControlPort", fieldTypes);
        Assert.DoesNotContain("VoiceBox.Assistant.Runtime.Publications.IAssistantPublicEventSink", fieldTypes);
    }

    [Fact]
    public void KernelResponseAsyncStateMachine_DoesNotDirectlyMutateOrReadTheTurnStateMachine()
    {
        MethodInfo pipeline = typeof(ResponseEffectHandler).GetMethod("RunAsync", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new Xunit.Sdk.XunitException("ResponseEffectHandler.RunAsync was not found.");
        var stateMachine = pipeline.GetCustomAttribute<AsyncStateMachineAttribute>()?.StateMachineType
            ?? throw new Xunit.Sdk.XunitException("ResponseEffectHandler.RunAsync must be an async state machine.");
        MethodInfo moveNext = stateMachine.GetMethod("MoveNext", BindingFlags.Instance | BindingFlags.NonPublic)
            ?? throw new Xunit.Sdk.XunitException("ResponseEffectHandler.RunAsync state machine MoveNext was not found.");

        Type[] owners = [typeof(SpeechCandidateOwner), typeof(BargeInValidationTurnOwner), typeof(RecognitionTurnOwner)];
        Assert.DoesNotContain(GetCalledMethods(moveNext), method => Array.Exists(owners, owner => method.DeclaringType == owner));
    }

    [Fact]
    public void AssistantRuntime_DoesNotImplementEffectExecution()
    {
        Assert.DoesNotContain(typeof(AssistantRuntime).GetInterfaces(), type => type == typeof(IAssistantEffectExecutor));
        Assert.DoesNotContain(
            typeof(AssistantRuntime).GetFields(BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public | BindingFlags.DeclaredOnly),
            field => field.FieldType == typeof(AssistantEffectRunner));
    }

    [Theory]
    [InlineData("OnSpeechStarted")]
    [InlineData("OnSpeaking")]
    [InlineData("OnSpeechEnded")]
    public void VadCallbacks_OnlyCaptureAndEnqueueFactsWithoutDirectTurnStateMachineAccess(string callbackName)
    {
        Assert.Null(typeof(AssistantRuntime).GetMethod(callbackName, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic));
        AssertOwnsNoTurnObservation(typeof(SpeechBoundaryIngress), callbackName);
    }

    private static int CountConstructions(string typeName)
    {
        var pattern = new System.Text.RegularExpressions.Regex($@"(new\s+{typeName}\s*\()|({typeName}\s+\w+\s*=\s*new\s*\()");
        string root = Path.Combine(RepositoryRoot(), "src", "Assistant", "VoiceBox.Assistant");
        return Directory.EnumerateFiles(root, "*.cs", SearchOption.AllDirectories)
            .Sum(file => pattern.Matches(File.ReadAllText(file)).Count);
    }

    private static string RepositoryRoot()
    {
        var directory = new DirectoryInfo(AppContext.BaseDirectory);
        while (directory is not null && !Directory.Exists(Path.Combine(directory.FullName, "src")))
            directory = directory.Parent;

        return directory?.FullName ?? throw new Xunit.Sdk.XunitException("Repository root was not found.");
    }

    private static Type Require(Assembly assembly, string name)
        => assembly.GetType(name) ?? throw new Xunit.Sdk.XunitException($"Required control-plane contract type '{name}' was not found.");

    private static void AssertCalls(Type ownerType, string ownerMethodName, Type calleeType, string calleeMethodName)
    {
        MethodInfo ownerMethod = ownerType.GetMethod(ownerMethodName, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            ?? throw new Xunit.Sdk.XunitException($"{ownerType.Name} method '{ownerMethodName}' was not found.");

        Assert.Contains(GetCalledMethods(ownerMethod), method => method.DeclaringType == calleeType && method.Name == calleeMethodName);
    }

    private static void AssertOwnsNoTurnObservation(Type type, string methodName)
    {
        Type[] owners = [typeof(SpeechCandidateOwner), typeof(BargeInValidationTurnOwner), typeof(RecognitionTurnOwner)];
        MethodInfo method = type.GetMethod(methodName, BindingFlags.Instance | BindingFlags.Public | BindingFlags.NonPublic)
            ?? throw new Xunit.Sdk.XunitException($"{type.Name}.{methodName} was not found.");

        Assert.DoesNotContain(GetCalledMethods(method), called => Array.Exists(owners, owner => called.DeclaringType == owner));
    }

    private static IEnumerable<MethodBase> GetCalledMethods(MethodInfo method)
    {
        byte[] il = method.GetMethodBody()?.GetILAsByteArray()
            ?? throw new Xunit.Sdk.XunitException($"Method '{method.Name}' has no IL body.");
        Type[]? typeArguments = method.DeclaringType?.GetGenericArguments();
        Type[]? methodArguments = method.GetGenericArguments();
        int offset = 0;

        while (offset < il.Length)
        {
            OpCode opcode = ReadOpCode(il, ref offset);
            if (opcode.OperandType == OperandType.InlineMethod)
            {
                int token = BitConverter.ToInt32(il, offset);
                offset += sizeof(int);
                yield return method.Module.ResolveMethod(token, typeArguments, methodArguments)
                    ?? throw new Xunit.Sdk.XunitException($"Unable to resolve IL method token 0x{token:X8} in '{method.Name}'.");
                continue;
            }

            offset += OperandSize(opcode.OperandType, il, offset);
        }
    }

    private static OpCode ReadOpCode(byte[] il, ref int offset)
    {
        short value = il[offset++];
        if (value == 0xFE)
            value = (short)(0xFE00 | il[offset++]);

        return OpCodesByValue.TryGetValue(value, out OpCode opcode)
            ? opcode
            : throw new Xunit.Sdk.XunitException($"Unknown IL opcode 0x{value:X4}.");
    }

    private static int OperandSize(OperandType operandType, byte[] il, int offset)
        => operandType switch
        {
            OperandType.InlineNone => 0,
            OperandType.ShortInlineBrTarget or OperandType.ShortInlineI or OperandType.ShortInlineVar => 1,
            OperandType.InlineVar => 2,
            OperandType.InlineBrTarget or OperandType.InlineField or OperandType.InlineI or
                OperandType.InlineSig or OperandType.InlineString or OperandType.InlineTok or
                OperandType.InlineType => 4,
            OperandType.InlineI8 or OperandType.InlineR => 8,
            OperandType.ShortInlineR => 4,
            OperandType.InlineSwitch => sizeof(int) + BitConverter.ToInt32(il, offset) * sizeof(int),
            _ => throw new Xunit.Sdk.XunitException($"Unsupported IL operand type '{operandType}'."),
        };

    private static readonly IReadOnlyDictionary<short, OpCode> OpCodesByValue = typeof(OpCodes)
        .GetFields(BindingFlags.Public | BindingFlags.Static)
        .Where(static field => field.FieldType == typeof(OpCode))
        .Select(static field => (OpCode)field.GetValue(null)!)
        .ToDictionary(static opcode => opcode.Value);
}
