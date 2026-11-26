using System.Reflection;

namespace VoiceBox.Assistant.Tests;

/// <summary>
/// Finds a field or method inside the composed Runtime Shell. The shell is a set of collaborators
/// rather than one object, so a probe that used to read a facade field now has to say what it
/// wants and let the graph say who owns it.
/// </summary>
internal static class RuntimeGraphProbe
{
    private const BindingFlags Instance = BindingFlags.Instance | BindingFlags.NonPublic | BindingFlags.Public;
    private const int MaxDepth = 6;

    public static object RequireField(object root, string fieldName)
        => FindField(root, fieldName) ?? throw new Xunit.Sdk.XunitException($"Field '{fieldName}' was not found in the runtime graph.");

    public static T RequireField<T>(object root, string fieldName)
    {
        if (Visit(root, node =>
            {
                FieldInfo? field = node.GetType().GetField(fieldName, Instance);
                if (field is null)
                    return null;
                object? value = field.GetValue(node);
                return value is T ? new object?[] { value } : null;
            }, out object?[]? hit))
        {
            return (T)hit![0]!;
        }

        throw new Xunit.Sdk.XunitException($"Field '{fieldName}' of type '{typeof(T).Name}' was not found in the runtime graph.");
    }

    public static object? FindField(object root, string fieldName)
    {
        Visit(root, node =>
        {
            FieldInfo? field = node.GetType().GetField(fieldName, Instance);
            return field is null ? null : new object?[] { field.GetValue(node) };
        }, out object?[]? hit);
        return hit?[0];
    }

    public static object? InvokeMethod(object root, string methodName, params object?[] args)
    {
        if (!Visit(root, node =>
            {
                MethodInfo? method = node.GetType().GetMethod(methodName, Instance);
                return method is null || method.GetParameters().Length != args.Length
                    ? null
                    : new object?[] { method.Invoke(node, args) };
            }, out object?[]? result))
        {
            throw new Xunit.Sdk.XunitException($"Method '{methodName}' was not found in the runtime graph.");
        }

        return result![0];
    }

    private static bool Visit(object root, Func<object, object?[]?> probe, out object?[]? result)
    {
        result = null;
        var visited = new HashSet<object>(ReferenceEqualityComparer.Instance);
        var queue = new Queue<(object Node, int Depth)>();
        if (visited.Add(root))
            queue.Enqueue((root, 0));

        while (queue.Count > 0)
        {
            (object node, int depth) = queue.Dequeue();
            result = probe(node);
            if (result is not null)
                return true;

            if (depth >= MaxDepth)
                continue;

            foreach (FieldInfo field in node.GetType().GetFields(Instance))
            {
                if (!IsWorthWalking(field.FieldType))
                    continue;
                if (field.GetValue(node) is object child && visited.Add(child))
                    queue.Enqueue((child, depth + 1));
            }
        }

        return false;
    }

    private static bool IsWorthWalking(Type type)
        => !type.IsPrimitive && type != typeof(string) && type.Namespace?.StartsWith("VoiceBox", StringComparison.Ordinal) == true;
}
