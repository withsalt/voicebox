"""Fuse GRE-Net frequency attention into com.microsoft.MultiHeadAttention.

Q/K/V stay in their original three-dimensional projected layout and the fused
node's [1, 101, 96] output feeds the existing output projection, removing six
input-layout nodes, the merge transpose and the MatMul/Softmax/MatMul group per
transformer. The exporter folds head_dim**-0.5 into the packed query weights, so
the fused node must use scale=1.0; the default scale would double-apply it.

The graph stays at opset 17 and only adds the com.microsoft domain. Time
attention, caches and every non-frequency node are untouched.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnx
from onnx import NodeProto, helper, numpy_helper, shape_inference


@dataclass
class Fusion:
    qk: NodeProto
    attention: NodeProto
    removed: list[NodeProto]
    tail: NodeProto | None


def static_shape(value):
    tensor = value.type.tensor_type
    if not tensor.shape.dim:
        return None
    dimensions = []
    for dim in tensor.shape.dim:
        if not dim.HasField("dim_value") or dim.dim_value <= 0:
            return None
        dimensions.append(dim.dim_value)
    return dimensions


def permutation(node):
    return next((list(attribute.ints) for attribute in node.attribute if attribute.name == "perm"), None)


def fuse_frequency_attention(model):
    if not any(opset.domain == "com.microsoft" for opset in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    model = shape_inference.infer_shapes(model)
    graph = model.graph
    shapes = {value.name: static_shape(value) for value in (*graph.input, *graph.output, *graph.value_info)}
    consumers = Counter(input_name for node in graph.node for input_name in node.input)
    children = defaultdict(list)
    by_output = {}
    for node in graph.node:
        for output in node.output:
            by_output[output] = node
        for input_name in node.input:
            children[input_name].append(node)

    def sole_child(name, op_type):
        nodes = children[name]
        return nodes[0] if len(nodes) == 1 and nodes[0].op_type == op_type else None

    def projected_tensor(name):
        nodes = []
        current = name
        for _ in range(3):
            shape = shapes.get(current)
            if shape is not None and len(shape) == 3:
                return current, nodes
            node = by_output.get(current)
            if node is None or node.op_type not in ("Reshape", "Transpose") or consumers[current] != 1:
                return None
            nodes.append(node)
            current = node.input[0]
        return None

    replacements = []
    for qk in graph.node:
        if qk.op_type != "MatMul" or consumers[qk.output[0]] != 1:
            continue
        softmax = sole_child(qk.output[0], "Softmax")
        if softmax is None or consumers[softmax.output[0]] != 1:
            continue
        av = sole_child(softmax.output[0], "MatMul")
        if av is None or av.input[0] != softmax.output[0] or consumers[av.output[0]] != 1:
            continue
        query_shape = shapes.get(qk.input[0])
        key_shape = shapes.get(qk.input[1])
        value_shape = shapes.get(av.input[1])
        output_shape = shapes.get(av.output[0])
        if not all((query_shape, key_shape, value_shape, output_shape)) or len(query_shape) != 4:
            continue
        if query_shape != value_shape or query_shape != output_shape:
            continue
        batch, heads, sequence, head_size = query_shape
        if batch != 1 or key_shape != [batch, heads, head_size, sequence]:
            continue

        query = projected_tensor(qk.input[0])
        key = projected_tensor(qk.input[1])
        value = projected_tensor(av.input[1])
        if not all((query, key, value)):
            if qk.name == "/att/MatMul_1":
                print("projection match", query, key, value)
            continue
        expected_projection = [batch, sequence, heads * head_size]
        if any(shapes.get(item[0]) != expected_projection for item in (query, key, value)):
            if qk.name == "/att/MatMul_1":
                print("projection shapes", [shapes.get(item[0]) for item in (query, key, value)], expected_projection)
            continue

        merge_transpose = sole_child(av.output[0], "Transpose")
        if merge_transpose is None or permutation(merge_transpose) != [0, 2, 1, 3] or consumers[merge_transpose.output[0]] != 1:
            if qk.name == "/att/MatMul_1":
                print("merge transpose", merge_transpose)
            continue
        flatten_nodes = children[merge_transpose.output[0]]
        if len(flatten_nodes) != 1 or flatten_nodes[0].op_type not in ("Flatten", "Reshape"):
            continue
        flatten = flatten_nodes[0]
        merge_shape = shapes.get(flatten.output[0])
        if merge_shape == expected_projection:
            tail = None
            attention_output = flatten.output[0]
        elif merge_shape == expected_projection[1:]:
            # The legacy exporter squeezes static B=1 before the output Gemm.
            # Keep that reshape and feed it Attention's standard 3-D output.
            tail = flatten
            attention_output = qk.output[0] + "_attention"
        else:
            continue

        attention = helper.make_node(
            "MultiHeadAttention",
            [query[0], key[0], value[0]],
            [attention_output],
            domain="com.microsoft",
            name=qk.name.replace("/MatMul", "/Attention"),
            num_heads=heads,
            scale=1.0,
        )
        removed = [qk, softmax, av, *query[1], *key[1], *value[1], merge_transpose]
        if tail is None:
            removed.append(flatten)
        replacements.append(Fusion(qk, attention, removed, tail))

    if not replacements:
        return 0, model

    removed = {node.name for fusion in replacements for node in fusion.removed}
    replacement_by_qk = {fusion.qk.name: fusion.attention for fusion in replacements}
    rewired_tails = {fusion.tail.name: fusion.attention.output[0] for fusion in replacements if fusion.tail is not None}
    nodes = []
    for node in list(graph.node):
        if node.name in rewired_tails:
            node.input[0] = rewired_tails[node.name]
        if node.name in replacement_by_qk:
            nodes.append(replacement_by_qk[node.name])
        elif node.name not in removed:
            nodes.append(node)
    graph.ClearField("node")
    graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    used.update(value.name for value in (*graph.input, *graph.output))
    initializers = [tensor for tensor in graph.initializer if tensor.name in used]
    graph.ClearField("initializer")
    graph.initializer.extend(initializers)
    graph.ClearField("value_info")
    onnx.checker.check_model(model)
    return len(replacements), model


def fuse_skip_rms_norm(model):
    """Fuse Add(a, b) -> RMSNorm into com.microsoft.SkipSimplifiedLayerNormalization."""
    if not any(opset.domain == "com.microsoft" for opset in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    graph = model.graph
    inits = {t.name: numpy_helper.to_array(t) for t in graph.initializer}
    consts = {}
    for node in graph.node:
        if node.op_type == "Constant":
            for attr in node.attribute:
                if attr.name == "value":
                    consts[node.output[0]] = numpy_helper.to_array(attr.t)

    def get_scalar(name):
        arr = inits.get(name, consts.get(name))
        if arr is not None and arr.size == 1:
            return float(arr.reshape(-1)[0])
        return None

    consumers = defaultdict(list)
    for node in graph.node:
        for inp in node.input:
            consumers[inp].append(node)

    removed_names = set()
    replacements = {}
    fused_count = 0

    for add_node in graph.node:
        if add_node.op_type != "Add" or add_node.domain:
            continue
        sum_name = add_node.output[0]
        pows = [c for c in consumers[sum_name] if c.op_type == "Pow" and c.input[0] == sum_name and get_scalar(c.input[1]) == 2.0]
        divs = [c for c in consumers[sum_name] if c.op_type == "Div" and c.input[0] == sum_name]
        if len(pows) != 1 or len(divs) != 1:
            continue
        pow_node, div_node = pows[0], divs[0]
        if len(consumers[pow_node.output[0]]) != 1:
            continue
        rm_node = consumers[pow_node.output[0]][0]
        if rm_node.op_type != "ReduceMean" or len(consumers[rm_node.output[0]]) != 1:
            continue
        eps_add = consumers[rm_node.output[0]][0]
        if eps_add.op_type != "Add" or len(consumers[eps_add.output[0]]) != 1:
            continue
        eps_val = get_scalar(eps_add.input[1]) if eps_add.input[0] == rm_node.output[0] else get_scalar(eps_add.input[0])
        if eps_val is None:
            continue
        sqrt_node = consumers[eps_add.output[0]][0]
        if sqrt_node.op_type != "Sqrt" or len(consumers[sqrt_node.output[0]]) != 1 or consumers[sqrt_node.output[0]][0] is not div_node:
            continue
        if div_node.input[1] != sqrt_node.output[0] or len(consumers[div_node.output[0]]) != 1:
            continue
        mul_node = consumers[div_node.output[0]][0]
        if mul_node.op_type != "Mul":
            continue
        gamma_name = mul_node.input[1] if mul_node.input[0] == div_node.output[0] else mul_node.input[0]
        if gamma_name not in inits:
            continue

        other_consumers = [c for c in consumers[sum_name] if c is not pow_node and c is not div_node]
        outputs = [mul_node.output[0], "", "", sum_name] if other_consumers else [mul_node.output[0]]
        replacements[add_node.name] = helper.make_node(
            "SkipSimplifiedLayerNormalization",
            [add_node.input[0], add_node.input[1], gamma_name],
            outputs,
            domain="com.microsoft",
            name=f"{add_node.name}_SkipRMSNorm",
            epsilon=eps_val,
        )
        for removed in (pow_node, rm_node, eps_add, sqrt_node, div_node, mul_node):
            removed_names.add(removed.name)
        fused_count += 1

    new_nodes = []
    for node in graph.node:
        if node.name in replacements:
            new_nodes.append(replacements[node.name])
        elif node.name not in removed_names:
            new_nodes.append(node)
    graph.ClearField("node")
    graph.node.extend(new_nodes)
    return fused_count, model


def strip_batch1_gru_transposes(model):
    """Replace batch-1 bidirectional GRU transpose chains with zero-copy Reshapes.

    PyTorch exports ``gru(x.unsqueeze(0)).squeeze(0)`` as
    ``Unsqueeze -> Transpose([1,0,2]) -> GRU -> Transpose([0,2,1,3]) -> Reshape -> Transpose([1,0,2]) -> Squeeze``.
    For static batch=1, layout=0, all transposes around batch=1 preserve memory layout and collapse to two Reshapes.
    """
    graph = model.graph
    by_output = {out: node for node in graph.node for out in node.output}
    consumers = defaultdict(list)
    for node in graph.node:
        for inp in node.input:
            consumers[inp].append(node)

    in_shape_name = "_gru_b1_in_shape"
    out_shape_name = "_gru_b1_out_shape"
    added_inits = False
    removed = set()
    replaced = {}
    count = 0

    for gru in list(graph.node):
        if gru.op_type != "GRU":
            continue
        t_in = by_output.get(gru.input[0])
        if t_in is None or t_in.op_type != "Transpose":
            continue
        u_in = by_output.get(t_in.input[0])
        if u_in is None or u_in.op_type != "Unsqueeze":
            continue
        c1 = consumers[gru.output[0]]
        if len(c1) != 1 or c1[0].op_type != "Transpose":
            continue
        t1 = c1[0]
        c2 = consumers[t1.output[0]]
        if len(c2) != 1 or c2[0].op_type != "Reshape":
            continue
        r1 = c2[0]
        c3 = consumers[r1.output[0]]
        if len(c3) != 1 or c3[0].op_type != "Transpose":
            continue
        t2 = c3[0]
        c4 = consumers[t2.output[0]]
        if len(c4) != 1 or c4[0].op_type != "Squeeze":
            continue
        sq = c4[0]

        if not added_inits:
            graph.initializer.append(numpy_helper.from_array(np.array([101, 1, 48], dtype=np.int64), in_shape_name))
            graph.initializer.append(numpy_helper.from_array(np.array([101, 192], dtype=np.int64), out_shape_name))
            added_inits = True

        replaced[t_in.name] = helper.make_node("Reshape", [u_in.input[0], in_shape_name], [gru.input[0]], name=f"{gru.name}_in_reshape")
        replaced[sq.name] = helper.make_node("Reshape", [gru.output[0], out_shape_name], [sq.output[0]], name=f"{gru.name}_out_reshape")
        for rn in (u_in, t1, r1, t2):
            removed.add(rn.name)
        count += 1

    new_nodes = []
    for node in graph.node:
        if node.name in replaced:
            new_nodes.append(replaced[node.name])
        elif node.name not in removed:
            new_nodes.append(node)
    graph.ClearField("node")
    graph.node.extend(new_nodes)
    return count, model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    count, model = fuse_frequency_attention(onnx.load(args.input))
    if count != 4:
        raise RuntimeError(f"Expected four frequency attention subgraphs, matched {count}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(f"Fused {count} frequency attention subgraphs: {args.output}")


if __name__ == "__main__":
    main()
