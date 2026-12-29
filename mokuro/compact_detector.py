"""Remove inactive channels in the pinned FP32 comic text detector export."""

from collections import Counter

import numpy as np


def _keep_channels(kernel, bias):
    # Detector sessions set session.set_denormal_as_zero. Compare the bits
    # so the conversion itself is independent of the calling thread's mode.
    # Require exactly zero coefficients and only a zero or subnormal bias.
    if kernel.dtype != np.float32 or bias.dtype != np.float32:
        raise ValueError("Expected FP32 detector weights")
    nonzero = (kernel.view(np.uint32) & 0x7FFFFFFF).any(axis=(1, 2, 3))
    keep = nonzero | ((bias.view(np.uint32) & 0x7FFFFFFF) >= 0x00800000)
    # ORT's blocked CPU convolutions are faster with multiples of 16.
    # Leave enough inactive filters in place to fill the final block.
    count = int(keep.sum())
    width = max(16, (count + 15) // 16 * 16)
    keep[np.flatnonzero(~keep)[: width - count]] = True
    return keep


def compact_channels(graph):
    """Slice filters and their consumers together, preserving public shapes."""
    from onnx import numpy_helper

    weights = {v.name: v for v in graph.initializer}
    uses = Counter(name for node in graph.node for name in node.input)
    masks = {}

    def replace(name, array):
        if uses[name] != 1:
            raise ValueError(f"Cannot change shared detector weight {name}")
        weights[name].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(array), name))

    for node in graph.node:
        op = node.op_type
        inputs = [masks.get(name) for name in node.input]
        if op != "Conv" and all(mask is None for mask in inputs):
            continue
        attrs = {a.name: a.i for a in node.attribute}
        output = node.output[0]
        rows = inputs[0]
        if op in ("Conv", "ConvTranspose"):
            if attrs.get("group", 1) != 1:
                raise ValueError(f"Unsupported grouped convolution {node.name}")
            name = node.input[1]
            kernel = numpy_helper.to_array(weights[name])
            if op == "ConvTranspose":
                # Transposed convolutions store input channels first.
                replace(name, kernel[rows])
                continue
            bias_name = node.input[2]
            bias = numpy_helper.to_array(weights[bias_name])
            keep = _keep_channels(kernel, bias)
            if rows is not None:
                kernel = kernel[:, rows]
            if not keep.all():
                masks[output] = keep
                kernel = kernel[keep]
                replace(bias_name, bias[keep])
            if rows is not None or output in masks:
                replace(name, kernel)
        elif op in ("Relu", "LeakyRelu") or (op == "Add" and np.array_equal(rows, inputs[1])):
            masks[output] = rows
        elif op == "Concat" and attrs["axis"] == 1 and all(mask is not None for mask in inputs):
            masks[output] = np.concatenate(inputs)
        else:
            raise ValueError(f"Unsupported use of compact channels in {node.name}")

    if any(tensor.name in masks for tensor in graph.output):
        raise ValueError("Cannot change detector output channels")
    # Intermediate shapes from the original model are now stale.
    del graph.value_info[:]
