"""Remove inactive channels in the pinned FP32 comic text detector export."""

from collections import Counter

import numpy as np


def _keep_channels(kernel, bias):
    # Detector sessions set session.set_denormal_as_zero. Compare the bits
    # so the conversion itself is independent of the calling thread's mode.
    # Require exactly zero coefficients and only a zero or subnormal bias.
    if kernel.dtype != np.float32:
        raise ValueError("Expected FP32 detector weights")
    nonzero = (kernel.view(np.uint32) & 0x7FFFFFFF).any(axis=(1, 2, 3))
    return _round_channels(nonzero | _normal_values(bias))


def _round_channels(keep):
    # ORT's blocked CPU convolutions are faster with multiples of 16.
    # Leave enough inactive filters in place to fill the final block.
    count = int(keep.sum())
    width = max(16, (count + 15) // 16 * 16)
    keep[np.flatnonzero(~keep)[: width - count]] = True
    return keep


def _normal_values(array):
    """Match the detector's flush-to-zero setting without relying on the exporter CPU mode."""
    if array.dtype != np.float32:
        raise ValueError("Expected FP32 detector weights")
    return (array.view(np.uint32) & 0x7FFFFFFF) >= 0x00800000


def _keep_upsample_channels(kernel, parameters):
    # ConvTranspose stores input channels first. Keep an output if the
    # kernel or any of its batch normalization parameters survives flushing.
    keep = _normal_values(kernel).any(axis=(0, 2, 3))
    for value in parameters:
        keep |= _normal_values(value)
    return _round_channels(keep)


def compact_channels(graph):
    """Slice filters and their consumers together, preserving public shapes."""
    from onnx import numpy_helper

    weights = {v.name: v for v in graph.initializer}
    uses = Counter(name for node in graph.node for name in node.input)
    norms = {n.input[0]: n for n in graph.node if n.op_type == "BatchNormalization"}
    widths = {
        v.name: v.type.tensor_type.shape.dim[1].dim_value
        for v in [*graph.input, *graph.value_info]
        if len(v.type.tensor_type.shape.dim) >= 2
    }
    masks = {}

    def replace(name, array):
        if uses[name] != 1:
            raise ValueError(f"Cannot change shared detector weight {name}")
        weights[name].CopyFrom(numpy_helper.from_array(np.ascontiguousarray(array), name))

    for node in graph.node:
        op = node.op_type
        inputs = [masks.get(name) for name in node.input]
        if op not in ("Conv", "ConvTranspose") and all(mask is None for mask in inputs):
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
                if rows is not None:
                    kernel = kernel[rows]
                # Only prune bias-free upsamplers with a single BatchNormalization consumer.
                if len(node.input) == 2 and uses[output] == 1 and output in norms:
                    params = (numpy_helper.to_array(weights[key]) for key in norms[output].input[1:])
                    keep = _keep_upsample_channels(kernel, params)
                    if not keep.all():
                        masks[output] = keep
                        kernel = kernel[:, keep]
                if rows is not None or output in masks:
                    replace(name, kernel)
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
        elif op == "BatchNormalization":
            for key in node.input[1:]:
                replace(key, numpy_helper.to_array(weights[key])[rows])
            masks[output] = rows
        elif op in ("Relu", "LeakyRelu") or (op == "Add" and np.array_equal(rows, inputs[1])):
            masks[output] = rows
        elif op == "Concat" and attrs["axis"] == 1:
            for i, mask in enumerate(inputs):
                if mask is None:
                    width = widths.get(node.input[i])
                    if not width:
                        raise ValueError(f"Unknown detector channel count in {node.name}")
                    inputs[i] = np.ones(width, dtype=bool)
            masks[output] = np.concatenate(inputs)
        else:
            raise ValueError(f"Unsupported use of compact channels in {node.name}")

    if any(tensor.name in masks for tensor in graph.output):
        raise ValueError("Cannot change detector output channels")
    # Intermediate shapes from the original model are now stale.
    del graph.value_info[:]
