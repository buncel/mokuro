"""Avoid copying large encoder activations in the pinned fast OCR graph."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from loguru import logger

# Encoder layout and per-channel quantization are specific to these exports.
_EXPORTS = {
    "manga_ocr_nar_small_distil_int8_u8s8.onnx": "9922ea6e35e646c313dc0280d2fe177fc2e602f7a5dde4ab01a93b69deba127b",
    "manga_ocr_nar_small_distil_int8_u8u8.onnx": "f6e02a8623c4ce8adeea09354b8782790f7893ddc772d2f5da6f324e102dcbad",
}


def _split_projections(model):
    """Split constant columns once instead of splitting each crop's output.

    Each of six encoder blocks has a three-way attention projection and
    a two-way feed-forward projection. Each output column still uses all
    384 input values, the same weights, scale and zero point.
    """
    import numpy as np
    from onnx import helper, numpy_helper

    graph = model.graph
    weights = {tensor.name: tensor for tensor in graph.initializer}
    producers = {key: node for node in graph.node for key in node.output}
    shape = "mokuro_head_shape"
    weights[shape] = numpy_helper.from_array(np.array([1, -1, 1, 6, 64], np.int64), shape)
    nodes = []
    replaced = 0
    for node in graph.node:
        if node.op_type != "Split" or len(node.output) not in (2, 3):
            nodes.append(node)
            continue
        count = len(node.output)
        parent = producers[node.input[0]]
        if count == 3:
            parent = producers[parent.input[0]]  # before the QKV reshape
        dequantize = producers[parent.input[1]]
        if parent.op_type != "MatMul" or dequantize.op_type != "DequantizeLinear":
            raise ValueError("Unexpected OCR projection layout")
        parts = [np.split(numpy_helper.to_array(weights[key]), count, axis=-1) for key in dequantize.input]
        for i, output in enumerate(node.output):
            suffix = f".part{i}"
            dq = deepcopy(dequantize)
            dq.name += suffix
            dq.output[0] += suffix
            for j, chunks in enumerate(parts):
                key = dq.input[j] + suffix
                weights[key] = numpy_helper.from_array(chunks[i], key)
                dq.input[j] = key
            nodes.append(dq)
            target = output + ".flat" if count == 3 else output
            nodes.append(helper.make_node("MatMul", [parent.input[0], dq.output[0]], [target]))
            if count == 3:
                nodes.append(helper.make_node("Reshape", [target, shape], [output]))
        replaced += 1
    if replaced != 12:
        raise ValueError("Unexpected OCR encoder block count")

    # Drop the superseded matrices, their shape computations and constants.
    needed = {value.name for value in graph.output}
    retained = []
    for node in reversed(nodes):
        if needed.intersection(node.output):
            retained.append(node)
            needed.update(node.input)
    del graph.node[:]
    graph.node.extend(reversed(retained))
    del graph.initializer[:]
    graph.initializer.extend(value for key, value in weights.items() if key in needed)


def optimized_graph(source, directory):
    """Return a versioned, atomically published local ONNX export if supported."""
    import hashlib

    digest = _EXPORTS.get(source.name)
    if not digest:
        return source
    target = directory / f"recognizer-{digest}-v1.onnx"
    if target.is_file():
        return target
    try:
        import onnx
    except ImportError:
        return source

    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        return source

    logger.info("Preparing the fast CPU recognition model for first use")
    model = onnx.load_from_string(data)
    _split_projections(model)
    onnx.checker.check_model(model)
    with TemporaryDirectory(dir=directory) as tmp:
        path = Path(tmp) / target.name
        onnx.save(model, path)
        path.replace(target)
    return target
