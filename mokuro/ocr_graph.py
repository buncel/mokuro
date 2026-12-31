"""Reduce the working set of matrix projections in the pinned fast OCR graph."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from loguru import logger

# The layout and per-channel quantization are specific to these exports.
_EXPORTS = {
    "manga_ocr_nar_small_distil_int8_u8s8.onnx": "9922ea6e35e646c313dc0280d2fe177fc2e602f7a5dde4ab01a93b69deba127b",
    "manga_ocr_nar_small_distil_int8_u8u8.onnx": "f6e02a8623c4ce8adeea09354b8782790f7893ddc772d2f5da6f324e102dcbad",
}


def _project_columns(matrix, dequantize, weights, outputs):
    """Split weights, scales and zero points together. Never split the reduction axis."""
    import numpy as np
    from onnx import helper, numpy_helper

    if matrix.op_type != "MatMul" or dequantize.op_type != "DequantizeLinear":
        raise ValueError("Unexpected OCR projection layout")
    parts = [np.split(numpy_helper.to_array(weights[key]), len(outputs), axis=-1) for key in dequantize.input]
    for i, output in enumerate(outputs):
        suffix = f".part{i}"
        dq = deepcopy(dequantize)
        dq.name += suffix
        dq.output[0] += suffix
        for j, chunks in enumerate(parts):
            key = dq.input[j] + suffix
            weights[key] = numpy_helper.from_array(chunks[i], key)
            dq.input[j] = key
        yield dq, helper.make_node("MatMul", [matrix.input[0], dq.output[0]], [output])


def _tiled_gate(matrix, dequantize, weights, quantize):
    """Process four pairs of 384 columns, joining only the quantized results."""
    from onnx import helper

    output = quantize.output[0]
    tiles = [f"{output}.tile{i}" for i in range(4)]
    gates = [tile + ".gate" for tile in tiles]
    values = [tile + ".value" for tile in tiles]
    parts = list(_project_columns(matrix, dequantize, weights, gates + values))
    # Keep the original operation order within each column. The following
    # projection still sees a single vector with all 1536 input features.
    for i, (tile, gate, value) in enumerate(zip(tiles, gates, values, strict=True)):
        yield from parts[i]
        yield from parts[i + len(tiles)]
        yield helper.make_node("Sigmoid", [gate], [tile + ".sigmoid"])
        yield helper.make_node("Mul", [gate, tile + ".sigmoid"], [tile + ".silu"])
        yield helper.make_node("Mul", [tile + ".silu", value], [tile + ".product"])
        yield helper.make_node("QuantizeLinear", [tile + ".product", *quantize.input[1:]], [tile])
    yield helper.make_node("Concat", tiles, [output], axis=-1)


def _gate_projection(quantize, producers):
    """Match QuantizeLinear((gate * sigmoid(gate)) * value) after a two-way split."""
    product = producers.get(quantize.input[0])
    if product is None or product.op_type != "Mul":
        return None
    split = producers.get(product.input[1])
    if split is None or split.op_type != "Split" or len(split.output) != 2:
        return None
    gate, value = split.output
    activation = producers[product.input[0]]
    if product.input[1] != value or activation.op_type != "Mul" or activation.input[0] != gate:
        raise ValueError("Unexpected OCR gate layout")
    sigmoid = producers[activation.input[1]]
    if sigmoid.op_type != "Sigmoid" or sigmoid.input[0] != gate:
        raise ValueError("Unexpected OCR gate activation")
    return producers[split.input[0]]


def _split_projections(model):
    """Move the pinned encoder and decoder's column splits out of the crop loop."""
    from collections import defaultdict

    import numpy as np
    from onnx import helper, numpy_helper

    graph = model.graph
    weights = {tensor.name: tensor for tensor in graph.initializer}
    producers = {key: node for node in graph.node for key in node.output}
    shape = "mokuro_head_shape"
    weights[shape] = numpy_helper.from_array(np.array([1, -1, 1, 6, 64], np.int64), shape)

    # The pinned decoder exports equal, consecutive Slice nodes in column
    # order for its key/value, query/key/value and gated projections.
    slices = defaultdict(list)
    for node in graph.node:
        if node.op_type == "Slice" and node.input[0] in producers and producers[node.input[0]].op_type == "MatMul":
            slices[node.input[0]].append(node.output[0])
    if sorted(map(len, slices.values())) != [2] * 8 + [3] * 3:
        raise ValueError("Unexpected OCR decoder projection layout")

    nodes = []
    attention = gates = 0

    def project(matrix, outputs):
        for part in _project_columns(matrix, producers[matrix.input[1]], weights, outputs):
            nodes.extend(part)

    for node in graph.node:
        if node.op_type == "QuantizeLinear":
            parent = _gate_projection(node, producers)
            if parent is not None:
                nodes.extend(_tiled_gate(parent, producers[parent.input[1]], weights, node))
                gates += 1
                continue
        if node.op_type == "Slice" and node.input[0] in slices:
            continue
        elif node.op_type == "MatMul" and node.output[0] in slices:
            project(node, slices[node.output[0]])
        elif node.op_type == "Split" and len(node.output) == 3:
            reshape = producers[node.input[0]]
            flat = [key + ".flat" for key in node.output]
            project(producers[reshape.input[0]], flat)
            for key, output in zip(flat, node.output, strict=True):
                nodes.append(helper.make_node("Reshape", [key, shape], [output]))
            attention += 1
        else:
            nodes.append(node)
    if attention != 6 or gates != 6:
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
    target = directory / f"recognizer-{digest}-v2.onnx"
    if target.is_file():
        return target
    previous = directory / f"recognizer-{digest}-v1.onnx"
    try:
        import onnx
    except ImportError:
        return previous if previous.is_file() else source

    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        return source

    logger.info("Preparing the fast CPU recognition model for first use")
    model = onnx.load_from_string(data)
    _split_projections(model)
    onnx.checker.check_model(model)
    try:
        with TemporaryDirectory(dir=directory) as tmp:
            path = Path(tmp) / target.name
            onnx.save(model, path)
            path.replace(target)
    except OSError:
        if previous.is_file():
            return previous
        raise
    return target
