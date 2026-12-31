"""Small synthetic graphs exercise the exporter without any model downloads."""

from unittest.mock import patch

import numpy as np
import pytest

from mokuro.ocr_graph import _split_projections, optimized_graph


def test_unknown_model_is_not_rewritten(tmp_path):
    source = tmp_path / "custom.onnx"
    assert optimized_graph(source, tmp_path) == source
    assert not list(tmp_path.iterdir())


def test_unusable_cache_falls_back_to_original_session(tmp_path):
    pytest.importorskip("onnxruntime")
    from mokuro.fast_ocr import _session

    source = tmp_path / "original.onnx"
    with (
        patch("mokuro.ocr_graph.optimized_graph", return_value=tmp_path / "broken.onnx"),
        patch("onnxruntime.InferenceSession", side_effect=[ValueError("invalid graph"), "original"]) as create,
    ):
        assert _session(source) == "original"
        assert create.call_count == 2
        assert create.call_args.args[0] == str(source)


@pytest.mark.parametrize("dtype", [np.uint8, np.int8])
def test_projection_splitting_preserves_per_channel_quantization(dtype):
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    rng = np.random.default_rng(42)
    nodes, initializers, outputs = [], [], []
    initializers.extend(
        [
            numpy_helper.from_array(np.array(0.125, np.float32), "scale"),
            numpy_helper.from_array(np.array(128, np.uint8), "zero"),
            numpy_helper.from_array(np.array([2], np.int64), "axis"),
        ]
    )
    low = np.iinfo(dtype).min
    encoder = [3, 2] * 6
    decoder = [2] * 8 + [3] * 3
    for layer, count in enumerate(encoder + decoder):
        width = 384 if layer < len(encoder) and count == 3 else 16
        columns = width * count
        name = f"layer_{layer}"
        values = {
            "weights": rng.integers(low, low + 256, (8, columns), dtype=dtype),
            "scales": rng.random(columns, dtype=np.float32) / 64,
            "zeros": rng.integers(low, low + 256, columns, dtype=dtype),
        }
        initializers.extend(numpy_helper.from_array(array, name + key) for key, array in values.items())
        nodes.append(helper.make_node("DequantizeLinear", [name + key for key in values], [name + "w"], axis=1))
        nodes.append(helper.make_node("MatMul", ["x", name + "w"], [name + "all"]))
        source = name + "all"
        keys = [name + f"group_{i}" for i in range(count)]
        if layer >= len(encoder):
            for i, key in enumerate(keys):
                for offset, label in [(i, "start"), (i + 1, "end")]:
                    initializers.append(numpy_helper.from_array(np.array([width * offset], np.int64), key + label))
                nodes.append(helper.make_node("Slice", [source, key + "start", key + "end", "axis"], [key]))
                outputs.append(helper.make_tensor_value_info(key, TensorProto.FLOAT, [1, 2, width]))
            continue
        if count == 3:
            shape = np.array([1, -1, 3, 6, 64], np.int64)
            initializers.append(numpy_helper.from_array(shape, name + "shape"))
            source = name + "heads"
            nodes.append(helper.make_node("Reshape", [name + "all", name + "shape"], [source]))
        nodes.append(helper.make_node("Split", [source], keys, axis=2, num_outputs=count))
        if count == 3:
            outputs.extend(helper.make_tensor_value_info(k, TensorProto.FLOAT, [1, 2, 1, 6, 64]) for k in keys)
        else:
            gate, value = keys
            nodes.extend(
                [
                    helper.make_node("Sigmoid", [gate], [name + "sigmoid"]),
                    helper.make_node("Mul", [gate, name + "sigmoid"], [name + "silu"]),
                    helper.make_node("Mul", [name + "silu", value], [name + "product"]),
                    helper.make_node("QuantizeLinear", [name + "product", "scale", "zero"], [name + "quant"]),
                ]
            )
            outputs.append(helper.make_tensor_value_info(name + "quant", TensorProto.UINT8, [1, 2, width]))

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 8])
    graph = helper.make_graph(nodes, "encoder", [x], outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    inputs = {"x": rng.random((1, 2, 8), dtype=np.float32)}
    expected = ReferenceEvaluator(model).run(None, inputs)
    _split_projections(model)
    onnx.checker.check_model(model)
    assert not any(n.op_type in ("Split", "Slice") for n in model.graph.node)
    assert sum(n.op_type == "QuantizeLinear" for n in model.graph.node) == 6 * 4
    actual = ReferenceEvaluator(model).run(None, inputs)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)


def test_previous_cache_still_works_without_onnx(tmp_path):
    from mokuro.ocr_graph import _EXPORTS

    name, digest = next(iter(_EXPORTS.items()))
    previous = tmp_path / f"recognizer-{digest}-v1.onnx"
    previous.touch()
    with patch.dict("sys.modules", {"onnx": None}):
        assert optimized_graph(tmp_path / name, tmp_path) == previous
        previous.unlink()
        assert optimized_graph(tmp_path / name, tmp_path) == tmp_path / name


def test_read_only_cache_keeps_previous_graph(tmp_path, monkeypatch):
    import hashlib

    onnx = pytest.importorskip("onnx")
    from mokuro.ocr_graph import _EXPORTS

    source = tmp_path / "test.onnx"
    source.write_bytes(b"test graph")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    monkeypatch.setitem(_EXPORTS, source.name, digest)
    previous = tmp_path / f"recognizer-{digest}-v1.onnx"
    previous.write_bytes(b"previous")
    with (
        patch.object(onnx, "load_from_string"),
        patch("mokuro.ocr_graph._split_projections"),
        patch.object(onnx.checker, "check_model"),
        patch("mokuro.ocr_graph.TemporaryDirectory", side_effect=PermissionError()),
    ):
        assert optimized_graph(source, tmp_path) == previous
    assert previous.read_bytes() == b"previous"
    assert not (tmp_path / f"recognizer-{digest}-v2.onnx").exists()
