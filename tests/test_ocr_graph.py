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


def test_projection_splitting_preserves_per_channel_quantization():
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    rng = np.random.default_rng(42)
    nodes, initializers, outputs = [], [], []
    for layer in range(12):
        count = 3 if layer % 2 == 0 else 2
        width = 384 if count == 3 else 16
        columns = width * count
        name = f"layer_{layer}"
        values = {
            "weights": rng.integers(0, 256, (8, columns), dtype=np.uint8),
            "scales": rng.random(columns, dtype=np.float32),
            "zeros": rng.integers(0, 256, columns, dtype=np.uint8),
        }
        initializers.extend(numpy_helper.from_array(array, name + key) for key, array in values.items())
        nodes.append(helper.make_node("DequantizeLinear", [name + key for key in values], [name + "w"], axis=1))
        nodes.append(helper.make_node("MatMul", ["x", name + "w"], [name + "all"]))
        source = name + "all"
        if count == 3:
            shape = np.array([1, -1, 3, 6, 64], np.int64)
            initializers.append(numpy_helper.from_array(shape, name + "shape"))
            source = name + "heads"
            nodes.append(helper.make_node("Reshape", [name + "all", name + "shape"], [source]))
        keys = [name + f"group_{i}" for i in range(count)]
        nodes.append(helper.make_node("Split", [source], keys, axis=2, num_outputs=count))
        dims = [1, 2, 1, 6, 64] if count == 3 else [1, 2, width]
        outputs.extend(helper.make_tensor_value_info(k, TensorProto.FLOAT, dims) for k in keys)

    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, 8])
    graph = helper.make_graph(nodes, "encoder", [x], outputs, initializer=initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    inputs = {"x": rng.random((1, 2, 8), dtype=np.float32)}
    expected = ReferenceEvaluator(model).run(None, inputs)
    _split_projections(model)
    onnx.checker.check_model(model)
    assert all(n.op_type != "Split" for n in model.graph.node)
    actual = ReferenceEvaluator(model).run(None, inputs)
    for result, reference in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(result, reference)
