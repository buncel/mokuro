"""Verify channel selection and wiring without downloading model weights."""

import numpy as np
import pytest

from mokuro.compact_detector import _keep_channels, compact_channels


def test_keep_active_filters_and_round_up():
    kernel = np.zeros((48, 1, 1, 1), np.float32)
    bias = np.zeros(48, np.float32)
    kernel[36:] = 1
    kernel[35] = -0.0
    kernel[34] = np.finfo(np.float32).tiny
    bias[33] = -np.finfo(np.float32).tiny
    bias.view(np.uint32)[32] = 0x807FFFFF  # last negative subnormal
    keep = _keep_channels(kernel, bias)
    np.testing.assert_array_equal(np.flatnonzero(keep), [0, 1, 33, 34, *range(36, 48)])
    bias[25:30] = 1
    assert _keep_channels(kernel, bias).sum() == 32
    assert _keep_channels(kernel[:8], bias[:8]).all()


def _graph():
    pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper

    nodes = []
    initializers = []
    for key in ("a", "b"):
        kernel = np.zeros((32, 1, 1, 1), np.float32)
        kernel[16:, 0, 0, 0] = np.arange(1, 17)
        initializers.append(numpy_helper.from_array(kernel, key + "_w"))
        initializers.append(numpy_helper.from_array(np.zeros(32, np.float32), key + "_b"))
        nodes.append(helper.make_node("Conv", ["x", key + "_w", key + "_b"], [key]))
    nodes.extend(
        [
            helper.make_node("Add", ["a", "b"], ["sum"]),
            helper.make_node("LeakyRelu", ["sum"], ["y"]),
            helper.make_node("Concat", ["y", "b"], ["join"], axis=1),
            helper.make_node("Conv", ["join", "w", "bias"], ["z"]),
            helper.make_node("ConvTranspose", ["z", "up"], ["out"], kernel_shape=[1, 1]),
        ]
    )
    kernel = np.zeros((32, 64, 1, 1), np.float32)
    kernel[::2, :, 0, 0] = np.arange(64)
    initializers.append(numpy_helper.from_array(kernel, "w"))
    initializers.append(numpy_helper.from_array(np.zeros(32, np.float32), "bias"))
    initializers.append(numpy_helper.from_array(np.arange(32, dtype=np.float32).reshape(32, 1, 1, 1), "up"))
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 2, 2])
    return helper.make_graph(nodes, "detector", [x], [out], initializer=initializers)


def test_channel_order_through_residual_concat_and_upsampling():
    graph = _graph()
    import onnx
    from onnx.reference import ReferenceEvaluator

    inputs = {"x": np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)}
    model = onnx.helper.make_model(graph)
    expected = ReferenceEvaluator(model).run(None, inputs)[0]
    compact_channels(model.graph)
    onnx.checker.check_model(model, full_check=True)
    shapes = {t.name: list(t.dims) for t in model.graph.initializer}
    assert shapes["w"] == [16, 32, 1, 1]
    assert shapes["up"] == [16, 1, 1, 1]
    np.testing.assert_array_equal(ReferenceEvaluator(model).run(None, inputs)[0], expected)


def test_incompatible_residual_masks_are_rejected():
    graph = _graph()
    from onnx import numpy_helper

    kernel = graph.initializer[0]
    kernel.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(kernel)[::-1].copy(), kernel.name))
    with pytest.raises(ValueError, match="Unsupported use"):
        compact_channels(graph)


def test_shared_weights_are_not_sliced_in_place():
    graph = _graph()
    graph.node[1].input[1] = "a_w"
    with pytest.raises(ValueError, match="shared detector weight"):
        compact_channels(graph)


def test_external_feature_dimensions_are_preserved():
    graph = _graph()
    from onnx import TensorProto, helper

    graph.output.append(helper.make_tensor_value_info("z", TensorProto.FLOAT, [1, 32, 2, 2]))
    with pytest.raises(ValueError, match="output channels"):
        compact_channels(graph)
