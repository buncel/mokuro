"""Verify channel selection and wiring without downloading model weights."""

import numpy as np
import pytest

from mokuro.compact_detector import _keep_channels, _keep_upsample_channels, compact_channels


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


def test_compact_upsampling_preserves_normalization_and_skip_connection():
    onnx = pytest.importorskip("onnx")
    from onnx import TensorProto, helper, numpy_helper
    from onnx.reference import ReferenceEvaluator

    # The skip path is full width. The other path contains a mixture of
    # zeros, subnormals, live filters and a channel with only a live bias.
    kernel = np.zeros((1, 32, 1, 1), np.float32)
    kernel[0, 20:, 0, 0] = np.arange(1, 13)
    scale = np.zeros(32, np.float32)
    scale[20:] = 1
    bias = np.zeros_like(scale)
    bias[19] = 2
    mean, variance = np.zeros_like(scale), scale.copy()
    for array in (kernel[0], scale, bias, mean, variance):
        array.view(np.uint32)[18] = 0x007FFFFF
    weights = {
        "up": kernel,
        "scale": scale,
        "bias": bias,
        "mean": mean,
        "variance": variance,
        "out_w": np.arange(33, dtype=np.float32).reshape(1, 33, 1, 1),
        "out_b": np.zeros(1, np.float32),
    }
    nodes = [
        helper.make_node("Relu", ["x"], ["skip"]),
        helper.make_node("ConvTranspose", ["x", "up"], ["wide"], kernel_shape=[1, 1]),
        helper.make_node("BatchNormalization", ["wide", "scale", "bias", "mean", "variance"], ["norm"]),
        helper.make_node("Relu", ["norm"], ["y"]),
        helper.make_node("Concat", ["skip", "y"], ["joined"], axis=1),
        helper.make_node("Conv", ["joined", "out_w", "out_b"], ["out"]),
    ]
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 2, 2])
    out = helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 2, 2])
    graph = helper.make_graph(nodes, "up", [x], [out], [numpy_helper.from_array(v, k) for k, v in weights.items()])
    model = onnx.shape_inference.infer_shapes(helper.make_model(graph))
    inputs = {"x": np.arange(4, dtype=np.float32).reshape(1, 1, 2, 2)}
    expected = ReferenceEvaluator(model).run(None, inputs)[0]
    compact_channels(model.graph)
    onnx.checker.check_model(model, full_check=True)
    arrays = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    assert arrays["up"].shape == (1, 16, 1, 1)
    for key in ("scale", "bias", "mean", "variance"):
        np.testing.assert_array_equal(arrays[key], weights[key][[0, 1, 2, *range(19, 32)]])
    assert arrays["out_w"].shape == (1, 17, 1, 1)
    np.testing.assert_array_equal(ReferenceEvaluator(model).run(None, inputs)[0], expected)


def test_upsampling_keeps_smallest_normal_values_in_each_parameter():
    kernel = np.zeros((2, 32, 1, 1), np.float32)
    params = np.zeros((4, 32), np.float32)
    kernel[1, 27, 0, 0] = -np.finfo(np.float32).tiny
    for i, param in enumerate(params):
        param[28 + i] = np.finfo(np.float32).tiny
    keep = _keep_upsample_channels(kernel, params)
    np.testing.assert_array_equal(np.flatnonzero(keep), [*range(11), *range(27, 32)])
