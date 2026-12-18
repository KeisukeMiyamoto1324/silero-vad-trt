import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from .models import INPUT_SAMPLES, STATE_SIZE


def batched_model(source: bytes, batch_size: int, block_frames: int) -> bytes:
    model = onnx.load_model_from_string(source)
    graph = model.graph
    graph.input[0].CopyFrom(helper.make_tensor_value_info("waveforms", TensorProto.FLOAT, [batch_size, block_frames, INPUT_SAMPLES]))
    for state in (*graph.input[1:], *graph.output[1:]):
        state.CopyFrom(helper.make_tensor_value_info(state.name, TensorProto.FLOAT, [1, batch_size, STATE_SIZE]))
    graph.output[0].CopyFrom(helper.make_tensor_value_info("speech_probs", TensorProto.FLOAT, [batch_size, block_frames]))
    graph.input.append(helper.make_tensor_value_info("keep_state", TensorProto.BOOL, [1, batch_size, 1]))

    shapes = {
        "flat_shape": [batch_size * block_frames, INPUT_SAMPLES],
        "encoder_shape": [batch_size, block_frames, STATE_SIZE],
        "probability_shape": [batch_size, block_frames],
    }
    for name, shape in shapes.items():
        graph.initializer.append(numpy_helper.from_array(np.asarray(shape, dtype=np.int64), name))

    # ---------------------------------------------------------
    # Encode flattened frames, then restore the batch axis for
    # the time-major LSTM and reset state for newly assigned lanes.
    # ---------------------------------------------------------
    graph.initializer.append(numpy_helper.from_array(np.asarray(0, dtype=np.float32), "zero_state"))
    nodes = [
        helper.make_node("Reshape", ["waveforms", "flat_shape"], ["input"]),
        helper.make_node("Where", ["keep_state", "h", "zero_state"], ["h_masked"]),
        helper.make_node("Where", ["keep_state", "c", "zero_state"], ["c_masked"]),
    ]
    for node in graph.node:
        match node.name, node.op_type:
            case "/Transpose", _:
                nodes.append(helper.make_node("Reshape", [node.input[0], "encoder_shape"], ["encoded"]))
                nodes.append(helper.make_node("Transpose", ["encoded"], list(node.output), perm=[1, 0, 2]))
            case _, "LSTM":
                node.input[5], node.input[6] = "h_masked", "c_masked"
                nodes.append(node)
            case "/Reshape", _:
                nodes.append(helper.make_node("Reshape", [node.input[0], "probability_shape"], list(node.output)))
            case "/Constant", _:
                continue
            case _:
                nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    return model.SerializeToString()
