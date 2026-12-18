import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import ModelProto, NodeProto, TensorProto, helper, numpy_helper

from .engine import MODEL_NAME


def export_model(source: Path, destination: Path) -> None:
    model = onnx.load(source)
    graph = model.graph
    stft_end = next(index for index, node in enumerate(graph.node) if node.name == "/encoder.0/Conv")
    basis = next(tensor for tensor in graph.initializer if tensor.name == "stft.forward_basis_buffer")
    positions = np.arange(256)
    fourier = np.exp((-2j * np.pi / 256) * np.arange(129)[:, None] * positions)
    expected_basis = np.concatenate((fourier.real, fourier.imag)) * np.hanning(257)[:-1]
    np.testing.assert_allclose(numpy_helper.to_array(basis)[:, 0], expected_basis, atol=1e-7, rtol=0)
    graph.initializer.remove(basis)
    del graph.input[0]
    graph.input.insert(0, helper.make_tensor_value_info("features", TensorProto.FLOAT, ["sequence_length", 4, 129]))

    width = 4
    nodes: list[NodeProto] = []
    nodes_by_name = {node.name: node for node in graph.node}
    for node in list(graph.node)[stft_end:]:
        if node.op_type == "Conv" and node.name.startswith("/encoder."):
            features = "features" if node.name == "/encoder.0/Conv" else node.input[0]
            operations, width = lower_convolution(model, node, features, width)
            nodes.extend(operations)
        elif node.name == "/recurrent/LSTM":
            node.input[0] = nodes_by_name["/Transpose"].input[0]
            nodes.append(node)
        elif node.name != "/Transpose":
            nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, destination)


def lower_convolution(model: ModelProto, node: NodeProto, features: str, width: int) -> tuple[list[NodeProto], int]:
    weights, bias = node.input[1:]
    (output,) = node.output
    graph = model.graph
    initializer = next(tensor for tensor in graph.initializer if tensor.name == weights)
    kernel = numpy_helper.to_array(initializer)
    channels_out, channels_in, taps = kernel.shape
    stride = next(attribute.ints[0] for attribute in node.attribute if attribute.name == "strides")
    padding = next(tuple(attribute.ints) for attribute in node.attribute if attribute.name == "pads")
    width_out = (width + sum(padding) - taps) // stride + 1
    graph.initializer.remove(initializer)
    graph.initializer.append(numpy_helper.from_array(kernel.transpose(2, 1, 0).reshape(-1, channels_out), weights))

    # ---------------------------------------------------------
    # Gather each convolution window into one row so all frame
    # positions are evaluated by a single packed matrix multiply.
    # ---------------------------------------------------------
    constants = {
        "padding": [0, padding[0], 0, 0, padding[1], 0],
        "positions": np.arange(width_out)[:, None] * stride + np.arange(taps),
        "matrix_shape": [-1, taps * channels_in],
        "output_shape": [-1, width_out, channels_out],
    }
    for name, value in constants.items():
        graph.initializer.append(numpy_helper.from_array(np.asarray(value, dtype=np.int64), f"{output}.{name}"))

    padded, windows, matrix, product, biased = (f"{output}.{name}" for name in ("padded", "windows", "matrix", "product", "biased"))
    return [
        helper.make_node("Pad", [features, f"{output}.padding"], [padded]),
        helper.make_node("Gather", [padded, f"{output}.positions"], [windows], axis=1),
        helper.make_node("Reshape", [windows, f"{output}.matrix_shape"], [matrix]),
        helper.make_node("MatMul", [matrix, weights], [product]),
        helper.make_node("Add", [product, bias], [biased]),
        helper.make_node("Reshape", [biased, f"{output}.output_shape"], [output]),
    ], width_out


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the CPU graph from the official v6.3 sequence model")
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path, nargs="?", default=Path(__file__).parent / "models" / MODEL_NAME)
    args = parser.parse_args()
    export_model(args.source, args.destination)


if __name__ == "__main__":
    main()
