import os
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import tensorrt as trt
from cuda.bindings import runtime as cuda
from filelock import FileLock

from .cuda import checked
from .models import model_bytes
from .network import batched_model

LOGGER = trt.Logger(trt.Logger.ERROR)
OPTIMIZATION_LEVEL = 2


def build(graph: bytes) -> bytes:
    builder = trt.Builder(LOGGER)
    network = builder.create_network()
    parser = trt.OnnxParser(network, LOGGER)
    if not parser.parse(graph):
        errors = "\n".join(str(parser.get_error(index)) for index in range(parser.num_errors))
        raise RuntimeError(f"TensorRT could not parse the Silero VAD graph:\n{errors}")

    config = builder.create_builder_config()
    config.builder_optimization_level = OPTIMIZATION_LEVEL
    config.clear_flag(trt.BuilderFlag.TF32)
    plan = builder.build_serialized_network(network, config)
    if plan is None:
        raise RuntimeError("TensorRT could not build the Silero VAD engine")
    return bytes(plan)


def cached_plan(device: int, batch_size: int, block_frames: int) -> Path:
    properties = checked(cuda.cudaGetDeviceProperties(device))
    driver_version = checked(cuda.cudaDriverGetVersion())
    graph = batched_model(model_bytes(), batch_size, block_frames)
    signature = (trt.__version__, properties.name, properties.major, properties.minor, properties.multiProcessorCount, driver_version, OPTIMIZATION_LEVEL, "fp32")
    key = sha256(graph + repr(signature).encode()).hexdigest()[:20]
    default_directory = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "silero-vad-trt"
    directory = Path(os.environ.get("SILERO_TRT_CACHE", default_directory))
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"silero-v6.3-b{batch_size}-t{block_frames}-{key}.plan"
    with FileLock(path.with_suffix(".lock")):
        if not path.is_file():
            plan = build(graph)
            with NamedTemporaryFile(dir=directory, delete_on_close=False) as temporary:
                temporary.write(plan)
                temporary.close()
                Path(temporary.name).replace(path)
    return path


class Engine:
    def __init__(self, device: int, batch_size: int, block_frames: int) -> None:
        path = cached_plan(device, batch_size, block_frames)
        self.runtime = trt.Runtime(LOGGER)
        self.engine = self.runtime.deserialize_cuda_engine(path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"TensorRT could not deserialize {path}")
        self.context = self.engine.create_execution_context()
        if self.context is None:
            raise RuntimeError("TensorRT could not create the Silero VAD execution context")

    def bind(self, name: str, pointer: int) -> None:
        if not self.context.set_tensor_address(name, pointer):
            raise RuntimeError(f"TensorRT could not bind {name}")

    def execute(self, stream: cuda.cudaStream_t) -> None:
        if not self.context.execute_async_v3(int(stream)):
            raise RuntimeError("TensorRT could not enqueue Silero VAD")
