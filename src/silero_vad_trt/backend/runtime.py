import ctypes
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass
from weakref import finalize

import numpy as np
from cuda.bindings import driver
from cuda.bindings import runtime as cuda
from numpy.typing import NDArray

from .cuda import checked, cleanup, use_device
from .engine import Engine
from .kernels import pack_frames, pack_image
from .models import FRAME_SAMPLES, INPUT_SAMPLES, STATE_SIZE

type Samples = NDArray[np.float32]

H2D = cuda.cudaMemcpyKind.cudaMemcpyHostToDevice
D2H = cuda.cudaMemcpyKind.cudaMemcpyDeviceToHost
D2D = cuda.cudaMemcpyKind.cudaMemcpyDeviceToDevice


@dataclass
class Recording:
    index: int
    audio: Samples
    probabilities: Samples
    pointer: int
    frame: int = 0


def release(device: int, resources: ExitStack) -> None:
    with use_device(device):
        resources.close()


class Runtime:
    def __init__(self, device: int, batch_size: int, block_frames: int) -> None:
        self.batch_size = batch_size
        self.block_frames = block_frames
        self.engine = Engine(device, batch_size, block_frames)
        self.buffers: dict[str, int] = {}
        self.sizes: dict[str, int] = {}

        with ExitStack() as resources:
            self.stream = checked(cuda.cudaStreamCreateWithFlags(cuda.cudaStreamNonBlocking))
            resources.callback(cleanup, cuda.cudaStreamDestroy, self.stream)
            properties = checked(cuda.cudaGetDeviceProperties(device))
            module = checked(driver.cuModuleLoadData(pack_image(properties.major, properties.minor)))
            resources.callback(cleanup, driver.cuModuleUnload, module)
            self.kernel = checked(driver.cuModuleGetFunction(module, b"pack_frames"))

            float_size = np.dtype(np.float32).itemsize
            sizes = {
                "waveforms": batch_size * block_frames * INPUT_SAMPLES * float_size,
                "speech_probs": batch_size * block_frames * float_size,
                "keep_state": batch_size,
                "h": batch_size * STATE_SIZE * float_size,
                "c": batch_size * STATE_SIZE * float_size,
                "hn": batch_size * STATE_SIZE * float_size,
                "cn": batch_size * STATE_SIZE * float_size,
                "metadata": batch_size * 3 * np.dtype(np.int64).itemsize,
            }
            for name, size in sizes.items():
                pointer = checked(cuda.cudaMalloc(size))
                resources.callback(cleanup, cuda.cudaFree, pointer)
                self.buffers[name], self.sizes[name] = pointer, size
                if name != "metadata":
                    self.engine.bind(name, pointer)

            metadata = self._host_buffer(resources, "metadata")
            keep_state = self._host_buffer(resources, "keep_state")
            probabilities = self._host_buffer(resources, "speech_probs")
            self.metadata = np.ctypeslib.as_array((ctypes.c_int64 * (batch_size * 3)).from_address(metadata)).reshape(batch_size, 3)
            self.keep_state = np.ctypeslib.as_array((ctypes.c_bool * batch_size).from_address(keep_state))
            self.probabilities = np.ctypeslib.as_array((ctypes.c_float * (batch_size * block_frames)).from_address(probabilities)).reshape(batch_size, block_frames)
            self.graph = self._capture()
            resources.callback(cleanup, cuda.cudaGraphExecDestroy, self.graph)
            self._release = finalize(self, release, device, resources.pop_all())

    def close(self) -> None:
        self._release()

    def _host_buffer(self, resources: ExitStack, name: str) -> int:
        pointer = checked(cuda.cudaMallocHost(self.sizes[name]))
        resources.callback(cleanup, cuda.cudaFreeHost, pointer)
        return pointer

    def _capture(self) -> cuda.cudaGraphExec_t:
        self.metadata.fill(0)
        self.keep_state.fill(0)
        for name in ("h", "c"):
            checked(cuda.cudaMemsetAsync(self.buffers[name], 0, self.sizes[name], self.stream))
        self._enqueue()
        checked(cuda.cudaStreamSynchronize(self.stream))

        checked(cuda.cudaStreamBeginCapture(self.stream, cuda.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal))
        try:
            self._enqueue()
        except BaseException:
            _, graph = cuda.cudaStreamEndCapture(self.stream)
            if int(graph):
                cuda.cudaGraphDestroy(graph)
            raise
        graph = checked(cuda.cudaStreamEndCapture(self.stream))
        try:
            return checked(cuda.cudaGraphInstantiate(graph, 0))
        finally:
            checked(cuda.cudaGraphDestroy(graph))

    def _enqueue(self) -> None:
        checked(cuda.cudaMemcpyAsync(self.buffers["metadata"], self.metadata.ctypes.data, self.sizes["metadata"], H2D, self.stream))
        pack_frames(self.kernel, self.stream, self.buffers["metadata"], self.buffers["waveforms"], self.batch_size, self.block_frames)
        checked(cuda.cudaMemcpyAsync(self.buffers["keep_state"], self.keep_state.ctypes.data, self.sizes["keep_state"], H2D, self.stream))
        self.engine.execute(self.stream)
        checked(cuda.cudaMemcpyAsync(self.probabilities.ctypes.data, self.buffers["speech_probs"], self.sizes["speech_probs"], D2H, self.stream))
        for name in ("h", "c"):
            checked(cuda.cudaMemcpyAsync(self.buffers[name], self.buffers[name + "n"], self.sizes[name], D2D, self.stream))

    def run(self, recordings: Iterable[tuple[int, Samples]], count: int) -> list[tuple[Samples, int]]:
        outputs = [(np.empty(0, dtype=np.float32), 0) for _ in range(count)]
        pending = iter(recordings)
        lanes: list[Recording | None] = [None] * self.batch_size
        try:
            while True:
                for lane, active in enumerate(lanes):
                    if active is None:
                        active = lanes[lane] = self._upload(pending)
                    self.keep_state[lane] = active is not None and active.frame != 0
                    self.metadata[lane] = (active.pointer, active.audio.size, active.frame * FRAME_SAMPLES) if active else (0, 0, 0)
                if all(active is None for active in lanes):
                    break

                checked(cuda.cudaGraphLaunch(self.graph, self.stream))
                checked(cuda.cudaStreamSynchronize(self.stream))
                for lane, active in enumerate(lanes):
                    if active is None:
                        continue
                    target = active.probabilities[active.frame : active.frame + self.block_frames]
                    target[:] = self.probabilities[lane, : target.size]
                    active.frame += self.block_frames
                    if active.frame >= active.probabilities.size:
                        checked(cuda.cudaFreeAsync(active.pointer, self.stream))
                        outputs[active.index] = active.probabilities, active.audio.size
                        lanes[lane] = None
        finally:
            for active in lanes:
                if active is not None:
                    checked(cuda.cudaFreeAsync(active.pointer, self.stream))
            checked(cuda.cudaStreamSynchronize(self.stream))
        return outputs

    def _upload(self, pending: Iterator[tuple[int, Samples]]) -> Recording | None:
        for index, audio in pending:
            if not audio.size:
                continue
            probabilities = np.empty((audio.size + FRAME_SAMPLES - 1) // FRAME_SAMPLES, dtype=np.float32)
            pointer = checked(cuda.cudaMallocAsync(audio.nbytes, self.stream))
            try:
                checked(cuda.cudaMemcpyAsync(pointer, audio.ctypes.data, audio.nbytes, H2D, self.stream))
            except BaseException:
                checked(cuda.cudaFreeAsync(pointer, self.stream))
                raise
            return Recording(index, audio, probabilities, pointer)
        return None
