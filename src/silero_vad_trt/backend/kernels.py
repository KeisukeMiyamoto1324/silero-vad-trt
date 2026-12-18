import ctypes
from functools import cache
from importlib.resources import files

from cuda.bindings import driver, nvrtc
from cuda.bindings import runtime as cuda

from .cuda import checked
from .models import CONTEXT_SAMPLES, FRAME_SAMPLES, INPUT_SAMPLES


@cache
def pack_image(major: int, minor: int) -> bytes:
    source = files(__package__).joinpath("pack.cu").read_bytes()
    program = checked(nvrtc.nvrtcCreateProgram(source, b"pack.cu", 0, None, None))
    try:
        options = [
            f"--gpu-architecture=sm_{major}{minor}".encode(),
            f"-DINPUT_SAMPLES={INPUT_SAMPLES}".encode(),
            f"-DFRAME_SAMPLES={FRAME_SAMPLES}".encode(),
            f"-DCONTEXT_SAMPLES={CONTEXT_SAMPLES}".encode(),
        ]
        (status,) = nvrtc.nvrtcCompileProgram(program, len(options), options)
        if status != nvrtc.nvrtcResult.NVRTC_SUCCESS:
            log = bytes(checked(nvrtc.nvrtcGetProgramLogSize(program)))
            checked(nvrtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(log.rstrip(b"\0").decode(errors="replace"))
        image = bytes(checked(nvrtc.nvrtcGetCUBINSize(program)))
        checked(nvrtc.nvrtcGetCUBIN(program, image))
        return image
    finally:
        checked(nvrtc.nvrtcDestroyProgram(program))


def pack_frames(
    kernel: driver.CUfunction,
    stream: cuda.cudaStream_t,
    metadata: int,
    output: int,
    batch_size: int,
    block_frames: int,
) -> None:
    threads = 256
    blocks = (batch_size * block_frames * INPUT_SAMPLES + threads - 1) // threads
    values = (metadata, output, batch_size, block_frames)
    types = (ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int)
    checked(driver.cuLaunchKernel(kernel, blocks, 1, 1, threads, 1, 1, 0, driver.CUstream(int(stream)), (values, types), 0))
