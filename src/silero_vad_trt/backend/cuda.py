from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar, overload

from cuda.bindings import driver, nvrtc, runtime

type CUDAStatus = runtime.cudaError_t | driver.CUresult | nvrtc.nvrtcResult
T = TypeVar("T")


@overload
def checked(result: tuple[CUDAStatus]) -> None: ...


@overload
def checked(result: tuple[CUDAStatus, T]) -> T: ...


def checked(result: tuple[CUDAStatus] | tuple[CUDAStatus, T]) -> T | None:
    if int(result[0]) != 0:
        raise RuntimeError(f"CUDA operation failed: {result[0]!s}")
    return result[1] if len(result) == 2 else None


@contextmanager
def use_device(device: int) -> Iterator[None]:
    previous = checked(runtime.cudaGetDevice())
    checked(runtime.cudaSetDevice(device))
    try:
        yield
    finally:
        if device != previous:
            checked(runtime.cudaSetDevice(previous))


def cleanup(operation: Callable[[T], tuple[CUDAStatus]], argument: T) -> None:
    checked(operation(argument))
