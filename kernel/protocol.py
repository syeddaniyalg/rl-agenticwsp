import json
import numbers
from math import prod

import numpy as np
import torch

TENSOR_KEY = "__tensor__"
DICT_KEY = "__dict__"
SAFE_DTYPES = {
    "float32": torch.float32,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "bool": torch.bool,
}
MAX_HEADER_BYTES = 1 << 22
MAX_BUFFER_BYTES = 1 << 28
MAX_BUFFERS = 64


def send_safe(conn, message) -> None:
    buffers: list[bytes] = []
    header = {"message": pack(message, buffers), "buffers": len(buffers)}
    conn.send_bytes(json.dumps(header).encode("utf-8"))
    for buffer in buffers:
        conn.send_bytes(buffer)


def recv_safe(conn):
    header = json.loads(conn.recv_bytes(MAX_HEADER_BYTES).decode("utf-8"))
    count = header["buffers"]
    if not isinstance(count, int) or not 0 <= count <= MAX_BUFFERS:
        raise ValueError("invalid buffer count")
    buffers = [conn.recv_bytes(MAX_BUFFER_BYTES) for _ in range(count)]
    return unpack(header["message"], buffers)


def pack(value, buffers: list[bytes]):
    if isinstance(value, np.ndarray):
        value = torch.from_numpy(value)
    if isinstance(value, torch.Tensor):
        return pack_tensor(value, buffers)
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        return float(value)
    if isinstance(value, (list, tuple)):
        return [pack(item, buffers) for item in value]
    if isinstance(value, dict):
        return {DICT_KEY: {str(key): pack(item, buffers) for key, item in value.items()}}
    raise TypeError(f"Values of type {type(value).__name__} cannot be passed to the kernel API.")


def pack_tensor(tensor: torch.Tensor, buffers: list[bytes]) -> dict:
    tensor = tensor.detach().to("cpu")
    if tensor.dtype not in SAFE_DTYPES.values():
        tensor = tensor.to(torch.float32)
    tensor = tensor.contiguous()
    dtype = str(tensor.dtype).removeprefix("torch.")
    buffers.append(tensor.numpy().tobytes())
    return {TENSOR_KEY: len(buffers) - 1, "dtype": dtype, "shape": list(tensor.shape)}


def unpack(value, buffers: list[bytes]):
    if isinstance(value, list):
        return [unpack(item, buffers) for item in value]
    if isinstance(value, dict):
        if TENSOR_KEY in value:
            return unpack_tensor(value, buffers)
        return {key: unpack(item, buffers) for key, item in value[DICT_KEY].items()}
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise ValueError("invalid message value")


def unpack_tensor(value: dict, buffers: list[bytes]) -> torch.Tensor:
    dtype = SAFE_DTYPES[value["dtype"]]
    shape = value["shape"]
    if not all(isinstance(size, int) and size >= 0 for size in shape):
        raise ValueError("invalid tensor shape")
    tensor = torch.frombuffer(bytearray(buffers[value[TENSOR_KEY]]), dtype=dtype) if prod(shape) else torch.empty(0, dtype=dtype)
    if tensor.numel() != prod(shape):
        raise ValueError("tensor size does not match its shape")
    return tensor.reshape(shape).clone()
