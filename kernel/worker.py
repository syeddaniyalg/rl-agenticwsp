import ast
import builtins
import io
import traceback
from contextlib import redirect_stderr, redirect_stdout

import torch

from kernel.api import KernelError, build_api
from kernel.protocol import send_safe
from kernel.restrictions import check_code, install_audit_hook, restricted_namespace

CELL_NAME = "<cell>"
SMALL_TENSOR = 16


class LimitedBuffer(io.TextIOBase):
    def __init__(self, limit: int):
        self.limit = limit
        self.parts: list[str] = []
        self.size = 0

    def write(self, text: str) -> int:
        if self.size < self.limit:
            self.parts.append(text[: self.limit - self.size])
        self.size += len(text)
        return len(text)

    def text(self) -> str:
        return "".join(self.parts)


def main(conn, settings: dict) -> None:
    torch.set_num_threads(settings["threads"])
    torch.set_printoptions(precision=4, threshold=64, edgeitems=3, linewidth=120)
    refuse_autograd()
    namespace = build_namespace(conn)
    install_audit_hook()
    send_safe(conn, ["ready"])
    while True:
        message = conn.recv()
        if message[0] == "stop":
            return
        send_safe(conn, ["done", run_cell(message[1], namespace, settings["output_limit"])])


def refuse_autograd() -> None:
    def refuse(*args, **kwargs):
        raise PermissionError("Autograd is not available in the kernel.")

    torch.Tensor.backward = refuse
    torch.autograd.backward = refuse
    torch.autograd.grad = refuse
    for name in ("grad", "grad_and_value", "vjp", "jvp", "jacrev", "jacfwd", "hessian"):
        setattr(torch.func, name, refuse)


def build_namespace(conn) -> dict:
    def call(function: str, /, **kwargs):
        send_safe(conn, ["api", function, kwargs])
        status, value = conn.recv()
        if status == "error":
            raise KernelError(value)
        return value

    return {"__name__": "__kernel__", **restricted_namespace(), "print": summary_print, **build_api(call)}


def run_cell(code: str, namespace: dict, limit: int) -> dict:
    buffer = LimitedBuffer(limit)
    error_text = ""
    with redirect_stdout(buffer), redirect_stderr(buffer), torch.no_grad():
        try:
            execute(code, namespace)
        except BaseException as error:
            error_text = format_error(error)
    return {"output": compose_output(buffer, error_text, limit), "ok": not error_text}


def execute(code: str, namespace: dict) -> None:
    tree = ast.parse(code, filename=CELL_NAME, mode="exec")
    check_code(tree)
    last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
    exec(compile(tree, CELL_NAME, "exec"), namespace)
    if last is not None:
        value = eval(compile(ast.Expression(last.value), CELL_NAME, "eval"), namespace)
        if value is not None:
            builtins.print(format_value(value))


def format_error(error: BaseException) -> str:
    frames = [frame for frame in traceback.extract_tb(error.__traceback__) if frame.filename == CELL_NAME]
    lines = ["Traceback (most recent call last):\n"] if frames else []
    lines += traceback.format_list(frames) + traceback.format_exception_only(type(error), error)
    return "".join(lines)[-1000:]


def compose_output(buffer: LimitedBuffer, error_text: str, limit: int) -> str:
    room = max(limit - len(error_text), 0)
    output = buffer.text()[:room]
    if buffer.size > room:
        output += f"\n[output truncated: {buffer.size} characters]\n"
    return output + error_text


def summary_print(*args, sep=" ", end="\n", file=None, flush=False) -> None:
    values = [format_value(arg) if contains_tensor(arg) else arg for arg in args]
    builtins.print(*values, sep=sep, end=end, file=file, flush=flush)


def contains_tensor(value) -> bool:
    if isinstance(value, torch.Tensor):
        return True
    if isinstance(value, (list, tuple)):
        return any(contains_tensor(item) for item in value)
    if isinstance(value, dict):
        return any(contains_tensor(item) for item in value.values())
    return False


def format_value(value) -> str:
    if isinstance(value, torch.Tensor):
        return summarize(value)
    if isinstance(value, (list, tuple)) and contains_tensor(value):
        return "[" + ", ".join(format_value(item) for item in value) + "]"
    if isinstance(value, dict) and contains_tensor(value):
        return "{" + ", ".join(f"{key!r}: {format_value(item)}" for key, item in value.items()) + "}"
    return repr(value)


def summarize(tensor: torch.Tensor) -> str:
    info = f"shape={list(tensor.shape)}, dtype={str(tensor.dtype).removeprefix('torch.')}"
    if tensor.numel() == 0:
        return f"tensor({info})"
    if tensor.numel() <= SMALL_TENSOR:
        return f"tensor({tensor.tolist()}, {info})"
    try:
        values = tensor.detach().float()
        stats = f"mean={values.mean():.4g}, std={values.std():.4g}, min={values.min():.4g}, max={values.max():.4g}"
    except RuntimeError:
        return f"tensor({info})"
    return f"tensor({info}, {stats})"
