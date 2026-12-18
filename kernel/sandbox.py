import multiprocessing
import os
import time
from contextlib import contextmanager

from kernel import worker
from kernel.protocol import recv_safe

READY_TIMEOUT = 180
STOP_TIMEOUT = 2


class SandboxProcess:
    def __init__(self, settings: dict):
        self.settings = settings
        self.process = None
        self.conn = None

    def start(self) -> None:
        context = multiprocessing.get_context("spawn")
        parent, child = context.Pipe()
        with hidden_gpus():
            self.process = context.Process(target=worker.main, args=(child, self.settings), daemon=True)
            self.process.start()
        child.close()
        self.conn = parent

    def wait_ready(self) -> None:
        if not self.conn.poll(READY_TIMEOUT) or recv_safe(self.conn) != ["ready"]:
            raise RuntimeError("The sandbox process did not start.")

    def run(self, code: str, serve_api, timeout: float) -> dict:
        self.conn.send(("run", code))
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not self.conn.poll(remaining):
                return self.reset(f"TimeoutError: the cell ran longer than {timeout:.0f} s.")
            try:
                message = parse_message(recv_safe(self.conn))
            except (EOFError, OSError):
                return self.reset("The cell crashed the Python process.")
            except Exception:
                return self.reset("The cell sent an invalid message to the kernel.")
            if message[0] == "done":
                return message[1]
            self.conn.send(serve_api(message[1], message[2]))

    def reset(self, reason: str) -> dict:
        self.stop()
        self.start()
        self.wait_ready()
        return {"output": f"{reason} The Python namespace was reset. Edits were kept.", "ok": False}

    def stop(self) -> None:
        if self.process is None:
            return
        try:
            self.conn.send(("stop",))
        except (OSError, ValueError):
            pass
        self.process.join(STOP_TIMEOUT)
        if self.process.is_alive():
            self.process.kill()
            self.process.join()
        self.conn.close()
        self.process = None


def parse_message(message) -> list:
    if not isinstance(message, list) or not message or not isinstance(message[0], str):
        raise ValueError("invalid message")
    if message[0] == "done" and len(message) == 2 and is_observation(message[1]):
        return message
    if message[0] == "api" and len(message) == 3 and isinstance(message[1], str) and isinstance(message[2], dict):
        return message
    raise ValueError("invalid message")


def is_observation(value) -> bool:
    return isinstance(value, dict) and isinstance(value.get("output"), str) and isinstance(value.get("ok"), bool)


@contextmanager
def hidden_gpus():
    previous = os.environ.get("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = previous
