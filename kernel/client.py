import os
import secrets
import subprocess
import sys
import time
from multiprocessing.connection import Client
from pathlib import Path

from common.config import load_config
from data.task import Task

CONNECT_TIMEOUT = 600


class KernelError(RuntimeError):
    pass


class KernelClient:
    def __init__(self, conn, process: subprocess.Popen | None = None):
        self.conn = conn
        self.process = process

    def call(self, method: str, **kwargs):
        self.conn.send((method, kwargs))
        reply = self.conn.recv()
        if not reply["ok"]:
            raise KernelError(reply["error"])
        return reply["result"]

    def start_episode(self, task: Task, sessions: int = 1) -> dict:
        few_shot = [{"text": example.text, "code": example.code} for example in task.few_shot]
        return self.call("start_episode", codes=sorted(task.codes.values()), few_shot=few_shot, sessions=sessions)

    def execute(self, session: int, code: str) -> dict:
        return self.call("execute", session=session, code=code)

    def score(self, task: Task) -> dict:
        held_out = [{"text": example.text, "code": example.code} for example in task.held_out]
        return self.call("score", held_out=held_out)

    def end_episode(self) -> None:
        self.call("end_episode")

    def info(self) -> dict:
        return self.call("info")

    def shutdown(self) -> None:
        try:
            self.call("shutdown")
        except (OSError, EOFError):
            pass
        self.conn.close()
        if self.process is not None:
            self.process.wait()

    def close(self) -> None:
        self.conn.close()


def connect(host: str, port: int, authkey: bytes, process: subprocess.Popen | None = None) -> KernelClient:
    deadline = time.monotonic() + CONNECT_TIMEOUT
    while True:
        try:
            return KernelClient(Client((host, port), authkey=authkey), process)
        except ConnectionRefusedError:
            if process is not None and process.poll() is not None:
                raise KernelError("The kernel process exited before it was ready.")
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def start_local_kernel(config_path: Path, extra_args: list[str] | None = None) -> KernelClient:
    config = load_config(config_path)
    authkey = secrets.token_hex(16)
    environment = {**os.environ, config["authkey_env"]: authkey}
    command = [sys.executable, "-m", "kernel.launch", "--config", str(config_path), *(extra_args or [])]
    process = subprocess.Popen(command, env=environment)
    return connect(config["host"], config["port"], authkey.encode("utf-8"), process)
