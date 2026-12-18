import argparse
import gc
import math
import os
import time
import traceback
from dataclasses import dataclass, field
from multiprocessing.connection import Listener
from pathlib import Path

import torch

from common.config import load_config
from kernel.api import API_NAMES
from kernel.edits import EditError, LowRankEdits
from kernel.sandbox import SandboxProcess
from kernel.target import Target
from models.spec import load_specs

DTYPES = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}
API_ERRORS = (EditError, KeyError, ValueError, TypeError, IndexError, RuntimeError)


@dataclass
class Session:
    edits: LowRankEdits
    sandbox: SandboxProcess
    steps: int = 0
    errors: int = 0
    finished: bool = False


@dataclass
class Episode:
    codes: list[str]
    few_shot: list[dict]
    sessions: dict[int, Session] = field(default_factory=dict)


class KernelServer:
    def __init__(self, target: Target, settings: dict):
        self.target = target
        self.settings = settings
        self.episode: Episode | None = None

    def start_episode(self, codes: list[str], few_shot: list[dict], sessions: int = 1) -> dict:
        self.end_episode()
        self.episode = Episode(list(codes), list(few_shot))
        sandboxes = [SandboxProcess(self.sandbox_settings()) for _ in range(sessions)]
        for sandbox in sandboxes:
            sandbox.start()
        for index, sandbox in enumerate(sandboxes):
            sandbox.wait_ready()
            self.episode.sessions[index] = Session(self.target.new_edits(), sandbox)
        base = self.target.evaluate(self.episode.codes, self.episode.few_shot, None)
        return {"sessions": list(self.episode.sessions), "base_outputs": base["outputs"],
                "support": {"loss": base["loss"], "accuracy": base["accuracy"]}}

    def execute(self, session: int, code: str) -> dict:
        state = self.episode.sessions[session]
        if state.finished:
            return {"output": "The episode has already ended.", "ok": False, "finished": True, "seconds": 0.0}
        start = time.perf_counter()
        observation = state.sandbox.run(code, lambda name, kwargs: self.serve_api(state, name, kwargs), self.settings["cell_timeout"])
        state.steps += 1
        state.errors += not observation["ok"]
        return {**observation, "finished": state.finished, "seconds": time.perf_counter() - start}

    def score(self, held_out: list[dict]) -> dict:
        codes = self.episode.codes
        base = self.target.evaluate(codes, held_out, None)
        sessions = {index: self.score_session(state, held_out, base["loss"]) for index, state in self.episode.sessions.items()}
        return {"base": {"loss": base["loss"], "accuracy": base["accuracy"]}, "sessions": sessions}

    def score_session(self, state: Session, held_out: list[dict], base_loss: float) -> dict:
        result = {"steps": state.steps, "errors": state.errors, "finished": state.finished, "edit": self.target.edit_stats(state.edits)}
        if not state.edits.factors:
            return {**result, "valid": False, "failure": "no_edit", "reward": None}
        edited = self.target.evaluate(self.episode.codes, held_out, state.edits)
        if not math.isfinite(edited["loss"]):
            return {**result, "valid": False, "failure": "non_finite", "reward": None}
        support = self.target.evaluate(self.episode.codes, self.episode.few_shot, state.edits)
        return {**result, "valid": True, "failure": None, "reward": base_loss - edited["loss"],
                "loss": edited["loss"], "accuracy": edited["accuracy"],
                "support_loss": support["loss"], "support_accuracy": support["accuracy"]}

    def end_episode(self) -> None:
        if self.episode is not None:
            for state in self.episode.sessions.values():
                state.sandbox.stop()
        self.episode = None
        gc.collect()

    def info(self) -> dict:
        return {**self.target.describe(), "device": str(self.target.device),
                "dtype": str(next(iter(self.target.parameters.values())).dtype).removeprefix("torch."),
                "peak_memory_gb": self.target.memory_gb(),
                "cell_timeout": self.settings["cell_timeout"], "output_limit": self.settings["output_limit"]}

    def sandbox_settings(self) -> dict:
        return {"threads": self.settings["sandbox_threads"], "output_limit": self.settings["output_limit"]}

    def serve_api(self, state: Session, name: str, kwargs: dict) -> tuple:
        if name not in API_NAMES:
            return "error", f"Unknown kernel function '{name}'."
        try:
            return "ok", getattr(self, f"api_{name}")(state, **kwargs)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            return "error", "OutOfMemoryError: the request needed more memory than the kernel has."
        except API_ERRORS as error:
            return "error", f"{type(error).__name__}: {error}"

    def api_inspect_model(self, state: Session, full=False):
        return self.target.describe(bool(full))

    def api_read_weights(self, state: Session, name, rows=None):
        return self.target.read_weight(str(name), as_index(rows), state.edits)

    def api_get_activations(self, state: Session, prompts, layer, site="output"):
        return self.target.activations(self.episode.codes, prompts, int(layer), str(site), state.edits)

    def api_token_ids(self, state: Session, text):
        return self.target.token_ids(str(text))

    def api_run_target(self, state: Session, prompts):
        return self.target.answers(self.episode.codes, prompts, state.edits)

    def api_evaluate_support(self, state: Session):
        result = self.target.evaluate(self.episode.codes, self.episode.few_shot, state.edits)
        return {"loss": result["loss"], "accuracy": result["accuracy"]}

    def api_apply_edit(self, state: Session, name, u, v):
        used = state.edits.add(str(name), u, v)
        return f"Edit added to {name}: rank {used}/{self.target.rank} used."

    def api_reset_target(self, state: Session):
        state.edits.clear()
        return "All edits were removed."

    def api_final_edit(self, state: Session):
        state.finished = True
        return f"The episode ended with edits on {len(state.edits.factors)} weight(s)."

    def serve(self, host: str, port: int, authkey: bytes) -> None:
        with Listener((host, port), authkey=authkey) as listener:
            print(f"kernel ready on {host}:{port}", flush=True)
            running = True
            while running:
                with listener.accept() as conn:
                    running = self.handle_client(conn)
        self.end_episode()

    def handle_client(self, conn) -> bool:
        while True:
            try:
                method, kwargs = conn.recv()
            except EOFError:
                return True
            if method == "shutdown":
                conn.send({"ok": True, "result": None})
                return False
            conn.send(self.dispatch(method, kwargs))

    def dispatch(self, method: str, kwargs: dict) -> dict:
        if method not in ("start_episode", "execute", "score", "end_episode", "info"):
            return {"ok": False, "error": f"Unknown method '{method}'."}
        try:
            return {"ok": True, "result": getattr(self, method)(**kwargs)}
        except Exception:
            return {"ok": False, "error": traceback.format_exc()}


def as_index(rows):
    if rows is None or isinstance(rows, int):
        return rows
    if isinstance(rows, dict) and "slice" in rows:
        return slice(*rows["slice"])
    if isinstance(rows, list) and all(isinstance(row, int) for row in rows):
        return torch.tensor(rows, dtype=torch.long)
    raise TypeError("rows must be None, an int, a list of ints, or a slice.")


def resolve_device(name: str) -> str:
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda:0"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the kernel server that holds the target model.")
    parser.add_argument("--config", type=Path, default=Path("configs/kernel.yaml"))
    parser.add_argument("--device", default=None)
    parser.add_argument("--dtype", default=None, choices=sorted(DTYPES))
    parser.add_argument("--host", default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--cell-timeout", type=float, default=None)
    return parser.parse_args()


def load_target(config: dict, device: str | None = None, dtype: str | None = None) -> Target:
    models = load_config(Path(config["models_config"]))
    spec = load_specs(models)[config["model"]]
    device = resolve_device(device or config["device"])
    torch_dtype = DTYPES[dtype or config["dtype"] or spec.settings["dtype"]]
    start = time.perf_counter()
    target = Target(spec.name, spec.local_dir(Path(models["root"])), device, torch_dtype,
                    spec.settings["edit_rank"], config["answer_tokens"], config["batch_size"])
    print(f"{spec.name} loaded on {device} in {str(torch_dtype).removeprefix('torch.')} ({time.perf_counter() - start:.0f} s)", flush=True)
    return target


def build_server(config: dict, args: argparse.Namespace) -> KernelServer:
    target = load_target(config, args.device, args.dtype)
    settings = {key: config[key] for key in ("cell_timeout", "output_limit", "sandbox_threads")}
    if args.cell_timeout is not None:
        settings["cell_timeout"] = args.cell_timeout
    return KernelServer(target, settings)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    authkey = os.environ.get(config["authkey_env"])
    if not authkey:
        raise SystemExit(f"Set the environment variable {config['authkey_env']} to the shared kernel key.")
    server = build_server(config, args)
    server.serve(args.host or config["host"], args.port or config["port"], authkey.encode("utf-8"))


if __name__ == "__main__":
    main()
